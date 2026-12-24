"""What Orange's Heat Map draws, from all rows of a table: the ``heat_map`` job.

**Rows.** A small table is drawn as it is, a row for each of its rows, in the groups of a
categorical column. Of a larger one, or when the user asks for it, the job merges the rows
by k-means (:mod:`.row_merging`), always from all rows: a drawn row is then the centre of
a cluster. As in Orange, merged rows aren't split.

**Clustering.** As in Orange, the rows of each group are ordered by their Euclidean
distances, and the columns of each group by one minus their Pearson correlation, both with
Ward's linkage; of merged rows, both are computed from the clusters' centres. Orange's
limits (:data:`MOST_CLUSTERED`, :data:`MOST_ORDERED`) hold here too. The answer has SciPy's
linkage matrices, small and flat, of which Orange's trees are made again to be drawn.

**Annotations** of a cluster are Orange's: the mean of a numeric column, the most frequent
value of a categorical one, and the first texts.

The worker remembers the last linkages, as it does the merged rows, so that a job with
other options takes no longer than what changed. The answer is always complete: what a
widget draws comes from one job.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.heat_map import HeatMap, HeatMapPart
from orangecontrib.cloud.protocol.jobs import HeatMapParams, JobKind
from orangecontrib.cloud.protocol.memory import distances_memory_bytes
from orangecontrib.cloud.server.ops.hclust import linkage_matrix
from orangecontrib.cloud.server.ops.row_merging import Remembered, feature_values, merged_rows
from orangecontrib.cloud.server.ops.stats.columns import (
    StatsError,
    column_values,
    group_column,
    group_rows,
    require_numeric,
    values_by_group,
    variable,
)
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["MOST_CLUSTERED", "MOST_ORDERED", "heat_map", "join_elided"]

NO_CLUSTERING, CLUSTERING, ORDERED = 0, 1, 2
#: Orange clusters at most this many rows (or columns), and finds the optimal order of the
#: leaves of at most this many; of several groups, as many as take as long as one with these.
MOST_CLUSTERED, MOST_ORDERED = 25_000, 1000
#: Least rows for clustering and for merging, as in Orange.
LEAST_CLUSTERED, LEAST_MERGED = 2, 3
#: The longest text of a cluster, and at most this many of its rows are needed for it.
TEXT_LENGTH, TEXT_ROWS = 42, 50

# Messages of Orange's widget.
TOO_FEW_ROWS = "Not enough instances for clustering"
TOO_FEW_TO_MERGE = "Not enough instances for k-means merging"

TOO_MANY_PARTS = (
    "The rows and columns are split into {rows:,} and {columns:,} groups, and at most "
    "{most:,} parts (groups of rows times groups of columns) can be drawn. Split them by "
    "other columns, or merge rare values with Cloud Categories."
)
TOO_MANY_VALUES = (
    "{columns:,} columns are too many: {rows:,} rows of them have {values:,} values, and at "
    "most {most:,} can be drawn. Choose fewer columns with Select Columns, or fewer clusters."
)
TOO_LARGE = (
    "Clustering {n:,} {what} needs about {needed:.1f} GB of memory, but the machine has "
    "{free:.1f} GB free. {advice}, choose a larger machine size in Cloud settings, or turn "
    "the clustering of {what} off."
)

_linkages = Remembered(64)


# --------------------------------------------------------------------------
# Clustering


def most_clustering(sizes: Iterable[int]) -> int:
    """How far groups of these ``sizes`` can be clustered, as Orange's widget decides it."""
    sizes = [float(size) for size in sizes]
    if sum(n**4 for n in sizes) <= MOST_ORDERED**4:
        return ORDERED
    return CLUSTERING if sum(n**2 for n in sizes) <= MOST_CLUSTERED**2 else NO_CLUSTERING


def _table(values: np.ndarray) -> Any:
    """Values as Orange's table, which its distances take."""
    from Orange.data import ContinuousVariable, Domain, Table

    names = [ContinuousVariable(f"{i}") for i in range(values.shape[1])]
    return Table.from_numpy(Domain(names), values)


def _row_distances(values: np.ndarray) -> np.ndarray:
    from Orange.distance import Euclidean

    return np.asarray(Euclidean(_table(values)))


def _column_distances(values: np.ndarray) -> np.ndarray:
    """Between columns that all have some value; from those of a constant one, 0."""
    from Orange.distance import PearsonR, _preprocess

    return np.nan_to_num(np.asarray(PearsonR(_preprocess(_table(values)), axis=0)))


def _linkage(distances: np.ndarray, ordered: bool) -> np.ndarray:
    """Ward's linkage, whose tree has the order of the leaves that Orange's has."""
    from Orange.clustering.hierarchical import linkage_from_tree, tree_from_linkage
    from scipy.cluster.hierarchy import optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    linkage = linkage_matrix(distances, "ward")
    if not ordered:
        return linkage
    # Orange orders its tree, which numbers the clusters in another way.
    linkage = linkage_from_tree(tree_from_linkage(linkage))
    return optimal_leaf_ordering(linkage, squareform(distances, checks=False))


class _Clusterer:
    """Clusters the groups of rows or of columns of the drawn values."""

    def __init__(self, ctx: JobContext, key: tuple, values: np.ndarray):
        self.ctx, self.key, self.values = ctx, key, values

    def parts(self, parts: list[HeatMapPart], how: int, columns: bool) -> list[HeatMapPart]:
        """The groups with their clustering, but for those with less than two items."""
        if how == NO_CLUSTERING:
            return parts
        return [self._clustered(i, part, how, columns) for i, part in enumerate(parts)]

    def _clustered(self, i: int, part: HeatMapPart, how: int, columns: bool) -> HeatMapPart:
        if columns:  # Orange leaves out those without a value too
            values = self.values[:, part.items]
            part = part._replace(items=part.items[~np.isnan(values).all(axis=0)])
        if len(part.items) < LEAST_CLUSTERED:
            return part
        key = (*self.key, columns, how, i, part.items.tobytes())
        linkage = _linkages.get(key)
        if linkage is None:
            linkage = self._computed(part.items, how, columns)
            _linkages.put(key, linkage)
        return part._replace(linkage=linkage)

    def _computed(self, items: np.ndarray, how: int, columns: bool) -> np.ndarray:
        self.ctx.check_cancelled()
        n, what = len(items), "columns" if columns else "rows"
        metric, distances = (
            ("pearson", _column_distances) if columns else ("euclidean", _row_distances)
        )
        values = self.values[:, items] if columns else self.values[items]
        needed = distances_memory_bytes(n, metric, values.nbytes)
        free = make_room(self.ctx, needed)
        if needed > free:
            advice = "Use fewer columns" if columns else "Merge the rows by k-means"
            message = TOO_LARGE.format(
                n=n, what=what, needed=needed / 1e9, free=free / 1e9, advice=advice
            )
            raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
        self.ctx.progress(0.92, f"Clustering {n:,} {what}")
        matrix = distances(values)
        self.ctx.check_cancelled()
        return _linkage(matrix, how == ORDERED)


# --------------------------------------------------------------------------
# Annotations


def join_elided(texts: Sequence[str], n: int, longest: int = TEXT_LENGTH) -> str:
    """The first of ``n`` texts, as many as Orange's Heat Map shows, and how many more there
    are (Orange counts the last text shown among these). ``texts`` has the first ones, enough
    to be too long."""
    shown, length = 0, 0
    for i, text in enumerate(texts):
        more = len(f" ({n - i} more)") if n - i > 1 else 0
        length += len(text) + 2
        if length + more < longest:
            shown = i + 1
        if length > longest:
            break
    shown = shown or min(1, len(texts))
    rest = f" ({n - shown:,} more)" if n > shown else ""
    return ", ".join(texts[:shown]) + rest


def _means(values: list[np.ndarray]) -> np.ndarray:
    return np.array([np.nan if np.isnan(v).all() else np.nanmean(v) for v in values])


def _most_frequent(values: list[np.ndarray]) -> np.ndarray:
    """The first one of several equally frequent values. As in Orange, a missing value
    counts as one, after the others."""

    def most(of_cluster: np.ndarray) -> float:
        missing = np.isnan(of_cluster)
        counts = np.bincount(of_cluster[~missing].astype(int), minlength=1)
        return np.nan if missing.sum() > counts.max() else counts.argmax()

    return np.array([most(of_cluster) for of_cluster in values], dtype=float)


def _annotate(ctx: JobContext, table: Any, params: HeatMapParams, drawn: HeatMap) -> None:
    """Add the text and the colour of each drawn row."""
    if params.text is None and params.color is None:
        return
    ctx.progress(0.97, "Annotating the rows")
    groups = None
    if drawn.clusters is not None:
        codes = drawn.clusters.of(table).astype(float)
        groups = group_rows(codes, len(drawn.clusters))
    if params.text is not None:
        var = variable(table, params.text)
        values = table.get_column(var)
        if groups is None:
            drawn.text = [var.str_val(value) for value in values]
        else:
            drawn.text = [
                join_elided(
                    [var.str_val(value) for value in of_cluster[:TEXT_ROWS]], len(of_cluster)
                )
                for of_cluster in values_by_group(values, groups)
            ]
    if params.color is not None:
        var = variable(table, params.color)
        if not var.is_primitive():
            raise StatsError(f"'{var.name}' is text, so it has no colors.")
        values = column_values(table, var)
        values[~np.isfinite(values)] = np.nan
        if groups is not None:
            of_cluster = _means if var.is_continuous else _most_frequent
            values = of_cluster(values_by_group(values, groups))
        drawn.color = values


# --------------------------------------------------------------------------
# The job


def _row_parts(table: Any, split_by: int | None) -> list[HeatMapPart]:
    """All rows, or those with each value of a column, also of one that no row has; and
    last the ones without a value, if there are any."""
    if split_by is None:
        return [HeatMapPart(None, np.arange(len(table)))]
    var, codes = group_column(table, split_by)
    parts = [HeatMapPart(i, np.flatnonzero(codes == i)) for i in range(len(var.values))]
    missing = np.flatnonzero(np.isnan(codes))
    return [*parts, HeatMapPart(None, missing)] if len(missing) else parts


def _column_parts(columns: list[int], groups: list[list[int]] | None) -> list[HeatMapPart]:
    """The places in the drawn ``columns`` of each group that has any."""
    if groups is None:
        return [HeatMapPart(None, np.arange(len(columns)))]
    places = {index: place for place, index in enumerate(columns)}
    parts = [
        HeatMapPart(i, np.array([places[index] for index in group if index in places], dtype=int))
        for i, group in enumerate(groups)
    ]
    return [part for part in parts if len(part.items)]


def _check(table: Any, params: HeatMapParams, merge: bool) -> None:
    """Refuse a request that doesn't fit the table."""
    n_rows, n_features = len(table), len(table.domain.attributes)
    for index in params.columns:
        require_numeric(variable(table, index))
        if not 0 <= index < n_features:
            raise StatsError(f"'{variable(table, index).name}' isn't a feature.")
    if (params.row_clustering or params.column_clustering) and n_rows < LEAST_CLUSTERED:
        raise StatsError(TOO_FEW_ROWS)
    if merge and n_rows < LEAST_MERGED:
        raise StatsError(TOO_FEW_TO_MERGE)
    n_groups = 1
    if params.split_by is not None and not merge:
        var, _ = group_column(table, params.split_by)
        n_groups = len(var.values) + 1
    n_columns = len(params.column_groups or [0])
    if n_groups * n_columns > params.max_parts:
        raise StatsError(
            TOO_MANY_PARTS.format(rows=n_groups, columns=n_columns, most=params.max_parts)
        )
    n_drawn = min(params.clusters, n_rows) if merge else n_rows
    n_values = n_drawn * len(params.columns)
    if n_values > params.max_values:
        raise StatsError(
            TOO_MANY_VALUES.format(
                columns=len(params.columns), rows=n_drawn, values=n_values, most=params.max_values
            )
        )


def _drawn_values(ctx: JobContext, table: Any, params: HeatMapParams, merge: bool) -> HeatMap:
    """What is drawn, without its order and annotations."""
    n_rows, columns = len(table), list(params.columns)
    if not merge:
        make_room(ctx, 2 * 8 * n_rows * len(columns))
        values = feature_values(table, columns)
        if np.isnan(values).all():
            values = values[:0]
        return HeatMap(n_rows, columns, values)
    merged = merged_rows(ctx, table, columns, min(params.clusters, n_rows - 1))
    if merged is None:
        return HeatMap(n_rows, columns, np.empty((0, len(columns))))
    return HeatMap(
        n_rows,
        [columns[place] for place in merged.places],
        merged.clusters.centers,
        clusters=merged.clusters,
        counts=merged.counts,
        empty_clusters=merged.empty,
    )


def _arrange(ctx: JobContext, table: Any, params: HeatMapParams, drawn: HeatMap) -> None:
    """Split and cluster the drawn rows and columns."""
    if drawn.clusters is None:
        rows = _row_parts(table, params.split_by)
    else:
        rows = [HeatMapPart(None, np.arange(len(drawn.values)))]
    columns = _column_parts(drawn.columns, params.column_groups)
    drawn.most_row_clustering = most_clustering(len(part.items) for part in rows)
    drawn.most_column_clustering = most_clustering(len(part.items) for part in columns)
    drawn.row_clustering = min(params.row_clustering, drawn.most_row_clustering)
    drawn.column_clustering = min(params.column_clustering, drawn.most_column_clustering)
    centers = None if drawn.clusters is None else hashlib.sha256(drawn.values).hexdigest()
    key = ctx.inputs["data"], tuple(params.columns), centers
    clusterer = _Clusterer(ctx, key, drawn.values)
    drawn.rows = clusterer.parts(rows, drawn.row_clustering, columns=False)
    drawn.column_parts = clusterer.parts(columns, drawn.column_clustering, columns=True)


def _draw(ctx: JobContext, table: Any, params: HeatMapParams) -> HeatMap:
    n_values = len(table) * len(params.columns)
    merge = params.merge or len(table) > params.max_rows or n_values > params.max_values
    _check(table, params, merge)
    drawn = _drawn_values(ctx, table, params, merge)
    if len(drawn.values):
        _arrange(ctx, table, params, drawn)
        _annotate(ctx, table, params, drawn)
    return drawn


@operation(JobKind.HEAT_MAP)
def heat_map(ctx: JobContext) -> dict[str, Any]:
    """What a heat map of ``inputs["data"]`` draws (see the module's documentation), with
    :class:`HeatMapParams`. The object ``heat_map`` is a :class:`HeatMap`, and the values
    say how many ``rows`` the table has, how many are ``drawn``, whether they are
    ``merged``, and how many ``seconds`` it took."""
    started = time.perf_counter()
    table = ctx.table("data")
    try:
        drawn = _draw(ctx, table, HeatMapParams.model_validate(ctx.params))
    except (StatsError, ValidationError) as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    ctx.add_object("heat_map", drawn, description="Heat map")
    ctx.progress(1.0, "Done")
    return {
        "rows": len(table),
        "drawn": len(drawn.values),
        "merged": drawn.clusters is not None,
        "seconds": time.perf_counter() - started,
    }
