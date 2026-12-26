"""The jobs of Cloud Louvain Clustering, with the clusters of Orange's Louvain Clustering
(:mod:`.communities`).

``neighbor_graph`` prepares all rows as Orange's widget does, finds the nearest rows of each one,
and connects them. The graph stays on the machine, so ``louvain`` jobs find its communities for
another resolution without comparing the rows again.

**Few rows** (:data:`FEW_ROWS`) are prepared and compared with Orange's own code, the same calls
as in its widget. So the clusters are Orange's also where several rows are equally near, and
rounding decides which of them are the nearest ones. **Many rows** are compared in the fastest
way (:mod:`.nearest_rows`), and their principal components are exact, where Orange has
scikit-learn estimate those of many columns (:mod:`.pca`).

**The communities** are found by Python code that holds its lock, so a process does it, which
ends when the job is cancelled.
"""

from __future__ import annotations

import mmap
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError
from sklearn.neighbors import NearestNeighbors

from orangecontrib.cloud.protocol.clusters import FoundClusters
from orangecontrib.cloud.protocol.jobs import (
    JobKind,
    LouvainParams,
    NeighborGraphParams,
    ObjectKind,
)
from orangecontrib.cloud.protocol.principal_components import numeric_features
from orangecontrib.cloud.server.ops import communities as search
from orangecontrib.cloud.server.ops import pca
from orangecontrib.cloud.server.ops.communities import Graph, communities, connected
from orangecontrib.cloud.server.ops.nearest_rows import NeighborSearch, directions, search_bytes
from orangecontrib.cloud.server.ops.parallel import (
    JobProgress,
    Progress,
    Report,
    in_processes,
)
from orangecontrib.cloud.server.ops.prepared_rows import (
    MOST_CLUSTERS,
    NO_VALUES,
    PREPARED_COPIES,
    check_free,
    check_memory,
    check_rows,
    check_values,
    prepared_bytes,
    refuse,
    stays_sparse,
)
from orangecontrib.cloud.server.worker import JobCancelled, JobContext, operation

__all__ = ["FEW_ROWS", "louvain", "neighbor_graph"]

#: Orange's own code does the work for so many rows, but for the graph.
FEW_ROWS = 10_000
#: The seed of Orange's widget, for the components and for the communities.
RANDOM_STATE = 0

TOO_FEW_ROWS = "At least 2 data instances are required"
ONLY_ZEROS = (
    "Cosine distances aren't defined for {:,} of the rows, in which all features are 0. Leave "
    "them out with Select Rows, or choose another distance."
)
TOO_LARGE = (
    "The graph of the nearest neighbors needs about {needed:.1f} GB of memory for {rows:,} rows "
    "with {columns:,} columns, but the machine has {free:.1f} GB free. Choose a larger machine "
    "size in Cloud settings, or fewer neighbors or features{categories}."
)
TOO_LONG = (
    "Comparing {rows:,} rows with each other would take {{time}} on this machine. Use fewer PCA "
    "components, which is faster with up to 10 or so, or fewer rows (Cloud Data Sampler)."
)
TOO_LARGE_COMMUNITIES = (
    "Finding the clusters of {rows:,} rows needs about {needed:.1f} GB of memory, but the "
    "machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, or fewer "
    "rows (Cloud Data Sampler)."
)
TOO_LONG_COMMUNITIES = (
    "Finding the clusters of {rows:,} rows would take {{time}} on this machine. Use fewer "
    "neighbors, or fewer rows (Cloud Data Sampler)."
)
TOO_MANY = "There are {:,} clusters, too many for a column. Choose more neighbors."


def _usable(domain: Any, counts: np.ndarray) -> np.ndarray:
    """Which features give the rows a value, by how many values each has. Orange leaves out
    the others: those without values, and categorical ones with one category."""
    return np.array(
        [
            count > 0 and (var.is_continuous or len(var.values) > 1)
            for var, count in zip(domain.attributes, counts, strict=True)
        ]
    )


def _normalized(table: Any, constant: np.ndarray, usable: np.ndarray) -> Any:
    """The table with the features divided by their deviations, as Orange's widget does it,
    but without constant ones for which rounding left a deviation."""
    from Orange.data import Domain
    from Orange.preprocess import Normalize

    data = Normalize(center=False)(table)
    variables = data.domain.attributes
    factors = [getattr(var.compute_value, "factor", 1) for var in variables]
    kept = ~(constant & (np.array(factors) != 1))
    if kept.all():
        return data
    if not (kept & usable).any():  # all rows are equal, which one of the features says
        kept[np.argmax(usable)] = True
    return data.transform(Domain([variables[i] for i in np.flatnonzero(kept)]))


def _values(data: Any, params: NeighborGraphParams, progress: Progress) -> Any:
    """The values to compare: the rows' principal components, or their features with
    missing values as the column's mean."""
    from Orange.clustering.louvain import Louvain
    from Orange.projection import PCA

    if params.components is None:
        return Louvain().preprocess(data).X
    if len(data) <= FEW_ROWS:
        return PCA(n_components=params.components, random_state=RANDOM_STATE)(data)(data).X
    report = progress(0.0, 0.1)
    variables, n = numeric_features(data.domain), params.components
    found = pca.principal_components(data, variables, n, normalize=False, report=report)
    used, X = [variables[i] for i in found.columns], np.empty((len(data), len(found)))
    rows = pca.ColumnValues(data, used)
    for part in rows.slices(0):
        report(part.start, len(data))
        X[part] = found.of_rows(rows.part(part))
    return X


class _NearestRows:
    """Finds the nearest rows of each row, itself usually among them. :attr:`seconds` is how
    long that takes, about."""

    def __init__(self, X: Any, params: NeighborGraphParams, threads: int):
        self.k, self.metric = min(params.neighbors, X.shape[0] - 1), params.metric
        few = X.shape[0] <= FEW_ROWS
        if self.metric == "cosine":
            # As in Orange: the nearest ones by the angle are those of the rows of length 1.
            found, zeros = directions(X)
            if zeros.any():
                raise refuse(ONLY_ZEROS.format(np.count_nonzero(zeros)))
            as_orange = few and not hasattr(X, "tocsr")
            X = X / np.linalg.norm(X, axis=1)[:, None] if as_orange else found
            self.metric = "euclidean"
        self.X, self.seconds = X, 0.0
        self.search = None if few else NeighborSearch(X, self.k - 1, self.metric, threads)
        if self.search is not None:
            self.seconds = self.search.seconds

    def find(self, report: Report) -> np.ndarray:
        """The numbers of these rows, the nearest first."""
        if self.search is not None:
            return self.search.way.nearest(self.X, self.k, report)[1]
        model = NearestNeighbors(n_neighbors=self.k, metric=self.metric).fit(self.X)
        return model.kneighbors(self.X, return_distance=False).astype(np.int32)


def _params(ctx: JobContext, model: type[BaseModel]) -> Any:
    try:
        return model.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc


@operation(JobKind.NEIGHBOR_GRAPH)
def neighbor_graph(ctx: JobContext) -> dict[str, Any]:
    """Connect each row of ``inputs["data"]`` with its nearest rows, with
    :class:`NeighborGraphParams`. The result is the object ``graph`` for ``louvain`` jobs, and
    the values ``rows`` and ``expected_seconds``; or only the values, if the work would take
    more than ``most_seconds``."""
    table, params = ctx.table("data"), _params(ctx, NeighborGraphParams)
    check_rows(table)
    n_rows = len(table)
    if n_rows < 2:
        raise refuse(TOO_FEW_ROWS)
    ctx.progress(0.0, f"Preparing {n_rows:,} rows")
    found = check_values(ctx, table, "The rows can't be compared")
    usable = _usable(table.domain, found.counts)
    if not usable.any():
        raise refuse(NO_VALUES)
    _check_memory(ctx, table, params)
    run = JobProgress(ctx, f"Comparing {n_rows:,} rows")
    data = _normalized(table, found.constant, usable) if params.normalize else table
    ctx.check_cancelled()
    X = _values(data, params, run.progress)
    del data
    ctx.check_cancelled()
    nearest = _NearestRows(X, params, run.threads)
    values = {"rows": n_rows, "expected_seconds": nearest.seconds}
    if run.only_says(nearest.seconds, params.most_seconds, TOO_LONG.format(rows=n_rows)):
        return values
    near = nearest.find(run.progress(0.1, 0.8))
    del nearest, X
    graph = connected(near, run.threads, run.progress(0.8, 0.95))
    ctx.check_cancelled()
    ctx.add_object("graph", graph, ObjectKind.OTHER, "Graph of the nearest rows")
    return values


def _check_memory(ctx: JobContext, table: Any, params: NeighborGraphParams) -> None:
    n_rows, values = len(table), prepared_bytes(table)
    preparing, compared = PREPARED_COPIES * values, values
    if params.components is not None:
        variables = numeric_features(table.domain)
        made_dense = params.normalize and not stays_sparse(table)
        preparing += pca.memory_needed(
            table, variables, params.components, normalize=False, made_dense=made_dense
        )
        compared = min(8 * n_rows * params.components, values)
    comparing = 3 * compared + search_bytes(n_rows, params.neighbors)
    making = search.graph_bytes(n_rows, params.neighbors)
    needed = max(preparing, comparing, making, search.search_bytes(n_rows))
    check_memory(ctx, table, needed, TOO_LARGE)


class _Watched:
    """Work in a process that says how far it is, and that can be told to stop when it runs in
    a thread."""

    def __init__(self) -> None:
        # Shared with the processes that are forked from this one.
        self.numbers = np.frombuffer(mmap.mmap(-1, 16), dtype=np.int64)

    def passed(self, n: int) -> None:
        """The work did ``n`` more of its steps."""
        self.numbers[0] += n
        if self.numbers[1]:
            raise JobCancelled()

    def reported(self, report: Report, total: float) -> Report:
        """Calls ``report`` for about ``total`` steps, and tells the work when that fails."""

        def watch(done: int, parts: int) -> None:
            try:
                report(min(int(self.numbers[0]), int(0.95 * total)), int(total))
            except JobCancelled:
                self.numbers[1] = 1
                raise

        return watch


@operation(JobKind.LOUVAIN)
def louvain(ctx: JobContext) -> dict[str, Any]:
    """Find the communities in ``inputs["graph"]``, with :class:`LouvainParams`. The result is
    the object ``clusters``, a :class:`FoundClusters`, and the values ``rows``, ``clusters``
    and ``expected_seconds``; or only the first and the last one, if that is more than
    ``most_seconds``."""
    graph: Graph = ctx.object("graph")
    params = _params(ctx, LouvainParams)
    n_rows = len(graph.starts) - 1
    check_free(ctx, search.search_bytes(n_rows), TOO_LARGE_COMMUNITIES, rows=n_rows)
    run = JobProgress(ctx, f"Finding the clusters of {n_rows:,} rows")
    seconds = search.expected_seconds(graph)
    values = {"rows": n_rows, "expected_seconds": seconds}
    if run.only_says(seconds, params.most_seconds, TOO_LONG_COMMUNITIES.format(rows=n_rows)):
        return values
    watched = _Watched()

    def find(_: int) -> np.ndarray:
        return communities(graph, params.resolution, RANDOM_STATE, watched.passed)

    report = watched.reported(run.progress(0.0, 0.95), search.expected_visits(graph))
    labels = in_processes(ctx, find, 1, report)[0]
    ctx.check_cancelled()
    n_clusters = int(labels.max()) + 1
    if n_clusters > MOST_CLUSTERS:
        raise refuse(TOO_MANY.format(n_clusters))
    ctx.add_object("clusters", FoundClusters(labels), ObjectKind.OTHER, "Clusters (Louvain)")
    return values | {"clusters": n_clusters}
