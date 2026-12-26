"""The jobs of Cloud DBSCAN, with the clusters of Orange's DBSCAN
(:mod:`.density_clusters`).

``k_distances`` prepares all rows as Orange's widget does, with Orange's own code: a column for
each value of a categorical feature, all of them normalized if the user wants, and missing
values as the column's mean. Then it finds the nearest rows of each row. They stay on the
machine, and the job's values are the curve of the distances that the widget plots, with the
distance that Orange's widget proposes.

``dbscan`` finds the clusters for a distance with these nearest rows. So another distance, which
the user chooses in the plot, takes a small part of the time.

**Orange's plot** shows the distances of at most 1,000 random rows to their neighbours among
the same 1,000 rows, which are farther away than among all rows. Here they are those of all
rows. As in Orange, they aren't the distances to the kth neighbour for ``min_samples`` k, but to
the next one (and a core row needs only k - 1 others): with these, the proposed distance is
Orange's for tables with up to 1,000 rows.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.clusters import FoundClusters
from orangecontrib.cloud.protocol.jobs import DBSCANParams, JobKind, KDistancesParams, ObjectKind
from orangecontrib.cloud.server.ops.nearest_rows import search_bytes
from orangecontrib.cloud.server.ops.parallel import JobProgress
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
from orangecontrib.cloud.server.worker import JobContext, operation

__all__ = ["dbscan", "k_distances"]

#: Orange's: the share of the rows whose distances are larger than the proposed one, and the
#: least distance.
DEFAULT_CUT, LEAST_EPS = 0.1, 0.01
#: About how many points of the curve the widget gets, along each axis.
CURVE_POINTS = 1000
#: A normalized value that is less comes from rounding: the mean, for a missing one.
NOISE = 1e-14

TOO_FEW_ROWS = (  # the message of Orange's widget
    "Not enough unique data instances. At least two rows (with any defined values) are required."
)
SPARSE = 'Sparse data can\'t be normalized. Turn off "Normalize features".'
TOO_LARGE = (
    "DBSCAN needs about {needed:.1f} GB of memory for {rows:,} rows with {columns:,} columns, "
    "but the machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, or "
    "fewer core point neighbors or features{categories}."
)
TOO_LARGE_CLUSTERS = (
    "Finding the clusters of {rows:,} rows needs about {needed:.1f} GB of memory, but the "
    "machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, or fewer "
    "rows (Cloud Data Sampler)."
)
TOO_LONG = (
    "Comparing {rows:,} rows with each other would take {{time}} on this machine. Use fewer "
    "features, which is faster with up to 10 or so, or fewer rows (Cloud Data Sampler)."
)
TOO_MANY = (
    "There are {:,} clusters, too many for a column. Choose a larger neighborhood distance or "
    "more core point neighbors."
)


def _check_rows(table: Any) -> None:
    """Refuse a table without two rows to compare, as Orange's widget does."""
    check_rows(table)
    if hasattr(table.X, "tocsr"):
        n_rows = len(table)
    else:
        n_rows, step = 0, max(1, 2**22 // table.X.shape[1])
        for start in range(0, len(table), step):
            n_rows += np.count_nonzero(~np.isnan(table.X[start : start + step]).all(axis=1))
            if n_rows > 1:
                break
    if n_rows < 2:
        raise refuse(TOO_FEW_ROWS)


def _prepared(table: Any, params: KDistancesParams) -> Any:
    """The rows' values as Orange's widget gives them to DBSCAN."""
    from Orange.data import Domain
    from Orange.preprocess import Continuize, Normalize, SklImpute

    data = table.transform(Domain(table.domain.attributes))
    for preprocessor in (Continuize(), *([Normalize()] if params.normalize else []), SklImpute()):
        if data.domain.attributes:  # SklImpute fails without any
            data = preprocessor(data)
    if not data.domain.attributes:
        raise refuse(NO_VALUES)
    if hasattr(data.X, "tocsr"):
        return data.X.tocsr()
    if params.normalize and params.metric == "cosine":
        # What rounding leaves of a mean, or of a constant feature, would be a direction.
        with data.unlocked(data.X):
            data.X[:, data.X.min(axis=0) == data.X.max(axis=0)] = 0.0
            data.X[np.abs(data.X) < NOISE] = 0.0
    return np.ascontiguousarray(data.X)


def _curve(distances: np.ndarray) -> dict[str, Any]:
    """The values for the widget's plot of all rows' ``distances``, the largest first: those at
    some of their ``ranks``, close enough to look like all. ``cut`` is the rank of the distance
    that Orange proposes, ``eps``, and ``last`` the last one that can be chosen."""
    distances = np.sort(distances)[::-1]
    cut = int(DEFAULT_CUT * len(distances))
    eps = distances[cut]
    if eps < LEAST_EPS:
        larger = distances[distances >= LEAST_EPS]
        eps = larger[-1] if len(larger) else LEAST_EPS
        cut = int(np.abs(distances - eps).argmin())
    last = max(int(np.count_nonzero(distances > LEAST_EPS)) - 1, 0)
    along = np.linspace(0, len(distances) - 1, CURVE_POINTS)
    levels = np.linspace(distances[-1], distances[0], CURVE_POINTS)
    down = len(distances) - 1 - np.searchsorted(distances[::-1], levels[:-1])
    # Both ends of a step.
    ranks = np.concatenate([along, down, np.minimum(down + 1, len(distances) - 1), [cut, last]])
    ranks = np.unique(ranks.astype(int))
    return {
        "ranks": ranks.tolist(),
        "distances": distances[ranks].tolist(),
        "eps": float(eps),
        "cut": cut,
        "last": last,
    }


@operation(JobKind.K_DISTANCES)
def k_distances(ctx: JobContext) -> dict[str, Any]:
    """Find the nearest rows of each row of ``inputs["data"]``, with
    :class:`KDistancesParams`. The result is the object ``neighbors`` for ``dbscan`` jobs, and
    the values ``rows``, ``neighbor`` (the number of the neighbour whose distances the curve
    shows), those of :func:`_curve` and ``expected_seconds``; or only the first and the last
    one, if that is more than ``most_seconds``."""
    from orangecontrib.cloud.server.ops import density_clusters

    table = ctx.table("data")
    try:
        params = KDistancesParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc
    _check_rows(table)
    if params.normalize and stays_sparse(table):
        raise refuse(SPARSE)
    n_rows = len(table)
    ctx.progress(0.0, f"Preparing {n_rows:,} rows")
    check_values(ctx, table, "The rows can't be compared")
    values = prepared_bytes(table)
    working = 2 * values + 64 * n_rows + search_bytes(n_rows, params.min_samples + 2)
    if n_rows <= density_clusters.FEW_ROWS:
        working = density_clusters.FEW_ROWS_BYTES * n_rows**2
    check_memory(ctx, table, max(PREPARED_COPIES * values, values + working), TOO_LARGE)
    X = _prepared(table, params)
    run = JobProgress(ctx, f"Comparing {n_rows:,} rows")
    ctx.check_cancelled()
    near = density_clusters.compare(X, params.metric, params.min_samples, run.threads)
    del X
    if run.only_says(near.seconds, params.most_seconds, TOO_LONG.format(rows=n_rows)):
        return {"rows": n_rows, "expected_seconds": near.seconds}
    expected, started = near.seconds, time.perf_counter()
    near.find(run.progress(0.1, 0.9))
    near.seconds = time.perf_counter() - started
    neighbor = min(params.min_samples + 1, n_rows - 1)
    curve = _curve(near.row_distances(neighbor))
    ctx.check_cancelled()
    ctx.add_object("neighbors", near, ObjectKind.OTHER, "Nearest rows")
    return {"rows": n_rows, "neighbor": neighbor, **curve, "expected_seconds": expected}


@operation(JobKind.DBSCAN)
def dbscan(ctx: JobContext) -> dict[str, Any]:
    """Find the clusters of the rows whose nearest rows are ``inputs["neighbors"]``, with
    :class:`DBSCANParams`. The result is the object ``clusters``, a :class:`FoundClusters`, and
    the values ``rows``, ``clusters``, ``core`` (how many core rows), ``unclustered`` (rows in
    no cluster) and ``expected_seconds``; or only the first and the last one, if that is more
    than ``most_seconds``."""
    near = ctx.object("neighbors")
    try:
        params = DBSCANParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc
    check_free(ctx, near.clusters_bytes, TOO_LARGE_CLUSTERS, rows=near.n_rows)
    run = JobProgress(ctx, "Finding the clusters")
    seconds = near.clusters_share * near.seconds
    if run.only_says(seconds, params.most_seconds, TOO_LONG.format(rows=near.n_rows)):
        return {"rows": near.n_rows, "expected_seconds": seconds}
    found = near.clusters(params.eps, run.progress, run.threads)
    if found.n_clusters > MOST_CLUSTERS:
        raise refuse(TOO_MANY.format(found.n_clusters))
    ctx.check_cancelled()
    kept = FoundClusters(found.labels, found.is_core)
    ctx.add_object("clusters", kept, ObjectKind.OTHER, "Clusters (DBSCAN)")
    return {
        "rows": near.n_rows,
        "clusters": found.n_clusters,
        "core": int(np.count_nonzero(found.is_core)),
        "unclustered": int(np.count_nonzero(found.labels < 0)),
        "expected_seconds": seconds,
    }
