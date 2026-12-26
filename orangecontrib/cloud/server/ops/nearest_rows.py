"""The nearest rows of each row of a table, for many rows: for Cloud Outliers' Local Outlier
Factor, Cloud DBSCAN, Cloud Louvain Clustering and Cloud Manifold Learning.

There are several ways to find them, and which is the fastest depends on the values:

* **All pairs.** scikit-learn compares each row with all others, as Orange has it do. The time
  grows with the square of the rows.
* **A tree of the rows** (a k-d tree) needs only a few of them for each row, unless there are
  many columns. SciPy's looks up the rows in the order in which its leaves have them, so
  that the numbers for the next row are in the processor's cache. It is the faster one,
  unless many rows are equal: these are all in one leaf. scikit-learn's splits them.

All find the same rows, but of several that are equally near they may take others.
:class:`NeighborSearch` tries what can be used with a few rows, and takes the fastest. It
finds the nearest rows of some rows at a time, so a cancelled job ends soon.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors

from orangecontrib.cloud.server.ops.parallel import Report, in_threads

__all__ = [
    "POWERS",
    "NeighborSearch",
    "Way",
    "all_pairs",
    "all_pairs_bytes",
    "few_stored",
    "directions",
    "lengths",
    "search_bytes",
    "without_itself",
]

#: The metrics that a tree can use, and for which scikit-learn compares all pairs on all
#: cores, with the power of the differences that they add up.
POWERS = {"euclidean": 2, "manhattan": 1, "minkowski": 2, "chebyshev": np.inf}
#: A tree isn't tried with more columns: it would have to look at nearly all rows.
MOST_TREE_COLUMNS = 40
#: How many pairs each core compares at a time (about 0.8 s), and for the other metrics,
#: whose distances are all in memory first, all cores.
PAIRS_AT_ONCE, STORED_PAIRS = 100_000_000, 2**25
#: scikit-learn's memory for comparing all pairs: for each one that is in memory, with the
#: metrics that need it, and with the others (measured).
PAIR_BYTES, OTHER_BYTES = 50, 1.5e8
#: How many rows a core looks up in a tree at a time, and in the trial.
TREE_ROWS, TRIAL_ROWS = 200, 25


def few_stored() -> Any:
    """scikit-learn's setting to have at most :data:`STORED_PAIRS` distances in memory."""
    return config_context(working_memory=STORED_PAIRS * 8 // 2**20)


def all_pairs_bytes(n_rows: int, metric: str) -> float:
    """The memory with which scikit-learn compares all pairs of rows, with :func:`few_stored`."""
    return OTHER_BYTES if metric in POWERS else PAIR_BYTES * min(n_rows**2, STORED_PAIRS)


def search_bytes(n_rows: int, k: int) -> int:
    """The memory for the ``k`` nearest rows of each row and their distances, and for the
    pairs that are compared at a time (measured)."""
    return n_rows * 12 * k + 24 * STORED_PAIRS


def without_itself(
    distances: np.ndarray, rows: np.ndarray, first: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """The nearest rows but for the row itself, for rows that are at ``first`` and after it,
    as scikit-learn leaves them out: if a row isn't among its nearest ones, because more
    rows are equal to it, the first one goes."""
    kept = rows != np.arange(first, first + len(rows))[:, None]
    kept[kept.all(axis=1), 0] = False
    shape = len(rows), rows.shape[1] - 1
    return distances[kept].reshape(shape), rows[kept].reshape(shape)


def directions(X: Any) -> tuple[Any, np.ndarray]:
    """The rows scaled to the length 1, without those that have only zeros, and which these
    are."""
    if hasattr(X, "tocsr"):
        X = X.tocsr(copy=True)
        largest = abs(X).max(axis=1).toarray().ravel()
    else:
        largest = np.abs(X).max(axis=1)
    zeros = largest == 0
    if zeros.any():
        X, largest = X[~zeros], largest[~zeros]
    # First by the largest value: the squares of very small ones are 0.
    X = _divided(X, largest)
    return _divided(X, lengths(X)), zeros


def _divided(X: Any, by: np.ndarray) -> Any:
    """The rows of ``X`` divided by numbers."""
    if not hasattr(X, "tocsr"):
        return X / by[:, None]
    X.data /= np.repeat(by, np.diff(X.indptr))
    return X


def lengths(X: Any) -> np.ndarray:
    """The Euclidean length of each row."""
    if hasattr(X, "tocsr"):
        return np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    return np.sqrt(np.einsum("ij,ij->i", X, X))


class Way:
    """A way to find the nearest among the rows ``X``: ``n_rows`` at a time on each of
    ``at_once`` cores, or on all cores together."""

    #: The order in which the rows ``X`` are looked up the fastest; ``None``: as they are.
    order: np.ndarray | None = None

    def __init__(self, X: Any, n_rows: int, at_once: int):
        self.X, self.n_rows, self.at_once = X, n_rows, at_once

    def look_up(self, rows: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The distances of the ``k`` nearest rows to each of ``rows``, and which they are."""
        raise NotImplementedError

    def nearest(
        self, X: Any, k: int, report: Report, n_rows: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The same for many rows ``X``, on all cores."""
        n_rows = n_rows or self.n_rows
        order = self.order if X is self.X else None
        distances = np.empty((X.shape[0], k))
        rows = np.empty((X.shape[0], k), dtype=np.int32)

        def find(start: int) -> None:
            part = slice(start, start + n_rows)
            if order is not None:
                part = order[part]
            distances[part], rows[part] = self.look_up(X[part], k)

        in_threads(find, range(0, X.shape[0], n_rows), self.at_once, report)
        return distances, rows

    def seconds(self, k: int, n_rows: int) -> float:
        """How long it takes for all rows, about: some of them are timed, ``n_rows`` on each
        core."""
        total = self.X.shape[0]
        n_timed = min(n_rows * self.at_once, total)
        some = np.linspace(0, total - 1, n_timed).astype(int)
        if self.order is not None and n_timed < total:
            starts = np.linspace(0, total - n_rows, self.at_once).astype(int)
            some = self.order[(starts[:, None] + np.arange(n_rows)).ravel()]
        chosen = self.X[some]
        started = time.perf_counter()
        self.nearest(chosen, k, lambda done, total: None, n_rows)
        return (time.perf_counter() - started) * total / n_timed


class _Estimator(Way):
    """scikit-learn's."""

    def __init__(self, X: Any, algorithm: str, metric: str, n_rows: int, at_once: int):
        super().__init__(X, n_rows, at_once)
        #: scikit-learn compares all pairs by x² - 2xy + y². Between large numbers, such as
        #: times, that loses the small distances. So the values are centered first.
        self.center: np.ndarray | None = None
        if algorithm == "brute" and POWERS.get(metric) == 2 and not hasattr(X, "tocsr"):
            self.center = X.mean(axis=0)
            X = X - self.center
        self.model = NearestNeighbors(algorithm=algorithm, metric=metric).fit(X)

    def look_up(self, rows: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.center is not None:
            rows = rows - self.center
        with few_stored():
            return self.model.kneighbors(rows, k)


class _Tree(Way):
    """SciPy's k-d tree."""

    def __init__(self, X: np.ndarray, metric: str, threads: int):
        super().__init__(X, TREE_ROWS, threads)
        self.tree, self.power = cKDTree(X), POWERS[metric]
        self.order = self.tree.indices

    def look_up(self, rows: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        return self.tree.query(rows, np.arange(1, k + 1), p=self.power)


def all_pairs(X: Any, metric: str, threads: int) -> Way:
    """The way that compares each row with all rows ``X``."""
    n_rows = X.shape[0]
    if metric in POWERS:
        return _Estimator(X, "brute", metric, max(256, PAIRS_AT_ONCE * threads // n_rows), 1)
    return _Estimator(X, "brute", metric, max(1, STORED_PAIRS // threads // n_rows), threads)


class NeighborSearch:
    """Finds the ``k`` nearest among the rows ``X`` to rows, in the way that is the fastest
    for them. :attr:`seconds` is how long that takes for all of them, about."""

    def __init__(self, X: Any, k: int, metric: str, threads: int):
        self.X, self.k = X, k
        pairs = all_pairs(X, metric, threads)
        ways = [(pairs, pairs.n_rows)]
        if metric in POWERS and not hasattr(X, "tocsr") and X.shape[1] <= MOST_TREE_COLUMNS:
            ways.append((_Tree(X, metric, threads), TRIAL_ROWS))
            split = _Estimator(X, "kd_tree", metric, TREE_ROWS, threads)
            ways.append((split, TRIAL_ROWS))
        times = [way.seconds(k + 1, n_timed) for way, n_timed in ways]
        self.seconds = min(times)
        self.way = ways[times.index(self.seconds)][0]
