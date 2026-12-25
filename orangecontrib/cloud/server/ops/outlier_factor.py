"""The Local Outlier Factor of all rows of a table, as Orange's Outliers finds it with
scikit-learn, for many rows.

A row's factor compares the density of the rows around it, its ``k`` nearest ones, with the
densities around those. Nearly all the time goes into finding the nearest rows of each row:

* **All pairs.** scikit-learn compares each row with all others, as Orange has it do. The time
  grows with the square of the rows.
* **A tree of the rows** (a k-d tree) needs only a few of them for each row, unless there are
  many columns. With 1,000,000 rows and 5 columns it took 16 s, and all pairs 12 minutes.

Both find the same rows, but of several that are equally near they may take others.
:class:`NeighborSearch` tries what can be used with a few rows, and takes the faster one. It
finds the nearest rows of some rows at a time, so a cancelled job ends soon.

**As in Orange,** the factors that decide are those that scikit-learn gives for new rows
(``novelty=True``): each row then counts as the nearest one to itself. The threshold comes
from the factors without that. So fewer rows are outliers than the contamination says, and
with one or two neighbours hardly any. scikit-learn's documentation advises against it, but
other outliers than Orange's would surprise more.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn import config_context
from sklearn.neighbors import NearestNeighbors

from orangecontrib.cloud.server.ops.parallel import Report, in_threads

__all__ = ["FEW_ROWS", "Factors", "NeighborSearch", "bytes_needed"]

#: scikit-learn does all the work for so many rows, as in Orange, with the same result also
#: where rows are equally near.
FEW_ROWS = 10_000
#: The metrics that a tree can use, and for which scikit-learn compares all pairs on all cores.
FAST_METRICS = frozenset({"euclidean", "manhattan", "minkowski"})
#: A tree isn't tried with more columns: it would have to look at nearly all rows.
MOST_TREE_COLUMNS = 40
#: How many pairs each core compares at a time (about 0.8 s), and for the other metrics,
#: whose distances are all in memory first, all cores.
PAIRS_AT_ONCE, STORED_PAIRS = 100_000_000, 2**25
#: How many rows a core looks up in a tree at a time, and in the trial.
TREE_ROWS, TRIAL_ROWS = 200, 25
#: How many neighbours' numbers are worked on at a time.
VALUES_AT_ONCE = 2**22
#: scikit-learn's: against a division by zero.
TINY = 1e-10


def bytes_needed(n_rows: int, n_neighbors: int) -> int:
    """The memory for the nearest rows of each row, their distances and what follows, and for
    the pairs that are compared at a time (measured)."""
    return n_rows * (12 * (n_neighbors + 1) + 40) + 24 * STORED_PAIRS


class _Way:
    """A way to find the nearest rows: ``n_rows`` at a time on each of ``at_once`` cores, or
    on all cores together."""

    def __init__(self, X: Any, algorithm: str, metric: str, n_rows: int, at_once: int):
        self.model = NearestNeighbors(algorithm=algorithm, metric=metric).fit(X)
        self.n_rows, self.at_once = n_rows, at_once

    def nearest(
        self, X: Any, k: int, report: Report, n_rows: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The distances of the ``k`` nearest rows to each row of ``X``, and which they are."""
        n_rows = n_rows or self.n_rows
        distances = np.empty((X.shape[0], k))
        rows = np.empty((X.shape[0], k), dtype=np.int32)

        def find(start: int) -> None:
            part = slice(start, start + n_rows)
            with config_context(working_memory=STORED_PAIRS * 8 // 2**20):
                distances[part], rows[part] = self.model.kneighbors(X[part], k)

        in_threads(find, range(0, X.shape[0], n_rows), self.at_once, report)
        return distances, rows

    def seconds(self, X: Any, k: int, n_rows: int) -> float:
        """How long it takes for all rows of ``X``, about: some of them are timed,
        ``n_rows`` on each core."""
        n_timed = min(n_rows * self.at_once, X.shape[0])
        some = X[np.linspace(0, X.shape[0] - 1, n_timed).astype(int)]
        started = time.perf_counter()
        self.nearest(some, k, lambda done, total: None, n_rows)
        return (time.perf_counter() - started) * X.shape[0] / n_timed


class NeighborSearch:
    """Finds the ``k`` nearest among the rows ``X`` to rows, in the way that is the fastest
    for them. :attr:`seconds` is how long that takes for all of them, about."""

    def __init__(self, X: Any, k: int, metric: str, threads: int):
        self.X, self.k = X, k
        n_rows, n_columns = X.shape
        if metric in FAST_METRICS:
            at_once = max(256, PAIRS_AT_ONCE * threads // n_rows)
            ways = [(_Way(X, "brute", metric, at_once, 1), at_once)]
            if not hasattr(X, "tocsr") and n_columns <= MOST_TREE_COLUMNS:
                ways.append((_Way(X, "kd_tree", metric, TREE_ROWS, threads), TRIAL_ROWS))
        else:
            at_once = max(1, STORED_PAIRS // threads // n_rows)
            ways = [(_Way(X, "brute", metric, at_once, threads), at_once)]
        times = [way.seconds(X, k + 1, n_timed) for way, n_timed in ways]
        self.seconds = min(times)
        self.way = ways[times.index(self.seconds)][0]


def _others(distances: np.ndarray, rows: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """The nearest rows but for the row itself, for rows that are at ``first`` and after it,
    as scikit-learn leaves them out: if a row isn't among its nearest ones, because more
    rows are equal to it, the first one goes."""
    kept = rows != np.arange(first, first + len(rows))[:, None]
    kept[kept.all(axis=1), 0] = False
    shape = len(rows), rows.shape[1] - 1
    return distances[kept].reshape(shape), rows[kept].reshape(shape)


class Factors:
    """The local outlier factors of the rows of ``search``, and of others among them.
    scikit-learn gives them with the opposite sign, and so does this class."""

    def __init__(self, search: NeighborSearch, report: Report):
        self.search = search
        # One more than the neighbours: a row is also its own.
        self.nearest = search.way.nearest(search.X, search.k + 1, report)
        distances, rows = self.nearest
        parts = self._parts(len(rows))
        #: How far the kth neighbour is, the density around each row, and its factor if it
        #: isn't its own neighbour: scikit-learn's ``negative_outlier_factor_``.
        self.reach, self.densities, self.negative = (np.empty(len(rows)) for _ in range(3))
        for part in parts:
            self.reach[part] = _others(distances[part], rows[part], part.start)[0][:, -1]
        for part in parts:
            others = _others(distances[part], rows[part], part.start)
            self.densities[part] = self._density(*others)
        for part in parts:
            _, others = _others(distances[part], rows[part], part.start)
            self.negative[part] = self._compared(others, self.densities[part])

    def _parts(self, n_rows: int) -> list[slice]:
        step = max(1, VALUES_AT_ONCE // (self.search.k + 1))
        return [slice(start, start + step) for start in range(0, n_rows, step)]

    def _density(self, distances: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return 1.0 / (np.maximum(distances, self.reach[rows]).mean(axis=1) + TINY)

    def _compared(self, rows: np.ndarray, densities: np.ndarray) -> np.ndarray:
        return -np.mean(self.densities[rows] / densities[:, None], axis=1)

    def of(self, X: Any, report: Report) -> np.ndarray:
        """The factors of the rows ``X``. Those of ``search`` are among their own neighbours."""
        k = self.search.k
        if X is self.search.X:
            distances, rows = (found[:, :k] for found in self.nearest)
        else:
            distances, rows = self.search.way.nearest(X, k, report)
        negative = np.empty(len(rows))
        for part in self._parts(len(rows)):
            density = self._density(distances[part], rows[part])
            negative[part] = self._compared(rows[part], density)
        return negative
