"""Clusters of a table's rows by their density, as scikit-learn's DBSCAN finds them, also for
many rows and in little memory.

**Few rows** (:data:`FEW_ROWS`) are left to scikit-learn, with the same calls as in Orange's
widget (:class:`FewRows`). For more rows, there is :class:`NearRows`.

scikit-learn first collects the neighbourhood of each row, that is, all rows within the
distance ``eps``. With a large ``eps`` these are nearly all pairs of rows. Here two steps
need only the few nearest rows of each one:

1. :meth:`NearRows.find` finds these, once for each number of neighbours (:mod:`.nearest_rows`).
   They tell for any ``eps`` which rows are core rows, that is, have enough others around
   them, and to which clusters the rows at their borders belong. The plot of the distances
   comes from them too.
2. :meth:`NearRows.clusters` joins the core rows that are near each other. Most of these are
   among the nearest rows already. What is left are groups of core rows that may be connected
   by others than their nearest ones. For each two halves of the groups, the rows of the
   smaller half look for the nearest row in the other one (:class:`_Joining`), until no two
   groups are near each other.

**Equal rows count once.** Tables with few different values, such as categories, would
otherwise need the square of the rows. So the work is done for the different rows
(*points*), and each has a weight, the number of its rows.

**Cosine distances** are Euclidean ones between the rows scaled to the length 1: half of the
square. A row with only zeros has no direction. For scikit-learn, its distance to every other
row is 1, and so it is here (:attr:`NearRows.zeros`).

**Rounding.** The distance that the user chooses in the plot is one between two rows, and if the
features have few different values, many pairs of rows have the same one. For scikit-learn,
rounding decides which of these are near each other. The square of the square root of 6 is less
than 6, so rows at just this distance are none of them. Here, all that differ by less than
:data:`TIES` count as equal. For few rows, the result is Orange's.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.metrics import pairwise_distances

from orangecontrib.cloud.server.ops.nearest_rows import (
    POWERS,
    NeighborSearch,
    all_pairs,
    directions,
    lengths,
)
from orangecontrib.cloud.server.ops.parallel import Progress, Report, in_threads

__all__ = ["FEW_ROWS", "FEW_ROWS_BYTES", "Clusters", "FewRows", "NearRows", "compare"]

#: scikit-learn does all the work for so many rows. All pairs of them fit into 200 MB.
FEW_ROWS, FEW_ROWS_BYTES = 5000, 24
#: Distances that differ by a smaller share are equal.
TIES = 1e-10
#: Groups with so few points together are compared at once, all with all.
FEW_POINTS = 1024
#: How many points a core looks up at a time, and how many values of pairs it works on.
POINTS_AT_ONCE, VALUES_AT_ONCE = 1000, 2**20
#: The time to find the clusters, as a share of that for the nearest rows, without a tree and
#: with one (measured; with a tree mostly 0.05, but up to 0.7 for a very large distance).
PAIRS_SHARE, TREE_SHARE = 0.5, 0.25
#: Of how many of their nearest points the core points are joined at a time.
NEAREST_AT_ONCE = 8


def _different_rows(X: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Which rows of ``X`` are the first ones of their kind, and for each row the place of its
    kind among these; ``None`` if no two rows are equal."""
    keys = np.zeros(len(X), dtype=np.uint64)
    factors = np.random.default_rng(0).integers(2**63, size=X.shape[1], dtype=np.uint64) | 1
    for column, factor in zip(X.T, factors, strict=True):
        bits = (column + 0.0).view(np.uint64)  # one zero, not two
        for shift in (52, 32, 20):  # round numbers have their digits at one end
            bits ^= bits >> np.uint64(shift)
        bits *= factor
        keys += bits ^ (bits >> np.uint64(32))
        keys *= np.uint64(0x9E3779B97F4A7C15)
    _, first, kinds = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) == len(X):
        return None
    parts = _parts(len(X), VALUES_AT_ONCE // max(1, X.shape[1]))
    if not all(np.array_equal(X[part], X[first[kinds[part]]]) for part in parts):
        # Two kinds with one key.
        _, first, kinds = np.unique(X, axis=0, return_index=True, return_inverse=True)
    return first, kinds.ravel()


def _parts(n: int, step: int) -> list[slice]:
    step = max(1, step)
    return [slice(start, min(start + step, n)) for start in range(0, n, step)]


class Clusters(NamedTuple):
    """The clusters of the rows."""

    #: The number of each row's cluster, from 0; -1 for the rows in none.
    labels: np.ndarray
    is_core: np.ndarray
    n_clusters: int


class FewRows:
    """Rows that scikit-learn compares and clusters, as in Orange's widget."""

    seconds, clusters_share = 0.0, 0.0

    def __init__(self, X: Any, metric: str, min_samples: int):
        self.X, self.n_rows, self.min_samples = X, X.shape[0], min_samples
        self.metric = "cityblock" if metric == "manhattan" else metric

    @property
    def clusters_bytes(self) -> int:
        """The memory for :meth:`clusters`: all distances, and each row's near ones."""
        return FEW_ROWS_BYTES * self.n_rows**2

    def find(self, report: Report) -> None:
        """There is nothing to find before the clusters."""

    def row_distances(self, k: int) -> np.ndarray:
        """How far the ``k``th nearest row is from each row; the row itself is number 0."""
        distances = pairwise_distances(self.X, metric=self.metric)
        return np.partition(distances, k, axis=1)[:, k]

    def clusters(self, eps: float, progress: Progress, threads: int) -> Clusters:
        """The clusters for the distance ``eps``."""
        found = DBSCAN(eps=eps, min_samples=self.min_samples, metric=self.metric).fit(self.X)
        is_core = np.zeros(self.n_rows, dtype=bool)
        is_core[found.core_sample_indices_] = True
        labels = found.labels_.astype(np.int32)
        return Clusters(labels, is_core, int(labels.max()) + 1)


class NearRows:
    """The nearest rows of each row, itself among them, as many as it takes to say which rows
    have at least ``min_samples`` within a distance, and to plot the distances of the one
    after the next. It learns from the values ``X`` how long :meth:`find` takes
    (:attr:`seconds`)."""

    def __init__(self, X: Any, metric: str, min_samples: int, threads: int):
        self.n_rows, self.metric, self.min_samples = X.shape[0], metric, min_samples
        self._threads = threads
        #: Which rows have only zeros, for Cosine; ``None`` if there are none.
        self.zeros: np.ndarray | None = None
        if metric == "cosine":
            X, zeros = directions(X)
            self.zeros = zeros if zeros.any() else None
        kinds = None if hasattr(X, "tocsr") else _different_rows(X)
        #: For each row that isn't in :attr:`zeros`, its point; ``None``: they are the points.
        self.kinds: np.ndarray | None = None
        if kinds is not None:
            X, self.kinds = X[kinds[0]], kinds[1]
        self.points = X
        #: The kth nearest points, and their distances: of the ``points``' metric.
        self.near: np.ndarray
        self.distances: np.ndarray
        #: Whether a tree is the faster way to find near points.
        self.tree = False
        n_near = min(min_samples + 2, X.shape[0])
        self.seconds, self._search = 0.0, None
        if X.shape[0]:
            self._search = NeighborSearch(X, n_near - 1, self.points_metric, threads)
            self.seconds = self._search.seconds

    @property
    def clusters_bytes(self) -> int:
        """The memory for :meth:`clusters`: copies of the halves of the points, and numbers
        for each row (measured)."""
        return 24 * self.points.shape[0] * self.width + 100 * self.n_rows

    @property
    def clusters_share(self) -> float:
        """The time that :meth:`clusters` takes, as a share of that of :meth:`find`."""
        return TREE_SHARE if self.tree else PAIRS_SHARE

    @property
    def points_metric(self) -> str:
        """How the points are compared."""
        return "euclidean" if self.metric == "cosine" else self.metric

    @property
    def weights(self) -> np.ndarray | None:
        """The number of rows of each point; ``None``: one."""
        return None if self.kinds is None else np.bincount(self.kinds)

    def find(self, report: Report) -> None:
        """Find the nearest points of each one."""
        search, self._search = self._search, None
        if search is None:  # only zeros
            self.near, self.distances = np.empty((0, 1), dtype=np.int32), np.empty((0, 1))
            return
        way = search.way
        self.distances, self.near = way.nearest(self.points, search.k + 1, report)
        self.tree = way.order is not None
        if self.tree:
            self._put_in_order(way.order)
        else:
            self._measure_again(self._threads)

    def _put_in_order(self, order: np.ndarray) -> None:
        """Have the points in the order of the tree, in which near ones are near in memory."""
        places = np.empty(len(order), dtype=np.int32)
        places[order] = np.arange(len(order))
        self.points, self.distances = self.points[order], self.distances[order]
        self.near = places[self.near[order]]
        self.kinds = places if self.kinds is None else places[self.kinds]

    def _measure_again(self, threads: int) -> None:
        """Compute the distances from the differences between the values. scikit-learn's
        come from the values' squares, which loses digits."""
        n_near = self.near.shape[1]

        def measure(part: slice) -> None:
            near = self.near[part]
            points = np.arange(part.start, part.start + len(near)).repeat(n_near)
            distances = self.measured(points, near.ravel()).reshape(near.shape)
            order = distances.argsort(axis=1, kind="stable")
            self.distances[part] = np.take_along_axis(distances, order, axis=1)
            self.near[part] = np.take_along_axis(near, order, axis=1)

        parts = _parts(len(self.near), VALUES_AT_ONCE // (n_near * self.width))
        in_threads(measure, parts, threads, lambda done, total: None)

    @property
    def width(self) -> int:
        """How many values a point has, about: of sparse ones, only those that are stored."""
        n_points, n_columns = self.points.shape
        if hasattr(self.points, "tocsr"):
            return 1 + self.points.nnz // max(1, n_points)
        return n_columns

    def measured(self, points: np.ndarray, others: np.ndarray) -> np.ndarray:
        """The distances between ``points`` and the ``others`` at the same places."""
        differences = self.points[points] - self.points[others]
        if hasattr(differences, "tocsr"):
            if POWERS[self.points_metric] == 1:
                return np.asarray(abs(differences).sum(axis=1)).ravel()
            return lengths(differences)
        if POWERS[self.points_metric] == 1:
            return np.abs(differences).sum(axis=1)
        return lengths(differences)

    # ------------------------------------------------------------------
    # Distances of rows

    def within(self, eps: float) -> float:
        """The largest distance between points that counts as the distance ``eps``."""
        eps = eps * (1 + TIES)
        return float(np.sqrt(2 * eps)) if self.metric == "cosine" else eps

    def kth_distances(self, k: int) -> np.ndarray:
        """How far the ``k``th nearest row is from each point; the row itself is number 0.
        ``k`` is at most ``min_samples`` + 1. Infinite if there are fewer rows."""
        found = self._kth_of_points(k)
        if self.n_zeros:  # they are all at the distance 1, between the others
            without = self._kth_of_points(k - self.n_zeros) if k >= self.n_zeros else 0.0
            found = np.where(found <= 1, found, np.maximum(1.0, without))
        return found

    def _kth_of_points(self, k: int) -> np.ndarray:
        """The same among the points, without the rows that have only zeros."""
        n_points, n_near = self.near.shape
        weights, found = self.weights, np.full(n_points, np.inf)
        if weights is None:
            if k < n_near:
                found[:] = self.distances[:, k]
        else:
            for part in _parts(n_points, VALUES_AT_ONCE // n_near):
                enough = np.cumsum(weights[self.near[part]], axis=1) > k
                places = enough.argmax(axis=1)[:, None]
                distances = np.take_along_axis(self.distances[part], places, axis=1)[:, 0]
                found[part] = np.where(enough.any(axis=1), distances, np.inf)
        return np.square(found) / 2 if self.metric == "cosine" else found

    def row_distances(self, k: int) -> np.ndarray:
        """The same for each row."""
        return self.of_rows(self.kth_distances(k), 1.0)

    def clusters(self, eps: float, progress: Progress, threads: int) -> Clusters:
        """The clusters for the distance ``eps``, with scikit-learn's numbers: those of their
        first core rows, in the table's order."""
        enough = eps * (1 + TIES)
        is_core = self.kth_distances(self.min_samples - 1) <= enough
        # A row with only zeros is at the distance 1 from all others.
        zeros_near_all = self.n_zeros > 0 and enough >= 1 and self.n_rows >= self.min_samples
        core_rows = self.of_rows(is_core, zeros_near_all or self.min_samples == 1)
        if zeros_near_all:
            return Clusters(np.zeros(self.n_rows, dtype=np.int32), core_rows, 1)
        limit = self.within(eps)
        groups = _core_groups(self, is_core, limit, progress, threads)
        n_groups = len(groups) + self.n_zeros
        of_rows = self.of_rows(groups, np.arange(len(groups), n_groups))
        found, first = np.unique(of_rows[core_rows], return_index=True)
        numbers = np.full(n_groups, -1, dtype=np.int32)
        numbers[found[np.argsort(first)]] = np.arange(len(found))
        labels = np.where(is_core, numbers[groups], -1)
        others = np.flatnonzero(~is_core)
        for part in _parts(len(others), VALUES_AT_ONCE // self.near.shape[1]):
            # All rows within the distance are among the nearest ones: there are too few.
            nearest = self.near[others[part]]
            counts = (self.distances[others[part]] <= limit) & is_core[nearest]
            of_first = np.where(counts, labels[nearest], len(groups)).min(axis=1)
            labels[others[part]] = np.where(of_first < len(groups), of_first, -1)
        return Clusters(self.of_rows(labels, numbers[len(groups) :]), core_rows, len(found))

    def of_rows(self, of_points: np.ndarray, of_zeros: Any) -> np.ndarray:
        """What is known of each point, and of the rows with only zeros, for each row."""
        values = of_points if self.kinds is None else of_points[self.kinds]
        if self.zeros is None:
            return values
        found = np.empty(self.n_rows, dtype=values.dtype)
        found[self.zeros], found[~self.zeros] = of_zeros, values
        return found

    @property
    def n_zeros(self) -> int:
        """How many rows have only zeros, for Cosine."""
        return 0 if self.zeros is None else int(np.count_nonzero(self.zeros))


def _joined(n: int, pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The number of each of ``n`` things' group, when those of each pair are in one."""
    groups = np.arange(n, dtype=np.int32)
    for one, other in pairs:
        one, other = groups[one], groups[other]
        differ = one != other
        if differ.any():
            places = one[differ], other[differ]
            links = coo_matrix((np.ones(len(places[0]), dtype=np.int8), places), shape=(n, n))
            groups = connected_components(links, directed=False)[1][groups]
    return groups


class _Joining:
    """Joins the ``groups`` (numbers from 0) of the ``points`` where a point of one is within
    the distance ``limit`` of a point of another."""

    def __init__(
        self, near: NearRows, points: np.ndarray, groups: np.ndarray, limit: float, threads: int
    ):
        self.near, self.limit, self.threads = near, limit, threads
        self.power = POWERS[near.points_metric]
        self.points, self.groups = points, groups
        #: The number that each group has now.
        self.numbers = np.arange(groups.max() + 1)
        #: Which points may have others near them that weren't seen yet.
        self.active = np.ones(len(points), dtype=bool)
        #: What a round finds: places of points that are near each other.
        self.pairs: list[tuple[np.ndarray, np.ndarray]] = []

    def join(self, progress: Progress) -> None:
        """Join the groups, until none is near another one."""
        done = 0.0
        while self.active.any() and self.numbers.max() > 0:
            still = done + (1 - done) / 2
            self._round(done == 0, progress(done, still))
            done = still

    def _round(self, first: bool, report: Report) -> None:
        """Have each active point find a near point in the other half, for all halves."""
        sizes = np.bincount(self.groups)
        ranks = np.empty(len(sizes), dtype=np.int64)
        ranks[np.argsort(-sizes, kind="stable")] = np.arange(len(sizes))
        self._number_again(ranks)
        order = np.argsort(self.groups, kind="stable")
        self.points, self.groups = self.points[order], self.groups[order]
        self.active, self.pairs = self.active[order], []
        few, halves = self._halves(np.append(0, np.cumsum(np.bincount(self.groups))))
        in_threads(self._compare_all, few, self.threads, lambda done, total: report(0, 1))
        found = np.zeros(len(self.points), dtype=bool)
        for i, (large, small) in enumerate(halves):
            # Each two points have to be compared only once, but then those that found one
            # point may have others near them.
            for ours, others in ((small, large),) if first else ((small, large), (large, small)):
                places = ours.start + np.flatnonzero(self.active[ours])
                if len(places):
                    found[places] |= self._find(places, others, lambda *_: report(i, len(halves)))  # noqa: B023 - called at once
        self.active = found
        pairs = ((self.groups[one], self.groups[other]) for one, other in self.pairs)
        self._number_again(_joined(len(sizes), pairs))

    def _number_again(self, new: np.ndarray) -> None:
        self.groups, self.numbers = new[self.groups], new[self.numbers]

    def _halves(self, starts: np.ndarray) -> tuple[list[slice], list[tuple[slice, slice]]]:
        """The groups, which begin at ``starts``, in two halves with about as many points, and
        these in halves again, down to parts with few points, which come first."""
        few, halves, todo = [], [], [(0, len(starts) - 1)]
        while todo:
            low, high = todo.pop()
            start, stop = int(starts[low]), int(starts[high])
            if high - low < 2 or not self.active[start:stop].any():
                continue
            if stop - start <= FEW_POINTS:
                few.append(slice(start, stop))
                continue
            middle = int(np.searchsorted(starts, (start + stop) / 2))
            middle = min(max(middle, low + 1), high - 1)
            halves.append((slice(start, int(starts[middle])), slice(int(starts[middle]), stop)))
            todo += [(low, middle), (middle, high)]
        return few, halves

    def _compare_all(self, part: slice) -> None:
        """Find all near points of different groups among a few points."""
        X = self.near.points[self.points[part]]
        X = X.toarray() if hasattr(X, "toarray") else X
        kind, limit = "cityblock", self.limit
        if self.power == 2:
            kind, limit = "sqeuclidean", limit**2
        groups = self.groups[part]
        one, other = np.nonzero((cdist(X, X, kind) <= limit) & (groups[:, None] < groups))
        self.pairs.append((part.start + one, part.start + other))

    def _find(self, places: np.ndarray, others: slice, report: Report) -> np.ndarray:
        """Which of the points at the ``places`` have a near point among the ``others``."""
        points, theirs = self.points[places], self.points[others]
        near = self._nearest_in_tree if self.near.tree else self._nearest_of_all
        nearest = near(points, theirs, report)
        is_near = nearest < len(theirs)
        self.pairs.append((places[is_near], others.start + nearest[is_near]))
        return is_near

    def _nearest_in_tree(
        self, points: np.ndarray, others: np.ndarray, report: Report
    ) -> np.ndarray:
        """The place of the nearest of the ``others``, or their number if none is near."""
        X, nearest = self.near.points, np.empty(len(points), dtype=np.int64)
        tree = cKDTree(X[others])

        def find(part: slice) -> None:
            nearest[part] = tree.query(
                X[points[part]], p=self.power, distance_upper_bound=self.limit
            )[1]

        in_threads(find, _parts(len(points), POINTS_AT_ONCE), self.threads, report)
        return nearest

    def _nearest_of_all(self, points: np.ndarray, others: np.ndarray, report: Report) -> np.ndarray:
        """The same without a tree."""
        X = self.near.points
        way = all_pairs(X[others], self.near.points_metric, self.threads)
        nearest = way.nearest(X[points], 1, report)[1][:, 0]
        for part in _parts(len(points), VALUES_AT_ONCE // self.near.width):
            distances = self.near.measured(points[part], others[nearest[part]])
            nearest[part][distances > self.limit] = len(others)
        return nearest


def _core_groups(
    near: NearRows, is_core: np.ndarray, limit: float, progress: Progress, threads: int
) -> np.ndarray:
    """The number of each core point's group: those that others connect, each within the
    distance ``limit`` of the next. Other points are groups of their own."""

    def pairs() -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for columns in _parts(near.near.shape[1], NEAREST_AT_ONCE):
            others = near.near[:, columns]
            joined = (near.distances[:, columns] <= limit) & is_core[:, None] & is_core[others]
            one, column = np.nonzero(joined)
            yield one, others[one, column]

    groups = _joined(len(is_core), pairs())
    # A point has others within the distance besides its nearest ones only if all these are.
    more = np.flatnonzero(is_core & (near.distances[:, -1] <= limit))
    if len(more) and near.near.shape[1] < len(is_core):
        theirs, places = np.unique(groups[more], return_inverse=True)
        joining = _Joining(near, more, places, limit, threads)
        joining.join(progress)
        _, first, same = np.unique(joining.numbers, return_index=True, return_inverse=True)
        new = np.arange(groups.max() + 1)
        new[theirs] = theirs[first[same]]
        groups = new[groups]
    return groups


def compare(X: Any, metric: str, min_samples: int, threads: int) -> FewRows | NearRows:
    """What finds the clusters of the rows ``X``."""
    if X.shape[0] <= FEW_ROWS:
        return FewRows(X, metric, min_samples)
    return NearRows(X, metric, min_samples, threads)
