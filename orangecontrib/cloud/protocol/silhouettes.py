"""Silhouettes of all rows of a table, for Cloud k-Means and Cloud Silhouette Plot.

The silhouette of a row is ``(b - a) / max(a, b)``, where ``a`` is its mean distance to
the other rows of its cluster, and ``b`` the least mean distance to the rows of another
cluster. The numbers here are those of scikit-learn's ``silhouette_samples``, which
Orange uses, with the distances of ``Orange.distance``, also between missing values.
How the distances of a row to a whole cluster are added up depends on the distance:

* **Manhattan** (:func:`manhattan_silhouettes`): column by column. In a column with
  sorted values, the distances from one of them to all others follow from how many are
  below it and what they add up to.
* **Cosine** (:func:`cosine_silhouettes`): it is half the squared distance between the
  rows scaled to length 1, and these add up from the distance to their mean.
* **Euclidean**, and distances from a matrix (:func:`exact_silhouettes`): from the
  distance between each two rows, so the time grows with the square of the rows.

For a table too large for the last way there is the **simplified silhouette**
(:func:`simplified_silhouette`), which has another name because it is another number:
``a`` is the distance to the centre of the row's own cluster, and ``b`` that to the
nearest other centre. The centre is the mean of the cluster's rows, the point with the
least sum of squared Euclidean distances to them. The others need no such stand-in: their
silhouettes are exact for any number of rows.

**Euclidean distances with categories and missing values.** Orange's squared distance
adds up, over the columns, the squared difference of numbers and 1 for different
categories, and for a missing value what is expected of a random one of the column's
values. These are the squared distances between points, too: a category is a corner of a
simplex, and a missing value the column's mean, off in a direction of its own by the
column's deviation. So the mean of a cluster is well defined: the mean of its numbers and
the share of each category (:class:`EuclideanDistances`).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "EXACT",
    "EXACT_ROWS",
    "SILHOUETTE_NAMES",
    "SIMPLIFIED",
    "EuclideanDistances",
    "MatrixDistances",
    "bytes_at_once",
    "cosine_silhouettes",
    "directions",
    "exact_silhouettes",
    "manhattan_silhouettes",
    "simplified_silhouette",
]

#: The silhouette's kinds.
EXACT, SIMPLIFIED = "exact", "simplified"
#: What each kind is called, in columns and in plots.
SILHOUETTE_NAMES = {EXACT: "Silhouette", SIMPLIFIED: "Simplified silhouette"}
#: Up to how many rows the widgets compute the distance between each two, by default.
EXACT_ROWS = 100_000

#: A part of the distances that a thread computes at once, between so many rows and so
#: many others: it stays in the processor's cache.
PART = (256, 1024)
#: With more columns than this, a product of matrices is faster than the difference of
#: each two values, in larger parts. It uses all processors by itself, so more threads
#: only help with the rest.
MOST_DIFFERENCES = 100
PRODUCT_PART, PRODUCT_THREADS = (1024, 8192), 4
#: Numbers in memory at once where the time doesn't grow with the square of the rows.
NUMBERS_AT_ONCE = 16_000_000
#: A smaller mean cosine distance than this is 0.
SAME_DIRECTION = 1e-28

#: Called with the rows that are done, for progress and to stop.
OnRows = Callable[[int], None] | None


# --------------------------------------------------------------------------
# Columns, with Orange's distances


@dataclass(frozen=True, eq=False)
class Categories:
    """A categorical column. Orange's distance between two values is 1 if they differ,
    that to a missing value the share of the rows with another value, and between two
    missing ones the chance that two rows differ."""

    codes: np.ndarray  #: the value of each row, or the number of values if it has none
    shares: np.ndarray  #: of the rows with each value, among those with any

    @classmethod
    def of(cls, column: np.ndarray, n_values: int) -> Categories:
        """The column with the codes ``column``, missing where NaN."""
        codes = np.where(np.isnan(column), n_values, column).astype(np.int32)
        counts = np.bincount(codes, minlength=n_values + 1)[:n_values]
        return cls(codes, counts / max(1, counts.sum()))

    @property
    def missing_code(self) -> int:
        """The code of a missing value."""
        return len(self.shares)

    @property
    def both_missing(self) -> float:
        """The distance between two missing values."""
        return float(1 - np.sum(self.shares**2))

    def distances(self) -> np.ndarray:
        """The distance of each value, and last of a missing one, to each of these."""
        found = 1 - np.eye(len(self.shares) + 1)
        found[-1, :-1] = found[:-1, -1] = 1 - self.shares
        found[-1, -1] = self.both_missing
        return found

    def sums(self, counts: np.ndarray) -> np.ndarray:
        """For each value, and last for a missing one, the sum of its distances to rows
        of which ``counts`` have each value."""
        known, missing = counts[:-1], counts[-1]
        others = known.sum() - known + missing * (1 - self.shares)
        return np.append(others, known @ (1 - self.shares) + missing * self.both_missing)

    def to_means(self, counts: np.ndarray) -> np.ndarray:
        """The squared distance of each value, and last of a missing one, to the mean of
        each cluster, in the space where the values are the corners of a simplex.
        ``counts`` has a column for each cluster."""
        means = counts[:-1] + np.outer(self.shares, counts[-1])
        means /= np.maximum(counts.sum(axis=0), 1)
        missing = ((self.shares[:, None] - means) ** 2).sum(axis=0) / 2
        return np.vstack([0.5 - means + (means**2).sum(axis=0) / 2, missing])


@dataclass(frozen=True, eq=False)
class Numbers:
    """A numeric column. Orange's Manhattan distance to a missing value is that to the
    median plus the median deviation from it, and between two missing ones twice that."""

    codes: np.ndarray  #: the place of each row's value, or the number of values
    values: np.ndarray  #: the different values, sorted, as differences from the median
    deviation: float

    @classmethod
    def of(cls, column: np.ndarray) -> Numbers:
        """The column with the values ``column``, some of them missing."""
        missing = np.isnan(column)
        column = column - np.median(column[~missing])
        values, codes = np.unique(column, return_inverse=True)
        n_values = len(values) - bool(missing.any())  # NaN comes last, once
        deviation = float(np.median(np.abs(column[~missing])))
        return cls(codes.astype(np.int32), values[:n_values], deviation)

    @property
    def missing_code(self) -> int:
        """The code of a missing value."""
        return len(self.values)

    @property
    def both_missing(self) -> float:
        """The distance between two missing values."""
        return 2 * self.deviation

    def sums(self, counts: np.ndarray) -> np.ndarray:
        """As :meth:`Categories.sums`."""
        known, missing = counts[:-1], counts[-1]
        # How many of the rows have at most each value, and what these add up to.
        below, sum_below = np.cumsum(known), np.cumsum(known * self.values)
        to_missing = np.abs(self.values) + self.deviation
        sums = self.values * (2 * below - below[-1]) - 2 * sum_below + sum_below[-1]
        sums += missing * to_missing
        return np.append(sums, known @ to_missing + missing * self.both_missing)


def _columns(data: Any) -> Iterator[tuple[Any, np.ndarray]]:
    """The features of ``data`` that have any value, and their values. Orange reads the
    values of a sparse table as numbers, whatever they stand for."""
    X = data.X
    sparse = hasattr(X, "tocsc")
    X = X.tocsc() if sparse else X
    for i, var in enumerate(data.domain.attributes):
        column = X[:, [i]].toarray().ravel() if sparse else X[:, i]
        if not np.isnan(column).all():
            yield (None if sparse or not var.is_discrete else len(var.values)), column


# --------------------------------------------------------------------------
# Distances between each two rows


class _Buffers(threading.local):
    """Memory that a thread uses for one part of the distances after the other. New memory
    for each takes longer than its numbers."""

    def __init__(self):
        self.arrays: dict[str, np.ndarray] = {}

    def array(self, name: str, shape: tuple[int, int]) -> np.ndarray:
        """An array with any numbers, in the memory of the last one of this name."""
        size = shape[0] * shape[1]
        if name not in self.arrays or len(self.arrays[name]) < size:
            self.arrays[name] = np.empty(size)
        return self.arrays[name][:size].reshape(shape)


class EuclideanDistances:
    """Orange's Euclidean distances between rows with the values ``numbers`` (none is
    missing) and ``categories``. ``spread``: how much each row's missing numbers add to
    its squared distances to all others."""

    def __init__(
        self,
        numbers: Any,
        categories: tuple[Categories, ...] = (),
        spread: np.ndarray | None = None,
    ):
        self.numbers = numbers
        self.categories = categories
        self.spread = spread
        self._buffers = _Buffers()
        self._products = hasattr(numbers, "tocsr") or numbers.shape[1] > MOST_DIFFERENCES
        #: How :func:`exact_silhouettes` computes them: so many at once, in these threads.
        self.part = PRODUCT_PART if self._products else PART
        self.threads = PRODUCT_THREADS if self._products else os.cpu_count() or 1

    @classmethod
    def of(cls, data: Any) -> EuclideanDistances:
        """The distances between the rows of an Orange table."""
        if hasattr(data.X, "tocsr"):
            return cls(data.X.tocsr())
        n_numbers = sum(var.is_continuous for var in data.domain.attributes)
        numbers = np.zeros((len(data), n_numbers))
        spread, categories, used = np.zeros(len(data)), [], 0
        for n_values, column in _columns(data):
            if n_values is not None:
                categories.append(Categories.of(column, n_values))
                continue
            missing = np.isnan(column)
            # Differences from the mean: no digits are lost where values are far from 0.
            numbers[:, used] = np.where(missing, 0, column - np.nanmean(column))
            spread += missing * np.nanvar(column)
            used += 1
        return cls(numbers[:, :used], tuple(categories), spread if spread.any() else None)

    def __len__(self) -> int:
        return self.numbers.shape[0]

    def of_rows(self, rows: np.ndarray) -> EuclideanDistances:
        """The distances between some of the rows; what counts for a missing value still
        comes from all of them, as in Orange."""
        return EuclideanDistances(
            self.numbers[rows],
            tuple(Categories(column.codes[rows], column.shares) for column in self.categories),
            None if self.spread is None else self.spread[rows],
        )

    def between(self, rows: slice, others: slice) -> np.ndarray:
        """The distance of each of ``rows`` to each of ``others``, until the thread asks for
        the next ones."""
        shape = (rows.stop - rows.start, others.stop - others.start)
        buffer = None if self._products else self._buffers.array("squared", shape)
        squared = self._squared(self.numbers[rows], self.numbers[others], buffer)
        for column in self.categories:
            to_others = column.distances().take(column.codes[others], axis=1)
            differ = self._buffers.array("differ", shape)
            squared += to_others.take(column.codes[rows], axis=0, out=differ, mode="clip")
        if self.spread is not None:
            squared += self.spread[rows, None]
            squared += self.spread[others]
        both = np.arange(max(rows.start, others.start), min(rows.stop, others.stop))
        squared[both - rows.start, both - others.start] = 0
        return np.sqrt(squared, out=squared)

    def _squared(self, numbers: Any, others: Any, out: np.ndarray | None = None) -> np.ndarray:
        if self._products:
            from sklearn.metrics.pairwise import euclidean_distances

            return euclidean_distances(numbers, others, squared=True)
        from scipy.spatial.distance import cdist

        return cdist(numbers, others, "sqeuclidean", out=out)

    def means(self, labels: np.ndarray, n_clusters: int) -> Any:
        """The mean of the numbers of each cluster's rows."""
        sizes = np.maximum(np.bincount(labels, minlength=n_clusters), 1)
        return _sums(self.numbers, labels, n_clusters) / sizes[:, None]

    def to_means(self, labels: np.ndarray, means: np.ndarray) -> Callable[[slice], np.ndarray]:
        """A function that gives the squared distance of each of some rows to the mean of
        each cluster. ``means`` are those of the numbers."""
        n_clusters = len(means)
        sizes = np.maximum(np.bincount(labels, minlength=n_clusters), 1)
        tables = []
        for column in self.categories:
            n = column.missing_code + 1
            pairs = np.bincount(column.codes * n_clusters + labels, minlength=n * n_clusters)
            tables.append(column.to_means(pairs.reshape(n, n_clusters)))
        spread = self._spread_of_missing()
        of_means = np.bincount(labels, spread, minlength=n_clusters) / sizes**2

        def squared_distances(rows: slice) -> np.ndarray:
            squared = self._squared(self.numbers[rows], means)
            for column, table in zip(self.categories, tables, strict=True):
                squared += table[column.codes[rows]]
            if spread.any():
                # A row's own missing values are a part of its cluster's mean.
                own = labels[rows]
                squared += spread[rows, None] + of_means
                squared[np.arange(len(own)), own] -= 2 * spread[rows] / sizes[own]
                np.maximum(squared, 0, out=squared)
            return squared

        return squared_distances

    def _spread_of_missing(self) -> np.ndarray:
        """:attr:`spread`, with that of missing categories."""
        spread = np.zeros(len(self)) if self.spread is None else self.spread.copy()
        for column in self.categories:
            spread += (column.codes == column.missing_code) * column.both_missing / 2
        return spread


def bytes_at_once(n_rows: int, n_columns: int, sparse: bool) -> int:
    """The memory for the parts of the Euclidean distances that all threads of
    :func:`exact_silhouettes` compute at the same time."""
    products = sparse or n_columns > MOST_DIFFERENCES
    part, threads = (PRODUCT_PART, PRODUCT_THREADS) if products else (PART, os.cpu_count() or 1)
    return 3 * 8 * threads * min(part[0], n_rows) * min(part[1], n_rows)


class MatrixDistances:
    """The distances in a symmetric matrix, or those between some ``rows`` of it."""

    part, threads = PART, os.cpu_count() or 1

    def __init__(self, matrix: np.ndarray, rows: np.ndarray):
        self.matrix = np.asarray(matrix)
        self.rows = rows if len(rows) < len(self.matrix) else None

    def __len__(self) -> int:
        return len(self.matrix if self.rows is None else self.rows)

    def between(self, rows: slice, others: slice) -> np.ndarray:
        """The distance of each of ``rows`` to each of ``others``."""
        if self.rows is None:
            return self.matrix[rows, others]
        return self.matrix[np.ix_(self.rows[rows], self.rows[others])]


# --------------------------------------------------------------------------
# Silhouettes


def _encoded(labels: np.ndarray, n_rows: int) -> tuple[np.ndarray, int]:
    """Labels as 0..m-1 (as scikit-learn encodes them) and m; fails, as
    ``silhouette_samples`` does, unless 2 <= m <= n_rows - 1."""
    _, codes = np.unique(labels, return_inverse=True)
    m = int(codes.max()) + 1 if len(codes) else 0
    if not 2 <= m <= n_rows - 1:
        raise ValueError(
            f"Number of labels is {m}. Valid values are 2 to n_samples - 1 (inclusive)"
        )
    return codes.reshape(-1), m


def _members(codes: np.ndarray, m: int) -> Any:
    """A sparse matrix with a 1 for each row in the column of its cluster."""
    from scipy.sparse import csr_matrix

    n = len(codes)
    return csr_matrix((np.ones(n), codes, np.arange(n + 1)), shape=(n, m))


def _sums(values: Any, codes: np.ndarray, m: int) -> np.ndarray:
    """The sum of the rows of ``values`` (dense or sparse) in each cluster."""
    sums = _members(codes, m).T @ values
    return sums.toarray() if hasattr(sums, "toarray") else sums


def _ratio(own: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The silhouettes of rows with these mean distances to their own cluster and to the
    nearest other one, as scikit-learn computes them."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num((other - own) / np.maximum(own, other))


def _from_cluster_sums(sums: np.ndarray, codes: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Silhouettes from each row's summed distances to each cluster. Changes ``sums``."""
    rows = np.arange(len(codes))
    own = sums[rows, codes].copy()
    sums[rows, codes] = np.inf
    sums /= sizes
    with np.errstate(divide="ignore", invalid="ignore"):
        own /= sizes[codes] - 1
    return _ratio(own, sums.min(axis=1))


def _parts(n: int, size: int) -> list[slice]:
    return [slice(start, min(start + size, n)) for start in range(0, n, size)]


def exact_silhouettes(
    distances: Any, labelings: list[np.ndarray], on_rows: OnRows = None
) -> list[np.ndarray | str]:
    """The silhouettes for each labeling of the rows, from one pass over the distances
    between each two of them; an error text for a labeling that has none. Raises a
    ``ValueError`` if one of the distances is missing."""
    from scipy.sparse import hstack

    n = len(distances)
    results: list[np.ndarray | str] = []
    encoded = []  # (index in results, codes, sizes, their columns in the sums)
    columns = 0
    for labels in labelings:
        try:
            codes, m = _encoded(np.asarray(labels), n)
        except ValueError as exc:
            results.append(str(exc))
            continue
        encoded.append((len(results), codes, np.bincount(codes), slice(columns, columns + m)))
        results.append(np.empty(n))
        columns += m
    if not encoded:
        return results
    n_rows, n_others = distances.part
    members = hstack([_members(codes, len(sizes)) for _, codes, sizes, _ in encoded], "csr")
    others = [(part, members[part].T.tocsr()) for part in _parts(n, n_others)]

    def fill(rows: slice) -> int:
        # The distances are symmetric: this way round, SciPy needs no copy of them.
        sums = sum(clusters @ distances.between(part, rows) for part, clusters in others).T
        if np.isnan(sums).any():
            raise ValueError("Some of the distances are not defined.")
        for i, codes, sizes, columns in encoded:
            results[i][rows] = _from_cluster_sums(sums[:, columns].copy(), codes[rows], sizes)
        return rows.stop

    pool = ThreadPoolExecutor(distances.threads)
    try:
        for done in pool.map(fill, _parts(n, n_rows)):
            if on_rows is not None:
                on_rows(done)
    finally:
        pool.shutdown(cancel_futures=True)
    return results


def simplified_silhouette(
    distances: EuclideanDistances,
    labels: np.ndarray,
    means: np.ndarray | None = None,
    on_rows: OnRows = None,
) -> np.ndarray:
    """The simplified silhouette of each row; 0 in clusters of one row, as the exact one.
    ``means`` are the clusters' centres, if they are known (the numbers of k-means)."""
    labels = np.asarray(labels).reshape(-1)
    n = len(distances)
    if means is None:
        means = distances.means(labels, int(labels.max()) + 1)
    to_means = distances.to_means(labels, means)
    silhouettes = np.empty(n)
    for rows in _parts(n, max(1, NUMBERS_AT_ONCE // sum(means.shape))):
        found, own = np.sqrt(to_means(rows)), labels[rows]
        places = np.arange(len(own))
        a = found[places, own].copy()
        found[places, own] = np.inf
        silhouettes[rows] = _ratio(a, found.min(axis=1))
        if on_rows is not None:
            on_rows(rows.stop)
    silhouettes[np.bincount(labels, minlength=len(means))[labels] <= 1] = 0
    return silhouettes


def manhattan_silhouettes(
    data: Any, rows: np.ndarray, labels: np.ndarray, on_rows: OnRows = None
) -> np.ndarray:
    """The silhouettes of some ``rows`` of an Orange table, which are in the clusters
    ``labels``, with Orange's Manhattan distances. As in Orange, what counts for a missing
    value comes from all rows of the table."""
    codes, m = _encoded(labels, len(rows))
    n, sizes = len(rows), np.bincount(codes)
    members = np.split(np.argsort(codes, kind="stable"), np.cumsum(sizes)[:-1])
    own, other = np.empty(n), np.full(n, np.inf)
    parts = _parts(m, max(1, NUMBERS_AT_ONCE // n))
    done, steps = 0, len(parts) * data.X.shape[1]
    for clusters in parts:
        sums = np.zeros((clusters.stop - clusters.start, n))
        for n_values, values in _columns(data):
            done += 1
            if on_rows is not None:
                on_rows(max(1, n * done // steps))  # as if it went row by row
            column = Numbers.of(values) if n_values is None else Categories.of(values, n_values)
            places = column.codes[rows]
            for i, inside in enumerate(members[clusters]):
                counts = np.bincount(places[inside], minlength=column.missing_code + 1)
                sums[i] += column.sums(counts)[places]
                # A row is at 0 from itself, also where its value is missing.
                missing = inside[places[inside] == column.missing_code]
                sums[i, missing] -= column.both_missing
        for i, inside in enumerate(members[clusters], start=clusters.start):
            to_cluster = sums[i - clusters.start]
            with np.errstate(divide="ignore", invalid="ignore"):
                own[inside] = to_cluster[inside] / (sizes[i] - 1)
            to_cluster[inside] = np.inf
            np.minimum(other, to_cluster / sizes[i], out=other)
    if on_rows is not None:
        on_rows(n)
    return _ratio(own, other)


def directions(data: Any) -> tuple[EuclideanDistances, np.ndarray]:
    """The rows of an Orange table with numeric features as points at distance 1 from 0,
    and whether each has a direction. Half the squared distance between two of them is
    Orange's cosine distance. The means stand for missing values. In a sparse table, as in
    Orange, a row with only zeros is at 1 from all others."""
    if hasattr(data.X, "tocsr"):
        from sklearn.preprocessing import normalize

        units = normalize(data.X.tocsr())
        zeros = np.diff(units.indptr) == 0
        return EuclideanDistances(units, spread=zeros.astype(float)), np.ones(len(data), bool)
    units = np.zeros(data.X.shape)
    for i, (_, column) in enumerate(_columns(data)):
        units[:, i] = np.where(np.isnan(column), np.nanmean(column), column)
    lengths = np.sqrt(np.einsum("ij,ij->i", units, units))
    defined = lengths > 0
    units /= np.where(defined, lengths, 1)[:, None]
    return EuclideanDistances(units), defined


def cosine_silhouettes(
    points: EuclideanDistances, labels: np.ndarray, on_rows: OnRows = None
) -> np.ndarray:
    """The silhouettes of the rows with these :func:`directions`, with Orange's cosine
    distances. The squared distances from a point to those of a cluster add up to their
    number times that to their mean, and the squared distances of all of them to it."""
    codes, m = _encoded(labels, len(points))
    sizes = np.bincount(codes)
    to_means = points.to_means(codes, points.means(codes, m))
    parts = _parts(len(codes), max(1, NUMBERS_AT_ONCE // (m + points.numbers.shape[1])))
    around = np.zeros(m)
    for rows in parts:
        own = codes[rows]
        around += np.bincount(own, to_means(rows)[np.arange(len(own)), own], minlength=m)
    silhouettes = np.empty(len(codes))
    for rows in parts:
        sums = (sizes * to_means(rows) + around) / 2
        # Rows with the same direction: 0, and not what rounding leaves.
        sums[sums < SAME_DIRECTION * sizes] = 0
        silhouettes[rows] = _from_cluster_sums(sums, codes[rows], sizes)
        if on_rows is not None:
            on_rows(rows.stop)
    return silhouettes
