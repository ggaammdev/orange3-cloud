"""The distances of all rows of a table to reference rows, for Cloud Neighbors.

The distances are those of ``Orange.distance`` with what it learns from the table (averages,
deviations, shares of the categories), and not from the reference rows. Orange computes a
matrix with a row for each row of the table and a column for each reference row. Here only the
distance to the nearest reference row is kept: some rows at a time are compared with some
reference rows at a time, on all cores.

A :class:`Measure` learns from the table's columns and turns rows into points
(:class:`Points`), whose differences SciPy adds up. That is where the numbers differ from
Orange's, which subtracts the squares of the values from each other instead, and so loses the
small distances that matter here:

* **Euclidean and Manhattan** (:class:`Differences`): the values' differences from the mean or
  the median. For a missing value Orange counts what is expected of a random one, which is the
  distance to the mean or the median, and the column's deviation.
* **Mahalanobis** (:class:`Mahalanobis`): Euclidean between points that are turned and scaled,
  so that their covariances are those of independent columns with a deviation of 1.
* **Cosine, Pearson and Spearman** (:class:`Directions`): half the squared Euclidean distance
  between rows that are scaled to length 1, for the correlations after their mean is
  subtracted, and for Spearman's from their ranks.
* **Hamming** (:class:`Hamming`): the share of the features with another value.
* **Jaccard** (:class:`Jaccard`): of the features that aren't 0 in one of two rows, the share
  that is 0 in the other. A missing value counts as the share of the rows without a 0.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.ops.parallel import Report, in_threads
from orangecontrib.cloud.server.worker import OperationError

__all__ = ["MEASURES", "Measure", "Nearest", "check_values", "dense", "learning_bytes"]

#: How many pairs of rows a core compares at a time, with at most so many reference rows (they
#: stay in the processor's cache), and at most how many values the other rows have.
PAIRS_AT_ONCE, REFERENCES_AT_ONCE, VALUES_AT_ONCE = 2**18, 1024, 2**20
#: How many columns are learned from at a time: each needs memory for a few copies.
COLUMNS_AT_ONCE = 4
#: Larger numbers have no usable squares.
LARGEST = 1e150
#: A feature's share of a combination that is the same in all rows, if it matters there.
INVOLVED = 1e-6

INFINITE = (
    "Distances can't be computed, because these features have infinite or very large values: "
    "{}. Leave out the features with Select Columns, or their rows with Select Rows."
)
NO_VALUES = "None of the features has values to compare."
NOT_NORMALIZED = (
    "None of the features can be normalized: more than half of the rows have the same value in "
    "each of them. Choose a distance that isn't normalized."
)
DEPENDENT = (
    "Mahalanobis distances aren't defined for these features, because each has the same value "
    "in all rows or follows from the others: {}. Leave out some of them with Select Columns, "
    "or choose another distance."
)


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.BAD_REQUEST, message)


def _listed(names: Sequence[str]) -> str:
    more = f" and {len(names) - 10} more" if len(names) > 10 else ""
    return ", ".join(names[:10]) + more


def dense(X: Any) -> np.ndarray:
    """Values that may be sparse, as an array."""
    return X.toarray() if hasattr(X, "toarray") else X


def check_values(X: Any, variables: Sequence[Any]) -> None:
    """Refuse infinite and very large values in ``X``, some rows of the table."""
    with np.errstate(invalid="ignore"):
        large = (np.abs(dense(X)) > LARGEST).any(axis=0)
    if large.any():
        names = [var.name for var, is_large in zip(variables, large, strict=True) if is_large]
        raise _refuse(INFINITE.format(_listed(names)))


def learning_bytes(n_rows: int, n_columns: int, metric: str) -> int:
    """The memory that learning from a table needs at most (measured)."""
    matrices = 6 * 8 * n_columns**2 if metric == "mahalanobis" else 0
    return 4 * 8 * n_rows * min(COLUMNS_AT_ONCE, n_columns) + matrices


class Points(NamedTuple):
    """Some rows, as a measure compares them."""

    numbers: np.ndarray
    #: Categories by their numbers; a missing one has the next number after them.
    codes: np.ndarray | None = None
    #: Another number of each row that its distances need.
    extra: np.ndarray | None = None

    def of_rows(self, rows: slice) -> Points:
        """Some of the rows."""
        return Points(*(None if part is None else part[rows] for part in self))


class Memory:
    """Two arrays that a thread uses for all blocks of the reference rows, because new ones
    take longer than their numbers."""

    def __init__(self, size: int):
        self.arrays = np.empty((2, size))

    def array(self, i: int, n_rows: int, n_references: int) -> np.ndarray:
        """One of them, with any numbers."""
        return self.arrays[i, : n_rows * n_references].reshape(n_rows, n_references)


class Measure:
    """A way to compare rows. It learns from a table first."""

    #: How SciPy adds up the differences between points.
    kind = "sqeuclidean"
    #: Missing values are replaced by the column's average or most frequent value.
    imputes = False
    #: Categories count as numbers, by their place in the column's list of values.
    as_numbers = False

    def __init__(self, normalize: bool = False):
        self.normalize = normalize
        #: The features that count, by their places in the table.
        self.columns = np.empty(0, dtype=int)
        #: The names of those that can't be normalized, though they have several values.
        self.left_out: list[str] = []
        self.missing = False  #: whether the table has missing values

    def learn(self, table: Any, threads: int, report: Report) -> None:
        """Learn from the columns of ``table``, and refuse a table without any that counts."""
        variables, sparse = table.domain.attributes, hasattr(table.X, "tocsc")
        X = table.X.tocsc() if sparse else table.X
        learned: list[Any] = [None] * len(variables)
        large, left_out = [False] * len(variables), [False] * len(variables)
        missing = [False] * len(variables)

        def learn(i: int) -> None:
            column = dense(X[:, [i]]).ravel() if sparse else X[:, i]
            known = column[~np.isnan(column)]
            missing[i] = len(known) < len(column)
            if not len(known):
                return
            low, high = float(known.min()), float(known.max())
            large[i] = max(-low, high) > LARGEST
            if not large[i]:
                var = variables[i]
                learned[i] = self.of_column(known, len(var.values) if var.is_discrete else 0)
                left_out[i] = learned[i] is None and low < high

        in_threads(learn, range(len(variables)), min(threads, COLUMNS_AT_ONCE), report)
        if any(large):
            names = [var.name for var, is_large in zip(variables, large, strict=True) if is_large]
            raise _refuse(INFINITE.format(_listed(names)))
        self.missing = any(missing)
        self.left_out = [v.name for v, is_out in zip(variables, left_out, strict=True) if is_out]
        self.columns = np.array([i for i, of in enumerate(learned) if of is not None], dtype=int)
        if not len(self.columns):
            raise _refuse(NOT_NORMALIZED if self.left_out else NO_VALUES)
        n_values = [len(v.values) if v.is_discrete else 0 for v in variables]
        self.keep([learned[i] for i in self.columns], np.array([n_values[i] for i in self.columns]))

    def of_column(self, known: np.ndarray, n_values: int) -> Any:
        """What to learn from the values of a column that aren't missing; ``None`` if the
        column doesn't count. ``n_values``: how many categories it has, 0 for a number."""
        raise NotImplementedError

    def keep(self, learned: list[Any], n_values: np.ndarray) -> None:
        """Keep what was learned from each of the :attr:`columns`."""
        raise NotImplementedError

    def points(self, X: Any) -> Points:
        """The rows ``X`` of the table, or reference rows with its columns, as points."""
        raise NotImplementedError

    def compare(self, rows: Points, references: Points, memory: Memory) -> np.ndarray:
        """The distances of ``rows`` to ``references``, but for :meth:`finish`."""
        out = memory.array(0, len(rows.numbers), len(references.numbers))
        return cdist(rows.numbers, references.numbers, self.kind, out=out)

    def finish(self, nearest: np.ndarray) -> np.ndarray:
        """The distances from the smallest numbers that :meth:`compare` gave."""
        return nearest


class Differences(Measure):
    """Euclidean and Manhattan distances."""

    def __init__(self, kind: str, normalize: bool):
        super().__init__(normalize)
        self.kind = kind

    def of_column(self, known: np.ndarray, n_values: int) -> Any:
        """The shares of the categories, or the middle of the numbers and their deviation."""
        if n_values:
            return np.bincount(known.astype(int), minlength=n_values) / len(known)
        if self.kind == "sqeuclidean":
            middle, deviation = known.mean(), known.var()
        else:
            middle = np.median(known)
            deviation = np.median(np.abs(known - middle))
        # Rounding may leave a deviation where there is none.
        constant = deviation == 0 or known.min() == known.max()
        return None if self.normalize and constant else (middle, deviation)

    def keep(self, learned: list[Any], n_values: np.ndarray) -> None:
        self.numeric = self.columns[n_values == 0]
        self.categorical = self.columns[n_values > 0]
        self.shares = [of for of in learned if isinstance(of, np.ndarray)]
        numbers = [of for of in learned if not isinstance(of, np.ndarray)]
        self.middles, deviations = np.array(numbers, dtype=float).reshape(-1, 2).T
        self.scales, self.expected = None, deviations
        if self.normalize:
            double = 2 * deviations
            self.scales = np.sqrt(double) if self.kind == "sqeuclidean" else double
            self.expected = np.full(len(numbers), 0.5)

    def points(self, X: Any) -> Points:
        X = dense(X)
        numbers = X[:, self.numeric] - self.middles
        if self.scales is not None:
            numbers /= self.scales
        missing, extra, codes = np.isnan(numbers), None, None
        if missing.any():
            numbers[missing] = 0
            extra = missing @ self.expected
        if len(self.categorical):
            codes = X[:, self.categorical]
            codes = np.where(np.isnan(codes), [len(shares) for shares in self.shares], codes)
        return Points(numbers, codes, extra)

    def compare(self, rows: Points, references: Points, memory: Memory) -> np.ndarray:
        if rows.codes is None:
            out = super().compare(rows, references, memory)
        else:
            out = self._categories(rows.codes, references.codes, memory)
            if len(self.numeric):
                out += super().compare(rows, references, memory)
        if rows.extra is not None:
            out += rows.extra[:, None]
        if references.extra is not None:
            out += references.extra
        return out

    def _categories(self, codes: np.ndarray, others: np.ndarray, memory: Memory) -> np.ndarray:
        """1 for each two different categories, and for a missing one the share of the table's
        rows with another category."""
        out = cdist(codes, others, "hamming", out=memory.array(1, len(codes), len(others)))
        if codes.shape[1] > 1:
            np.rint(np.multiply(out, codes.shape[1], out=out), out=out)
        for column, shares in enumerate(self.shares):
            code, other = (some[:, column].astype(int) for some in (codes, others))
            unknown, other_unknown = code == len(shares), other == len(shares)
            if unknown.any():
                out[unknown] += np.append(-shares, 1 - np.sum(shares**2))[other]
            if other_unknown.any():
                out[:, other_unknown] += np.append(-shares, 0)[code][:, None]
        return out

    def finish(self, nearest: np.ndarray) -> np.ndarray:
        return np.sqrt(nearest) if self.kind == "sqeuclidean" else nearest


class _Filled(Measure):
    """One that has a value for each missing one."""

    def of_column(self, known: np.ndarray, n_values: int) -> float:
        """The average, or the most frequent category."""
        if n_values:
            return float(np.bincount(known.astype(int), minlength=n_values).argmax())
        return float(known.mean())

    def keep(self, learned: list[Any], n_values: np.ndarray) -> None:
        self.fill = np.array(learned)
        self.categorical = n_values > 0

    def filled(self, X: Any) -> np.ndarray:
        """The values of the rows ``X``, none of them missing."""
        values = dense(X)[:, self.columns].astype(float)
        missing = np.isnan(values)
        if missing.any():
            values[missing] = np.broadcast_to(self.fill, values.shape)[missing]
        return values


class Hamming(_Filled):
    """The share of the features in which two rows differ."""

    kind = "hamming"
    imputes = True

    def points(self, X: Any) -> Points:
        return Points(self.filled(X))


class Directions(_Filled):
    """Distances from the angle between two rows: cosine, or the correlation of their values
    or ``ranks``; with ``absolute`` those of opposite directions are 0 too. Rows without a
    direction have none: those with only zeros, or for a correlation with only one value."""

    def __init__(self, correlation: bool = True, ranks: bool = False, absolute: bool = False):
        super().__init__()
        self.correlation = self.imputes = self.as_numbers = correlation
        self.ranks, self.absolute = ranks, absolute

    def of_column(self, known: np.ndarray, n_values: int) -> float:
        if self.correlation or not n_values:
            return super().of_column(known, n_values)
        return float(known.clip(0, 1).mean())  # as in Orange: whether it isn't the first one

    def points(self, X: Any) -> Points:
        values = self.filled(X)
        if self.correlation:
            undefined = values.min(axis=1) == values.max(axis=1)
            if self.ranks:
                from scipy.stats import rankdata

                values = rankdata(values, axis=1)
            values -= values.mean(axis=1, keepdims=True)
        else:
            if self.categorical.any():
                values[:, self.categorical] = values[:, self.categorical].clip(0, 1)
            undefined = ~values.any(axis=1)
        largest = np.abs(values).max(axis=1)
        largest[undefined] = np.nan
        values /= largest[:, None]  # so that no square is too large or too small
        values /= np.sqrt(np.einsum("ij,ij->i", values, values))[:, None]
        return Points(values)

    def compare(self, rows: Points, references: Points, memory: Memory) -> np.ndarray:
        out = super().compare(rows, references, memory)
        if self.absolute:
            opposite = np.subtract(4, out, out=memory.array(1, *out.shape))
            np.minimum(out, opposite, out=out)
        return out

    def finish(self, nearest: np.ndarray) -> np.ndarray:
        # Orange's distance of a correlation r is (1 - r) / 2, but 1 - |r| for an absolute one.
        return nearest / (4 if self.correlation and not self.absolute else 2)


class Mahalanobis(_Filled):
    """The Euclidean distance between rows whose features were made independent, with a
    deviation of 1 each."""

    imputes = as_numbers = True

    def learn(self, table: Any, threads: int, report: Report) -> None:
        super().learn(table, threads, lambda done, total: report(done, 2 * total))
        n_rows, n_columns = len(table), len(self.columns)
        sums, products = np.zeros(n_columns), np.zeros((n_columns, n_columns))
        step = max(256, VALUES_AT_ONCE // n_columns)
        for start in range(0, n_rows, step):
            report(n_rows + start, 2 * n_rows)
            differences = self.filled(table.X[start : start + step]) - self.fill
            sums += differences.sum(axis=0)
            products += differences.T @ differences
        covariance = (products - np.outer(sums, sums) / n_rows) / max(1, n_rows - 1)
        deviations = np.sqrt(covariance.diagonal())
        names = [table.domain.attributes[i].name for i in self.columns]
        if n_rows < 2 or not deviations.all():
            constant = [name for name, d in zip(names, deviations, strict=True) if not d > 0]
            raise _refuse(DEPENDENT.format(_listed(constant or names)))
        values, axes = np.linalg.eigh(covariance / np.outer(deviations, deviations))
        none = values <= values.max() * n_columns * np.finfo(float).eps
        if none.any():
            involved = (np.abs(axes[:, none]) > INVOLVED).any(axis=1)
            dependent = [name for name, i in zip(names, involved, strict=True) if i]
            raise _refuse(DEPENDENT.format(_listed(dependent)))
        self.turned = axes / np.sqrt(values) / deviations[:, None]

    def points(self, X: Any) -> Points:
        return Points((self.filled(X) - self.fill) @ self.turned)

    def finish(self, nearest: np.ndarray) -> np.ndarray:
        return np.sqrt(nearest)


class Jaccard(_Filled):
    """How different the sets of features are that aren't 0, or not the first category."""

    def of_column(self, known: np.ndarray, n_values: int) -> float:
        return np.count_nonzero(known) / len(known)

    def points(self, X: Any) -> Points:
        values = dense(X)[:, self.columns]
        inside = np.where(np.isnan(values), self.fill, values != 0)
        # How many features are inside, and the row's squared length.
        extra = np.column_stack([inside.sum(axis=1), np.square(inside).sum(axis=1)])
        return Points(inside, extra=extra)

    def compare(self, rows: Points, references: Points, memory: Memory) -> np.ndarray:
        # The products of the points, from their squared distance: a product of matrices would
        # use all cores in each of the threads.
        both = super().compare(rows, references, memory)
        either = memory.array(1, *both.shape)
        np.add.outer(rows.extra[:, 1], references.extra[:, 1], out=either)
        np.subtract(either, both, out=both)
        both /= 2
        np.add.outer(rows.extra[:, 0], references.extra[:, 0], out=either)
        either -= both
        np.subtract(either, both, out=both)
        # Two rows without any are the same.
        return np.divide(both, either, out=both, where=either > 0)


#: How the ``neighbors`` job compares rows, for each ``metric`` of its params.
MEASURES: dict[str, Callable[[bool], Measure]] = {
    "euclidean": lambda normalize: Differences("sqeuclidean", normalize),
    "manhattan": lambda normalize: Differences("cityblock", normalize),
    "mahalanobis": lambda _: Mahalanobis(),
    "hamming": lambda _: Hamming(),
    "cosine": lambda _: Directions(correlation=False),
    "pearson": lambda _: Directions(),
    "pearson_absolute": lambda _: Directions(absolute=True),
    "spearman": lambda _: Directions(ranks=True),
    "spearman_absolute": lambda _: Directions(ranks=True, absolute=True),
    "jaccard": lambda _: Jaccard(),
}


class Nearest:
    """The distance of each of the rows ``X`` to the nearest of the ``references``, found in
    :attr:`parts` that can be done side by side and in any order."""

    def __init__(self, measure: Measure, X: Any, references: Any):
        self.measure, self.X = measure, X
        n_references = references.shape[0]
        #: Whether values are missing in the rows or in the reference rows.
        self.missing = measure.missing or bool(np.isnan(dense(references)).any())
        references = measure.points(references)
        self.blocks = [
            references.of_rows(slice(start, start + REFERENCES_AT_ONCE))
            for start in range(0, n_references, REFERENCES_AT_ONCE)
        ]
        self.step = min(
            PAIRS_AT_ONCE // min(n_references, REFERENCES_AT_ONCE),
            max(1, VALUES_AT_ONCE // X.shape[1]),
        )
        self.parts = [slice(i, i + self.step) for i in range(0, X.shape[0], self.step)]
        #: NaN where no distance is defined.
        self.distances = np.full(X.shape[0], np.nan)

    def find(self, part: slice) -> None:
        """Find the distances of some rows."""
        rows = self.measure.points(self.X[part])
        n_rows = len(rows.numbers)
        nearest = np.full(n_rows, np.nan)
        memory = Memory(n_rows * len(self.blocks[0].numbers))
        for references in self.blocks:
            found = self.measure.compare(rows, references, memory)
            np.fmin(nearest, np.fmin.reduce(found, axis=1), out=nearest)
        self.distances[part] = self.measure.finish(nearest)
