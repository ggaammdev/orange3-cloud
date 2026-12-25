"""The sums of products of a table's columns, from which covariances, correlations and
principal components follow.

They are added up over all rows, some at a time, so they need little memory besides the
matrix itself, and can be cancelled. Everything is computed with the values' differences
from the column's mean, so that columns with large values that are close together, such as
times, lose no digits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["ColumnValues", "Moments", "moments", "nothing_reported"]

#: How many values are worked on at a time (8 MB), but at least this many rows or columns:
#: fewer make the products of matrices slow.
VALUES_AT_ONCE, LEAST_AT_ONCE = 2**20, 256


def nothing_reported(done: int, total: int) -> None:
    """For work whose progress nobody wants to know."""


class ColumnValues:
    """The values of some columns of a table, dense, read some rows or columns at a time.
    ``variables`` may also be formulas of the table's columns, such as those of
    :func:`~orangecontrib.cloud.protocol.principal_components.numeric_features`."""

    def __init__(self, table: Any, variables: Sequence[Any]):
        self.table = table
        self.variables = tuple(variables)
        self.shape = len(table), len(self.variables)
        own = self.variables == table.domain.attributes and not hasattr(table.X, "tocsr")
        #: The table's own array, if it has just these columns.
        self._X = table.X if own else None

    def part(self, rows: slice, columns: slice = slice(None)) -> np.ndarray:
        """The values of some rows and columns. Not to be written to: they may be the
        table's own."""
        from Orange.data import Domain

        if self._X is not None:
            return self._X[rows, columns]
        X = self.table[rows].transform(Domain(self.variables[columns])).X
        return X.toarray() if hasattr(X, "toarray") else X

    def slices(self, axis: int) -> list[slice]:
        """The rows (``axis`` 0) or the columns (1) in parts of about
        :data:`VALUES_AT_ONCE` values."""
        n, other = self.shape[axis], self.shape[1 - axis]
        step = max(LEAST_AT_ONCE, VALUES_AT_ONCE // max(1, other))
        return [slice(start, min(start + step, n)) for start in range(0, n, step)]


@dataclass
class Moments:
    """What the rows' values in some columns add up to."""

    n_rows: int
    counts: np.ndarray  #: how many values each column has that aren't missing
    means: np.ndarray  #: 0 for a column without any
    low: np.ndarray  #: the extremes; NaN for a column without values
    high: np.ndarray
    #: For each two columns, the sum over all rows of the products of the differences from
    #: the means. A missing value counts as the mean. Only its lower triangle is set.
    products: np.ndarray | None = None

    @property
    def constant(self) -> np.ndarray:
        """Which columns have one value at most: rounding may make their products differ
        from 0."""
        return ~(self.low < self.high)


def _summary(values: ColumnValues, report: Callable[[int, int], None]) -> Moments:
    n_rows, n_columns = values.shape
    counts, sums = np.zeros(n_columns, dtype=int), np.zeros(n_columns)
    low, high = np.full(n_columns, np.nan), np.full(n_columns, np.nan)
    for rows in values.slices(0):
        report(rows.start, n_rows)
        part = values.part(rows)
        missing = np.isnan(part)
        counts += len(part) - np.count_nonzero(missing, axis=0)
        np.fmin(low, np.fmin.reduce(part, axis=0), out=low)
        np.fmax(high, np.fmax.reduce(part, axis=0), out=high)
        with np.errstate(invalid="ignore", over="ignore"):
            sums += np.where(missing, 0.0, part).sum(axis=0)
    with np.errstate(invalid="ignore"):
        means = sums / np.maximum(counts, 1)
    return Moments(n_rows, counts, means, low, high)


def moments(
    values: ColumnValues,
    products: bool = True,
    check: Callable[[Moments], None] | None = None,
    report: Callable[[int, int], None] = nothing_reported,
) -> Moments:
    """The :class:`Moments` of all rows. ``check`` gets them before the ``products`` are
    computed, and may refuse the values by raising an error. ``report(done, total)`` is
    called with a number of rows before each part, and may raise an error to end the work."""
    from scipy.linalg.blas import dsyrk

    n_rows, n_columns = values.shape
    total = n_rows * (2 if products else 1)
    found = _summary(values, lambda done, _: report(done, total))
    if check is not None:
        check(found)
    if not products:
        return found
    sums = np.zeros((n_columns, n_columns), order="F")
    left = np.zeros(n_columns)
    buffer = None
    for rows in values.slices(0):
        report(n_rows + rows.start, total)
        part = values.part(rows)
        if buffer is None:  # new memory for each part would take longer than the numbers
            buffer = np.empty(part.shape)
        centered = np.subtract(part, found.means, out=buffer[: len(part)])
        np.copyto(centered, 0.0, where=np.isnan(centered))
        left += centered.sum(axis=0)
        sums = dsyrk(1.0, centered.T, beta=1.0, c=sums, lower=1, overwrite_c=1)
    # What rounding left of the means.
    if n_rows:
        sums = dsyrk(-1.0 / n_rows, left[:, None], beta=1.0, c=sums, lower=1, overwrite_c=1)
    found.products = sums
    return found
