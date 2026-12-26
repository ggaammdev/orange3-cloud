"""``pair_counts`` statistics: how many rows have each pair of values of two categorical
columns, for all pairs of several columns, as Orange's Correspondence Analysis counts them
(its ``burt_table``). A row without a value in one column still counts in the pairs of the
other columns.

To count each pair of columns alone, the machine would go through all rows once per pair.
So columns with few values are counted together: it goes through the rows once for each two
*groups* of columns, counts the combinations of their values, and adds these up for the
columns. Three columns with five values make a group, so ten such columns need 10 passes,
not 55. The rows are read some at a time, so the memory (some 200 MB at the most) doesn't grow
with the table.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import scipy.sparse as sp

from orangecontrib.cloud.protocol.tables import MAX_PAIR_VALUES, StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.cross_products import ColumnValues
from orangecontrib.cloud.server.ops.stats.columns import StatsError, variable
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["pair_counts", "pair_counts_stats"]

ROWS_AT_ONCE = 2**18
#: The most combinations of values in a group of more than one column.
MAX_COMBINATIONS = 256


@dataclass(frozen=True)
class _Group:
    """Columns next to each other that are counted together."""

    columns: slice
    #: How many values each column has, and one more for the rows without a value.
    sizes: tuple[int, ...]
    #: Where the columns' values are among those of all columns.
    values: slice

    @property
    def n_combinations(self) -> int:
        """The number of combinations of the values."""
        return math.prod(self.sizes)

    @cached_property
    def has_value(self) -> sp.csr_matrix:
        """1 where a combination (a column of the matrix) has a value (a row)."""
        n_values = np.array(self.sizes) - 1
        starts = np.cumsum(n_values) - n_values
        codes = np.indices(self.sizes).reshape(len(self.sizes), -1)
        column, combination = np.nonzero(codes < n_values[:, None])
        places = starts[column] + codes[column, combination], combination
        return sp.csr_matrix(
            (np.ones(len(column), dtype=np.int64), places), (n_values.sum(), self.n_combinations)
        )

    def combinations(self, table: ColumnValues, rows: slice) -> np.ndarray:
        """The combination that each of the ``rows`` has."""
        part = table.part(rows, self.columns)
        found = np.zeros(len(part), dtype=np.intp)
        for column, size in zip(part.T, self.sizes, strict=True):
            found *= size
            found += np.where(np.isnan(column), size - 1, column).astype(np.intp)
        return found.astype(np.min_scalar_type(self.n_combinations))

    def count(self, own: np.ndarray, other: _Group, others: np.ndarray) -> np.ndarray:
        """How many rows have each value of this group's columns and of the ``other``'s, from
        the rows' combinations in the two."""
        shape = self.n_combinations, other.n_combinations
        pairs = own.astype(np.intp)
        pairs *= shape[1]
        pairs += others
        both = np.bincount(pairs, minlength=math.prod(shape)).reshape(shape)
        return self.has_value @ both @ other.has_value.T


def _groups(variables: Sequence[Any]) -> list[_Group]:
    """The columns in groups with at most :data:`MAX_COMBINATIONS`."""
    groups: list[list[int]] = []
    for var in variables:
        size = len(var.values) + 1
        if not groups or math.prod(groups[-1]) * size > MAX_COMBINATIONS:
            groups.append([])
        groups[-1].append(size)
    found, column, value = [], 0, 0
    for sizes in groups:
        next_column, next_value = column + len(sizes), value + sum(sizes) - len(sizes)
        found.append(_Group(slice(column, next_column), tuple(sizes), slice(value, next_value)))
        column, value = next_column, next_value
    return found


def pair_counts(table: Any, columns: Sequence[Any], others: Sequence[Any]) -> np.ndarray:
    """How many rows have each value of the categorical ``columns`` (one after the other, a
    row of the result for each value) and each value of the ``others`` (a column for each)."""
    same = list(columns) == list(others)
    groups, values = _groups(columns), ColumnValues(table, columns)
    other_groups, other_values = _groups(others), ColumnValues(table, others)
    counts = np.zeros((groups[-1].values.stop, other_groups[-1].values.stop), dtype=np.int64)
    for start in range(0, len(table), ROWS_AT_ONCE):
        rows = slice(start, start + ROWS_AT_ONCE)
        own = [group.combinations(values, rows) for group in groups]
        theirs = own if same else [g.combinations(other_values, rows) for g in other_groups]
        for group, first in zip(groups, own, strict=True):
            for other, second in zip(other_groups, theirs, strict=True):
                if not same or group.values.start <= other.values.start:
                    counts[group.values, other.values] += group.count(first, other, second)
    return np.triu(counts) + np.triu(counts, 1).T if same else counts


def _categorical(table: Any, indices: list[int]) -> list[Any]:
    """The categorical columns with these indices, if they don't have too many values."""
    variables = [variable(table, index) for index in indices]
    if not variables:
        raise StatsError("'pair_counts' needs at least one column.")
    for var in variables:
        if not var.is_discrete:
            raise StatsError(f"'{var.name}' isn't categorical.")
    n_values = sum(len(var.values) for var in variables)
    if n_values > MAX_PAIR_VALUES:
        raise StatsError(
            f"These columns have {n_values:,} values, and at most {MAX_PAIR_VALUES:,} can be "
            "counted in pairs."
        )
    return variables


@statistics(StatsKind.PAIR_COUNTS)
def pair_counts_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """The counts of the pairs of ``columns`` and ``other_columns``, or of ``columns``."""
    columns = _categorical(table, request.columns or [])
    others = _categorical(table, request.other_columns) if request.other_columns else columns
    counts = pair_counts(table, columns, others)
    # In the smallest type: the answer goes over the network.
    return {"n_rows": len(table), "counts": counts.astype(np.min_scalar_type(len(table)))}
