"""``contingency`` statistics: how many rows have each combination of the values of
several columns, as Orange's Mosaic Display and Sieve Diagram count them.

Both widgets put numeric columns into at most four bins with about as many rows in each
(Orange's ``EqualFreq``), and so does this kind: with Orange's own function, on the
values of all rows. The answer has the bins' names and the points between them, so that
a filter for a cell of the plot (``low <= value < high``) finds the rows counted in it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import (
    CONTINGENCY_BINS,
    MAX_CONTINGENCY_CELLS,
    MAX_CONTINGENCY_COLUMNS,
    StatsKind,
    StatsRequest,
)
from orangecontrib.cloud.server.ops.stats.columns import StatsError, column_values, variable
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["Coded", "cell_counts", "coded", "contingency_stats"]


@dataclass(frozen=True, eq=False)
class Coded:
    """A column as the number of each row's value, or of its bin."""

    values: tuple[str, ...]  #: the values' or the bins' names
    #: Where one bin ends and the next one starts; ``None``: a categorical column.
    points: np.ndarray | None
    #: In the smallest type; ``len(values)`` for a missing value.
    codes: np.ndarray

    @property
    def size(self) -> int:
        """The number of different codes."""
        return len(self.values) + 1


def _bins(var: Any, values: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """The bins of Orange's ``EqualFreq`` for the values that aren't missing."""
    from Orange.data import Domain, Table
    from Orange.preprocess.discretize import EqualFreq

    # A table of its own: Orange's statistics of a sparse one leave out the zeros.
    column = Table.from_numpy(Domain([var]), values[np.isfinite(values)][:, None])
    binned = EqualFreq(n=CONTINGENCY_BINS)(column, var)
    return tuple(binned.values), np.asarray(binned.compute_value.points, dtype=float)


def coded(table: Any, var: Any) -> Coded:
    """The column ``var`` of all rows, a numeric one in Orange's bins."""
    if not var.is_primitive():
        raise StatsError(f"'{var.name}' is a text column.")
    values = column_values(table, var)
    if var.is_discrete:
        names, points, codes = tuple(var.values), None, values
    else:
        names, points = _bins(var, values)
        codes = np.digitize(values, points)
    missing = np.isnan(values)
    dtype = np.min_scalar_type(len(names))
    return Coded(names, points, np.where(missing, len(names), codes).astype(dtype))


def cell_counts(columns: Sequence[Coded]) -> np.ndarray:
    """The rows with each combination of codes: a dimension per column."""
    cells = columns[0].codes.astype(np.intp)
    for column in columns[1:]:
        cells *= column.size
        cells += column.codes
    shape = tuple(column.size for column in columns)
    return np.bincount(cells, minlength=math.prod(shape)).reshape(shape)


@statistics(StatsKind.CONTINGENCY)
def contingency_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """The names of the columns' values or bins, and the count of each combination."""
    indices = request.columns or []
    if not 1 <= len(indices) <= MAX_CONTINGENCY_COLUMNS:
        raise StatsError(f"'contingency' needs one to {MAX_CONTINGENCY_COLUMNS} columns.")
    columns = [coded(table, variable(table, index)) for index in indices]
    n_cells = math.prod(column.size for column in columns)
    if n_cells > MAX_CONTINGENCY_CELLS:
        raise StatsError(
            f"These columns have {n_cells:,} combinations of values, and at most "
            f"{MAX_CONTINGENCY_CELLS:,} can be counted."
        )
    return {
        "n_rows": len(table),
        "columns": [{"values": column.values, "points": column.points} for column in columns],
        "counts": cell_counts(columns),
    }
