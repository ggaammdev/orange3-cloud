"""The columns that a statistics request names, for every kind of statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.projections import Projection
from orangecontrib.cloud.protocol.recipes.groups import Groups

__all__ = [
    "MissingTableError",
    "StatsError",
    "column_indices",
    "column_values",
    "equal_bins",
    "group_column",
    "group_rows",
    "projected",
    "require_numeric",
    "values_by_group",
    "variable",
]


class StatsError(ValueError):
    """A request that doesn't fit the table; the message says why."""


class MissingTableError(Exception):
    """The machine doesn't have a table that the request names; its ID."""


def column_indices(table: Any, columns: list[int] | None) -> list[int]:
    """The indices of the request's ``columns``; of all columns for ``None``."""
    if columns is not None:
        return list(columns)
    domain = table.domain
    return list(range(len(domain.variables))) + [-1 - i for i in range(len(domain.metas))]


def variable(table: Any, index: int) -> Any:
    """The Orange variable of the column ``index``."""
    domain = table.domain
    if not -len(domain.metas) <= index < len(domain.variables):
        raise StatsError(f"The table has no column {index}.")
    return domain[index]


def require_numeric(var: Any) -> None:
    """Refuse a request for a column that isn't numeric."""
    if not var.is_continuous:
        raise StatsError(f"'{var.name}' isn't numeric.")


def column_values(table: Any, var: Any) -> np.ndarray:
    """The column's values: floats for numeric and categorical columns."""
    values = table.get_column(var)
    return values.astype(float) if var.is_primitive() else values


def projected(
    table: Any, columns: list[int], projection: Projection
) -> tuple[np.ndarray, np.ndarray]:
    """The coordinates (x, y) of all rows in the ``projection`` of ``columns``; not finite
    for a row that has no place in it."""
    variables = [variable(table, index) for index in columns]
    if not variables or len(variables) != len(projection.offsets):
        raise StatsError("The projection is of another number of columns.")
    for var in variables:
        if not var.is_primitive():
            raise StatsError(f"'{var.name}' is a text column.")
    return projection.plane((column_values(table, var) for var in variables), len(table))


def group_column(table: Any, index: int | None) -> tuple[Any, np.ndarray] | tuple[None, None]:
    """The ``group_by`` column and its codes (NaN where missing)."""
    if index is None:
        return None, None
    var = variable(table, index)
    if not var.is_discrete:
        raise StatsError(f"'{var.name}' isn't categorical, so it can't split the data.")
    return var, column_values(table, var)


def group_rows(codes: np.ndarray, n_groups: int) -> Groups:
    """The rows of each group of a :func:`group_column`, for :func:`values_by_group`:
    to split several columns by many groups, without looking for each group in all rows."""
    # NumPy sorts small integers in a tenth of the time.
    dtype = np.min_scalar_type(-max(1, n_groups))
    return Groups.of(np.where(np.isnan(codes), -1, codes).astype(dtype), n_groups)


def values_by_group(values: np.ndarray, groups: Groups) -> list[np.ndarray]:
    """The ``values`` (one per row of the table) of each group, in the rows' order."""
    return np.split(values[groups.rows], groups.starts[1:])


def equal_bins(values: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` + 1 edges of ``n`` bins of equal width over ``values`` (none missing)."""
    low, high = float(np.min(values)), float(np.max(values))
    if low == high:
        low, high = low - 0.5, high + 0.5
    return np.linspace(low, high, n + 1)
