"""``histogram2d`` statistics: a scatter plot's density."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.projections import extent
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    StatsError,
    column_values,
    equal_bins,
    group_column,
    projected,
    require_numeric,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["histogram2d_stats"]


def _places(table: Any, request: StatsRequest) -> tuple[np.ndarray, np.ndarray]:
    """Each row's place on the plot, x and y."""
    if request.projection is not None:
        return projected(table, request.columns or [], request.projection)
    if request.columns is None or len(request.columns) != 2:
        raise StatsError("'histogram2d' needs exactly two columns.")
    variables = [variable(table, index) for index in request.columns]
    for var in variables:
        require_numeric(var)
    return tuple(column_values(table, var) for var in variables)


@statistics(StatsKind.HISTOGRAM2D)
def histogram2d_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Counts of the rows on a grid of two numeric columns, or of a projection's
    coordinates, also per group, and the means of a numeric column. Rows with a missing or
    an infinite value have no place on it."""
    x, y = _places(table, request)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    result: dict[str, Any] = {"n_rows": len(table), "n_valid": int(valid.sum())}
    if not x.size:
        return {**result, "counts": None}
    x_edges, y_edges = equal_bins(x, request.grid), equal_bins(y, request.grid)
    result.update(x_edges=x_edges, y_edges=y_edges)
    result["counts"] = np.histogram2d(x, y, [x_edges, y_edges])[0]
    if request.projection is not None:
        result["extent"] = extent(x, y)
    if request.mean_of is not None:
        var = variable(table, request.mean_of)
        require_numeric(var)
        values = column_values(table, var)[valid]
        known = np.isfinite(values)
        counts, sums = (
            np.histogram2d(x[known], y[known], [x_edges, y_edges], weights=weights)[0]
            for weights in (None, values[known])
        )
        with np.errstate(invalid="ignore"):  # NaN: a cell without values
            result["means"] = sums / counts
    group_var, groups = group_column(table, request.group_by)
    if group_var is not None:
        codes = groups[valid]
        shape = len(group_var.values), *result["counts"].shape  # there may be no values
        result["group_counts"] = np.zeros(shape)
        for i, counts in enumerate(result["group_counts"]):
            rows = codes == i
            counts[:] = np.histogram2d(x[rows], y[rows], [x_edges, y_edges])[0]
    return result
