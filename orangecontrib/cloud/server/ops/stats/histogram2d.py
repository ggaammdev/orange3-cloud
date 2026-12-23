"""``histogram2d`` statistics: a scatter plot's density."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    StatsError,
    column_values,
    equal_bins,
    group_column,
    require_numeric,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["histogram2d_stats"]


@statistics(StatsKind.HISTOGRAM2D)
def histogram2d_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Counts of the rows on a grid of two numeric columns, and per group."""
    if request.columns is None or len(request.columns) != 2:
        raise StatsError("'histogram2d' needs exactly two columns.")
    variables = [variable(table, index) for index in request.columns]
    for var in variables:
        require_numeric(var)
    x, y = (column_values(table, var) for var in variables)
    valid = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[valid], y[valid]
    result: dict[str, Any] = {"n_rows": len(table), "n_valid": int(valid.sum())}
    if not x.size:
        return {**result, "counts": None}
    x_edges, y_edges = equal_bins(x, request.grid), equal_bins(y, request.grid)
    result.update(x_edges=x_edges, y_edges=y_edges)
    result["counts"] = np.histogram2d(x, y, [x_edges, y_edges])[0]
    group_var, groups = group_column(table, request.group_by)
    if group_var is not None:
        codes = groups[valid]
        result["group_counts"] = np.stack(
            [
                np.histogram2d(x[codes == i], y[codes == i], [x_edges, y_edges])[0]
                for i in range(len(group_var.values))
            ]
        )
    return result
