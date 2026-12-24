"""``quantiles`` statistics: Orange's Box Plot, and the means and ranges of its Line
Plot."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    column_indices,
    column_values,
    group_column,
    group_rows,
    require_numeric,
    values_by_group,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["quantile_stats"]


def _box(values: np.ndarray) -> dict[str, float | int]:
    """Count, min, max, mean, variance and quartiles (midpoint) of the
    values that aren't missing, as Box Plot's ``BoxData``."""
    values = values[~np.isnan(values)]
    if not values.size:
        return {"n": 0}
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], method="midpoint")
    return {
        "n": int(values.size),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "var": float(np.var(values)),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
    }


@statistics(StatsKind.QUANTILES)
def quantile_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Box Plot's numbers of each numeric column, per group."""
    group_var, codes = group_column(table, request.group_by)
    groups = None if codes is None else group_rows(codes, len(group_var.values))
    columns = {}
    for index in column_indices(table, request.columns):
        var = variable(table, index)
        require_numeric(var)
        values = column_values(table, var)
        parts = [values] if groups is None else values_by_group(values, groups)
        columns[index] = {"groups": [_box(part) for part in parts]}
    return {"n_rows": len(table), "columns": columns}
