"""``anova`` statistics: how much numeric columns differ between the values of
categorical ones, by which Orange's Violin Plot and Box Plot can order their columns."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import f_oneway

from orangecontrib.cloud.protocol.recipes.groups import Groups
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

__all__ = ["anova_stats"]


def _p_value(values: np.ndarray, groups: Groups) -> float:
    """The p-value for the ``values`` of the ``groups``, without missing ones; NaN
    without two groups that have any."""
    parts = [part[~np.isnan(part)] for part in values_by_group(values, groups)]
    parts = [part for part in parts if part.size]
    return float(f_oneway(*parts)[1]) if len(parts) > 1 else np.nan


@statistics(StatsKind.ANOVA)
def anova_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """The p-value of a one-way ANOVA of each of the numeric ``columns`` in the groups
    of each of the categorical ``other_columns``: ``p[column, other column]``."""
    numeric = {}
    for index in column_indices(table, request.columns):
        numeric[index] = variable(table, index)
        require_numeric(numeric[index])
    p = {}
    for other in request.other_columns:
        group_var, codes = group_column(table, other)
        groups = group_rows(codes, len(group_var.values))
        for index, var in numeric.items():
            p[index, other] = _p_value(column_values(table, var), groups)
    return {"n_rows": len(table), "p": p}
