"""``basic`` statistics: Orange's Feature Statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    column_indices,
    column_values,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["basic_stats"]


def _float(value: Any) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _entropy(x: np.ndarray) -> float:
    """Entropy of the values of a categorical column, as Feature Statistics."""
    import Orange.statistics.util as ut
    import scipy.stats as ss

    counts = ut.bincount(x[:, 0])[0]
    return float(ss.entropy(counts / np.sum(counts)))


def _coefficient_of_variation(x: np.ndarray) -> float:
    import Orange.statistics.util as ut

    mean = _float(ut.nanmean(x, axis=0))
    if np.isclose(mean, 0, atol=1e-12):
        return float("inf")
    return float(np.sqrt(_float(ut.nanvar(x, axis=0))) / mean)


def _basic(var: Any, values: np.ndarray) -> dict[str, float | int]:
    """Missing values, min, max, mean, median, mode and dispersion of a
    column; NaN where Feature Statistics shows nothing."""
    import Orange.statistics.util as ut

    nan = float("nan")
    stats: dict[str, float | int] = dict.fromkeys(
        ("min", "max", "mean", "median", "mode", "dispersion"), nan
    )
    if var.is_string:
        stats["missing"] = int(np.sum(values == var.Unknown))
        return stats
    x = values.reshape(-1, 1)
    stats["missing"] = int(ut.countnans(x))
    if not np.isfinite(x).any():
        return stats
    stats["min"] = _float(ut.nanmin(x, axis=0))
    stats["max"] = _float(ut.nanmax(x, axis=0))
    stats["mode"] = _float(ut.nanmode(x, axis=0)[0])
    if var.is_discrete:
        stats["dispersion"] = _entropy(x)
    else:
        stats["mean"] = _float(ut.nanmean(x, axis=0))
        stats["median"] = _float(ut.nanmedian(x, axis=0))
        if not var.is_time:
            stats["dispersion"] = _coefficient_of_variation(x)
    return stats


@statistics(StatsKind.BASIC)
def basic_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Missing values, extremes, averages and dispersion of each column."""
    columns = {}
    for index in column_indices(table, request.columns):
        var = variable(table, index)
        columns[index] = _basic(var, column_values(table, var))
    return {"n_rows": len(table), "columns": columns}
