"""``distribution`` statistics: Orange's Distributions."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    StatsError,
    column_indices,
    column_values,
    equal_bins,
    group_column,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["distribution_stats"]

#: Bins of a numeric column without a ``binning``.
EQUAL_BINS = 10

#: Points at which a fitted curve is given, as in Orange's Distributions.
CURVE_POINTS = 100


def _binnings(var: Any, values: np.ndarray) -> list[Any]:
    """The binnings that Orange's Distributions widget offers for a column."""
    from Orange.data import ContinuousVariable
    from Orange.preprocess.discretize import decimal_binnings, time_binnings

    if var.is_time:
        return time_binnings(values, min_unique=5)
    exact = type(var) is ContinuousVariable  # Distributions' min_var_resolution
    min_width = 10**-var.number_of_decimals if exact else 0
    return decimal_binnings(values, min_width=min_width, add_unique=10, min_unique=5)


def _counts(codes: np.ndarray, groups: np.ndarray | None, n_bins: int, n_groups: int) -> np.ndarray:
    """Counts per bin (``codes``), and per group: shape (bins,) or (bins, groups)."""
    if groups is None:
        return np.bincount(codes, minlength=n_bins)[:n_bins].astype(float)
    flat = np.bincount(codes * n_groups + groups.astype(int), minlength=n_bins * n_groups)
    return flat[: n_bins * n_groups].reshape(n_bins, n_groups).astype(float)


def _ash(values: np.ndarray, x: np.ndarray, sigma: float) -> np.ndarray:
    """Orange's "Kernel density" curve (Distributions' ``AshCurve.pdf``)."""
    hist, _ = np.histogram(values, x)
    kernel_x = np.arange(len(x)) - len(hist) / 2
    kernel = 1 / (np.sqrt(2 * np.pi)) * np.exp(-((kernel_x * sigma) ** 2) / 2)
    ash = np.convolve(hist, kernel, mode="same")
    return ash / ash.sum()


def _curve(values: np.ndarray, x: np.ndarray, request: StatsRequest) -> dict[str, Any] | None:
    """A fitted curve at the points ``x``, as Distributions draws it."""
    if not values.size:
        return None
    if request.fit == "kde":
        return {"params": (), "y": _ash(values, x, (22 - request.smoothing) / 40)}
    import scipy.stats

    dist = getattr(scipy.stats, str(request.fit))
    params = tuple(float(p) for p in dist.fit(values))
    return {"params": params, "y": dist.pdf(x, *params)}


def _numeric_distribution(
    var: Any, values: np.ndarray, groups: np.ndarray | None, n_groups: int, request: StatsRequest
) -> dict[str, Any]:
    defined = ~np.isnan(values)
    result: dict[str, Any] = {}
    if request.thresholds is not None:
        thresholds = np.asarray(request.thresholds, dtype=float)
    elif request.binning is None:
        thresholds = equal_bins(values[defined], EQUAL_BINS)
    else:
        binnings = _binnings(var, values)
        result["binnings"] = binnings
        result["binning"] = index = min(request.binning, len(binnings) - 1)
        thresholds = np.asarray(binnings[index].thresholds, dtype=float)
    result["thresholds"] = thresholds
    valid = defined if groups is None else defined & ~np.isnan(groups)
    data = values[valid]
    if groups is None:
        result["counts"] = np.histogram(data, thresholds)[0].astype(float)
        parts = [data]
    else:
        codes = groups[valid]
        parts = [data[codes == i] for i in range(n_groups)]
        result["counts"] = np.column_stack(
            [np.histogram(part, thresholds)[0] for part in parts]
        ).astype(float)
        ungrouped = values[defined & ~valid]
        result["group_missing"] = np.histogram(ungrouped, thresholds)[0].astype(float)
    result["n_valid"] = int(data.size)
    if request.fit is not None:
        x = np.linspace(thresholds[0], thresholds[-1], CURVE_POINTS)
        result["curve_x"] = x
        result["curves"] = [_curve(part, x, request) for part in parts]
    return result


def _categorical_distribution(
    var: Any, values: np.ndarray, groups: np.ndarray | None, n_groups: int
) -> dict[str, Any]:
    n_values = len(var.values)
    defined = ~np.isnan(values)
    if groups is None:
        counts = _counts(values[defined].astype(int), None, n_values, 0)
        return {"counts": counts, "n_valid": int(defined.sum())}
    grouped = ~np.isnan(groups)
    both = defined & grouped
    counts = _counts(values[both].astype(int), groups[both], n_values, n_groups)
    ungrouped = values[defined & ~grouped].astype(int)
    undefined = groups[~defined & grouped].astype(int)
    return {
        "counts": counts,
        "n_valid": int(both.sum()),
        # Box Plot also shows the rows whose group is missing, as a group, and
        # those whose value is missing, in each group and in that last one.
        "group_missing": _counts(ungrouped, None, n_values, 0),
        "value_missing": np.append(
            _counts(undefined, None, n_groups, 0), np.sum(~defined & ~grouped)
        ),
    }


@statistics(StatsKind.DISTRIBUTION)
def distribution_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Counts per value or bin of each column, per group, and fitted curves."""
    group_var, groups = group_column(table, request.group_by)
    n_groups = len(group_var.values) if group_var is not None else 0
    columns = {}
    for index in column_indices(table, request.columns):
        var = variable(table, index)
        values = column_values(table, var)
        if var.is_string:
            if request.columns is None:
                continue
            raise StatsError(f"'{var.name}' is a text column.")
        missing = int(np.isnan(values).sum())
        if var.is_discrete:
            column = _categorical_distribution(var, values, groups, n_groups)
        elif missing == len(values):
            column = {"counts": None, "n_valid": 0}
        else:
            column = _numeric_distribution(var, values, groups, n_groups, request)
        columns[index] = {**column, "missing": missing}
    return {"n_rows": len(table), "columns": columns}
