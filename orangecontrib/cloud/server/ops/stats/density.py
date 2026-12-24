"""``density`` statistics: Orange's Violin Plot.

The curve of a group is Orange's kernel density estimate, with its bandwidth and at
its 1,000 points. Orange adds up a kernel for every row, which takes 24 s for a
million of them. The values of a group with more than :data:`EXACT_ROWS`, in a table
with more rows than the request's ``values_up_to``, are put into narrow bins first and
count as that many times their bin's mean. So a value that repeats stays where it is,
and only the spread within a bin is lost. That changed a curve by less than a
ten-thousandth of its height in everything that was compared with Orange's
(``tests/test_cloud_violin_plot.py``), and can change it by a 2,000th at the very most,
where many rows have one of two values in the same bin. The box always comes from the
values themselves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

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

__all__ = ["density_stats"]

#: Points of a curve, as in Orange's Violin Plot.
CURVE_POINTS = 1000
#: Bins that a kernel reaches to each side: a normal one has 200 in its bandwidth, and
#: the others, whose edges and tip need narrower ones, 2,000.
BINS = 2000
#: The values of groups with at most this many rows are never binned: it wouldn't be
#: faster, and with few rows a single one of them shows in the curve.
EXACT_ROWS = 5000
#: Points of a curve computed at once.
POINTS_AT_ONCE = 20


class Kernel(NamedTuple):
    """A kernel of scikit-learn's ``KernelDensity``, for distances in bandwidths."""

    function: Callable[[np.ndarray], np.ndarray]
    reach: float  #: beyond this distance, it adds nothing that a sum could show
    area: float


KERNELS = {
    "gaussian": Kernel(lambda u: np.exp(-u * u / 2), 10, np.sqrt(2 * np.pi)),
    "epanechnikov": Kernel(lambda u: np.maximum(1 - u * u, 0), 1, 4 / 3),
    "linear": Kernel(lambda u: np.maximum(1 - np.abs(u), 0), 1, 1),
}


def _bandwidth(values: np.ndarray) -> float:
    """Scott's rule, as in SciPy's ``gaussian_kde``; 1 where that fails."""
    bandwidth = float(len(values) ** -0.2 * np.std(values, ddof=1))
    return bandwidth if 0 < bandwidth < np.inf else 1.0


def _bins(values: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """The means of the values in each bin that has any, and how many it has. The
    ``values`` are sorted and begin at 0."""
    numbers = values / width
    np.floor(numbers, out=numbers)
    starts = np.append(0, np.flatnonzero(numbers[1:] != numbers[:-1]) + 1)
    counts = np.diff(np.append(starts, len(values)))
    return np.add.reduceat(values, starts) / counts, counts


def _curve(values: np.ndarray, kernel: Kernel, binned: bool) -> dict[str, Any]:
    """The density of the sorted ``values`` at Orange's points, for its Violin Plot's
    ``fit_kernel``. Changes ``values``: they become distances from the first one, so
    that no digits are lost where they are far from 0, as times are."""
    bandwidth, origin = _bandwidth(values), values[0]
    values -= origin
    margin = 2 * bandwidth
    x = np.linspace(-margin, values[-1] + margin, CURVE_POINTS)
    reach = kernel.reach * bandwidth
    if binned:
        places, counts = _bins(values, reach / BINS)
    else:
        places, counts = values, np.ones(len(values))
    y = np.empty(CURVE_POINTS)
    for start in range(0, CURVE_POINTS, POINTS_AT_ONCE):
        part = slice(start, start + POINTS_AT_ONCE)
        points = x[part]
        near = slice(*np.searchsorted(places, (points[0] - reach, points[-1] + reach)))
        distances = (points[:, np.newaxis] - places[near]) / bandwidth
        y[part] = kernel.function(distances) @ counts[near]
    y /= len(values) * bandwidth * kernel.area
    return {"bandwidth": bandwidth, "x": x + origin, "y": y}


def _box(values: np.ndarray) -> dict[str, float]:
    """The box of the sorted ``values``: the median, the quartiles, and the last
    values within 1.5 times their distance (Violin Plot's ``BoxItem``)."""
    q25, q75 = np.percentile(values, [25, 75])
    limit = 1.5 * (q75 - q25)
    return {
        "low": float(values[np.searchsorted(values, q25 - limit)]),
        "q25": float(q25),
        "median": float(np.median(values)),
        "q75": float(q75),
        "high": float(values[np.searchsorted(values, q75 + limit, side="right") - 1]),
    }


def _group(values: np.ndarray, kernel: Kernel, small: bool) -> dict[str, Any]:
    """The numbers of a group's ``values``, of a ``small`` table with the values. One
    without two different values has no curve."""
    values = values[np.isfinite(values)]  # a copy
    if not values.size:
        return {"n": 0}
    result: dict[str, Any] = {"n": int(values.size)}
    if small:
        result["values"] = values.copy()
    values.sort()
    result.update(_box(values))
    if values[0] < values[-1]:
        result.update(_curve(values, kernel, binned=not small and len(values) > EXACT_ROWS))
    return result


@statistics(StatsKind.DENSITY)
def density_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Violin Plot's curve and box of each numeric column, per group, and the values
    themselves for a table of at most ``values_up_to`` rows."""
    group_var, codes = group_column(table, request.group_by)
    groups = None if codes is None else group_rows(codes, len(group_var.values))
    small = len(table) <= request.values_up_to
    kernel = KERNELS[request.kernel]
    columns = {}
    for index in column_indices(table, request.columns):
        var = variable(table, index)
        require_numeric(var)
        values = column_values(table, var)
        parts = [values] if groups is None else values_by_group(values, groups)
        columns[index] = {"groups": [_group(part, kernel, small) for part in parts]}
    return {"n_rows": len(table), "columns": columns}
