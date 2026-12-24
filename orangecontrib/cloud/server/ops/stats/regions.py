"""``regions`` statistics: the rows in regions selected on a plot."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.recipes.selection import row_groups, within
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import StatsError, variable
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["region_stats"]


def _mark(table: Any, region: Region) -> tuple[int, Any]:
    """The region as a mark of the selection's recipes."""
    bounds = [(variable(table, column), low, high) for column, low, high in region.bounds]
    for var, _, _ in bounds:
        if not var.is_primitive():
            raise StatsError(f"'{var.name}' is a text column.")
    return region.group, within(bounds)


@statistics(StatsKind.REGIONS)
def region_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """How many rows the regions put into each group; first the rows in none."""
    marks = [_mark(table, region) for region in request.regions]
    n_groups = max((group for group, _ in marks), default=0)
    counts = np.bincount(row_groups(table, marks), minlength=n_groups + 1)
    return {"n_rows": len(table), "counts": counts}
