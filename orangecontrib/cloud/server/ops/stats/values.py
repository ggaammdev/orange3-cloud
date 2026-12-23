"""``values`` statistics: Edit Domain's and Create Class's counts."""

from __future__ import annotations

from typing import Any

from orangecontrib.cloud.protocol.recipes.value_counts import value_counts
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import column_indices, variable
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["value_stats"]

#: A column with more distinct values isn't listed.
MAX_VALUES = 100_000


@statistics(StatsKind.VALUES)
def value_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Each column's values and how many rows have each."""
    columns = {}
    for index in column_indices(table, request.columns):
        counts = value_counts(table, variable(table, index))
        column = {**counts._asdict(), "n_values": len(counts.values)}
        if len(counts.values) > MAX_VALUES:
            column.update(values=None, counts=None, first_seen=None)
        columns[index] = column
    return {"n_rows": len(table), "columns": columns}
