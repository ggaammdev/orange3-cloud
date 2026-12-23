"""``shared_values`` statistics: which text columns of two tables fit together."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import (
    MissingTableError,
    StatsError,
    column_indices,
    column_values,
    variable,
)
from orangecontrib.cloud.server.ops.stats.registration import statistics
from orangecontrib.cloud.server.worker import worker_store

__all__ = ["shared_value_stats"]


def _texts(table: Any, columns: list[int]) -> list[set]:
    """The different values of each of the text ``columns``. Orange's Merge Data,
    which this follows, counts missing text too."""
    texts = []
    for index in columns:
        var = variable(table, index)
        if not var.is_string:
            raise StatsError(f"'{var.name}' isn't a text column.")
        texts.append(set(column_values(table, var)))
    return texts


@statistics(StatsKind.SHARED_VALUES)
def shared_value_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """How many different values each of the ``columns`` (rows of ``shared``) has
    in common with each of the ``other_columns`` of ``other_table``."""
    with worker_store().reading(request.other_table) as other:
        if other is None:
            raise MissingTableError(request.other_table)
        theirs = _texts(other, request.other_columns)
    ours = _texts(table, column_indices(table, request.columns))
    shared = [[len(values & others) for others in theirs] for values in ours]
    return {"n_rows": len(table), "shared": np.array(shared, dtype=int)}
