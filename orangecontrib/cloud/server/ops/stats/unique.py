"""``unique`` statistics: the columns that can name the rows."""

from __future__ import annotations

from typing import Any

import pandas as pd

from orangecontrib.cloud.protocol.recipes.reshape import is_defined
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import column_indices, column_values, variable
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["unique_stats"]


def _is_unique(table: Any, index: int) -> bool:
    """Whether no two rows have the same value; as in Orange's Melt, any number of
    them may have none."""
    column = column_values(table, variable(table, index))
    defined = column[is_defined(column)]
    return len(pd.unique(defined)) == len(defined)


@statistics(StatsKind.UNIQUE)
def unique_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """Which of the ``columns`` have a different value in each row."""
    indices = column_indices(table, request.columns)
    return {"n_rows": len(table), "unique": [i for i in indices if _is_unique(table, i)]}
