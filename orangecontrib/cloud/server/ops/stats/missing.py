"""``missing`` statistics: the missing values in each part of the table, as in Orange's
Data Info."""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.columns import column_values
from orangecontrib.cloud.server.ops.stats.registration import statistics

__all__ = ["missing_stats"]


def _missing_metas(table: Any) -> int:
    """Not ``Table.get_nan_count_metas``: with several text columns, that counts the
    missing texts of all of them for each one."""
    missing = 0
    for var in table.domain.metas:
        values = column_values(table, var)
        missing += np.sum(values == var.Unknown if var.is_string else np.isnan(values))
    return int(missing)


@statistics(StatsKind.MISSING)
def missing_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """For the features, the targets and the metas, how many values are missing, how many
    there are, and whether they are stored as a sparse matrix."""
    domain = table.domain
    parts = (
        ("attributes", int(table.get_nan_count_attribute()), table.X_density()),
        ("class_vars", int(table.get_nan_count_class()), table.Y_density()),
        ("metas", _missing_metas(table), table.metas_density()),
    )
    return {
        "n_rows": len(table),
        "parts": {
            name: {
                "missing": missing,
                "cells": len(table) * len(getattr(domain, name)),
                "sparse": bool(density > table.DENSE),
            }
            for name, missing, density in parts
        },
    }
