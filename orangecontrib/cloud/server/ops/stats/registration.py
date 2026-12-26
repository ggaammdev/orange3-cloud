"""The statistics kinds: :func:`statistics` registers a kind's function, and
:func:`register_kinds` those of the modules in :data:`KIND_MODULES`."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest

__all__ = ["KINDS", "KIND_MODULES", "register_kinds", "statistics"]

#: Computes one kind of statistics of an Orange table: a ``dict``.
Statistics = Callable[[Any, StatsRequest], dict[str, Any]]

#: The modules of this package whose ``@statistics`` functions are the kinds.
KIND_MODULES = (
    "anova",
    "basic",
    "contingency",
    "density",
    "distribution",
    "histogram2d",
    "missing",
    "pair_counts",
    "quantiles",
    "regions",
    "shared_values",
    "unique",
    "values",
)

#: The registered functions by kind.
KINDS: dict[StatsKind, Statistics] = {}


def statistics(kind: StatsKind) -> Callable[[Statistics], Statistics]:
    """Register ``func(table, request) -> dict`` as the statistics ``kind``."""

    def decorator(func: Statistics) -> Statistics:
        KINDS[kind] = func
        return func

    return decorator


def register_kinds() -> None:
    """Register the kinds of :data:`KIND_MODULES`: importing a module registers
    its ``@statistics`` functions."""
    for name in KIND_MODULES:
        importlib.import_module(f"{__package__}.{name}")
