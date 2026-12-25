"""How many rows some tables have in common: the ``overlaps`` job, for Cloud Venn Diagram.

The rows are matched as the recipe matches them that gives the rows of the selected regions
(:mod:`~orangecontrib.cloud.protocol.recipes.venn`), so a region has as many rows as the
diagram says. Only the counts leave the machine.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode, RecipeError
from orangecontrib.cloud.protocol.jobs import JobKind, OverlapsParams, OverlapsResult
from orangecontrib.cloud.protocol.recipes.venn import (
    MAX_TABLES,
    Matching,
    RowsBy,
    match_rows,
    matching_bytes,
)
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["overlaps"]

TOO_LARGE = (
    "Comparing the {rows:,} rows of all tables needs about {needed:.1f} GB of memory, but the "
    "machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, or fewer "
    "rows."
)


@operation(JobKind.OVERLAPS)
def overlaps(ctx: JobContext) -> dict[str, Any]:
    """Count the rows of ``inputs["tables"]`` in each region of a Venn diagram, with
    :class:`OverlapsParams`. The result is an :class:`OverlapsResult`."""
    tables = ctx.table("tables")
    if not isinstance(tables, list) or not 1 <= len(tables) <= MAX_TABLES:
        raise OperationError(ErrorCode.BAD_REQUEST, f"'tables' must be 1 to {MAX_TABLES} tables.")
    try:
        params = OverlapsParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    matching = Matching(RowsBy(params.by), params.column)
    n_rows = sum(map(len, tables))
    needed = matching_bytes(n_rows, matching)
    free = make_room(ctx, needed)
    if needed > free:
        message = TOO_LARGE.format(rows=n_rows, needed=needed / 1e9, free=free / 1e9)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    ctx.progress(0.0, f"Comparing {n_rows:,} rows")
    try:
        matched = match_rows(tables, matching, ctx.check_cancelled)
    except RecipeError as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    result = OverlapsResult(counts=matched.counts().tolist(), rows=matched.rows())
    return result.model_dump(mode="json")
