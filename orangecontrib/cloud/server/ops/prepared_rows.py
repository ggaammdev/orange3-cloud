"""What jobs share that prepare all rows of a table with Orange's own code before they compare
them, as Orange's learners do: a column for each value of a categorical feature, and missing
values as the column's mean (Cloud Outliers, Cloud DBSCAN, Cloud Louvain Clustering).

They refuse tables whose rows can't be compared, and check the memory first.
"""

from __future__ import annotations

from typing import Any

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.memory import prepared_columns
from orangecontrib.cloud.server.ops.cross_products import ColumnValues, Moments, summary
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError

__all__ = [
    "LARGEST",
    "MOST_CLUSTERS",
    "NO_VALUES",
    "PREPARED_COPIES",
    "check_free",
    "check_memory",
    "check_rows",
    "check_values",
    "n_columns",
    "prepared_bytes",
    "refuse",
    "stays_sparse",
]

#: The memory for preparing the rows, in copies of the values that come out (measured).
PREPARED_COPIES = 3.5
#: Larger numbers have no usable squares.
LARGEST = 1e150
#: More clusters than this aren't sent: a column with so many values is of no use.
MOST_CLUSTERS = 100_000

INFINITE = (
    "{}, because these features have infinite or very large values: {}. "
    "Leave out the features with Select Columns, or their rows with Select Rows."
)
CATEGORIES = " (a categorical one counts once for each of its values: '{}' has {:,})"
NO_VALUES = "None of the features has values, or more than one category."
NO_FEATURES = "At least 1 feature is required"
NO_ROWS = "At least 1 data instance is required"


def refuse(message: str) -> OperationError:
    """The error for a table or params that the job can't use."""
    return OperationError(ErrorCode.BAD_REQUEST, message)


def check_rows(table: Any) -> None:
    """Refuse a table without features or rows."""
    if not table.domain.attributes:
        raise refuse(NO_FEATURES)
    if not len(table):
        raise refuse(NO_ROWS)


def check_values(ctx: JobContext, table: Any, failed: str, largest: float = LARGEST) -> Moments:
    """Refuse a table with values that can't be compared, for which ``failed`` says what isn't
    possible, or without any. Gives the extremes of its features."""
    features = table.domain.attributes
    found = summary(ColumnValues(table, features), lambda done, total: ctx.check_cancelled())
    if not found.counts.any():
        raise refuse(NO_VALUES)
    names = [
        var.name
        for var, low, high in zip(features, found.low, found.high, strict=True)
        if low < -largest or high > largest
    ]
    if names:
        raise refuse(INFINITE.format(failed, ", ".join(names)))
    return found


def stays_sparse(table: Any) -> bool:
    """Whether the prepared values are sparse, as the table's. Orange makes them dense unless
    most of the columns are marked as sparse."""
    from Orange.data.domain import Domain, DomainConversion

    features = Domain(table.domain.attributes)
    return hasattr(table.X, "tocsr") and DomainConversion(table.domain, features).sparse_X


def n_columns(table: Any) -> int:
    """How many columns the prepared rows have, at most."""
    return prepared_columns(table.domain)


def prepared_bytes(table: Any) -> int:
    """The size of the prepared values, at most."""
    n_rows = len(table)
    values = 8 * n_rows * n_columns(table)
    return min(values, 16 * table.X.nnz + 8 * n_rows) if stays_sparse(table) else values


def check_free(ctx: JobContext, needed: float, message: str, **places: Any) -> None:
    """Fail with ``payload_too_large`` if there aren't ``needed`` bytes, after making room.
    The ``message`` has places for ``needed`` and ``free`` (GB) and the given ones."""
    free = make_room(ctx, int(needed))
    if needed > free:
        text = message.format(needed=needed / 1e9, free=free / 1e9, **places)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, text)


def check_memory(ctx: JobContext, table: Any, needed: float, message: str) -> None:
    """The same for work on a ``table``: the places are also ``rows``, ``columns`` and
    ``categories``."""
    largest = max(
        (var for var in table.domain.attributes if var.is_discrete),
        key=lambda var: len(var.values),
        default=None,
    )
    check_free(
        ctx,
        needed,
        message,
        rows=len(table),
        columns=n_columns(table),
        categories="" if largest is None else CATEGORIES.format(largest.name, len(largest.values)),
    )
