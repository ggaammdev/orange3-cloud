"""What the rankings of plots share: :class:`PlotScores`, which goes through the
combinations of a table's columns for the ``score_plots`` job (:mod:`.plot_scores`).

**ReliefF.** Orange's widgets show the combinations of the most relevant columns first,
which ReliefF finds. It takes seconds on a million rows, and can't be stopped: it goes on
after its job is cancelled. Two at once take nine times as long as one, so they run one
after the other, and the worker remembers the last orders (:func:`order_by_relevance`).
When the user pauses and continues, the new job waits for the order that the first one
began.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterator
from typing import Any

from orangecontrib.cloud.protocol.jobs import PlotScoresParams
from orangecontrib.cloud.server.worker import JobContext

__all__ = ["RELIEF_BYTES", "NotScored", "PlotScores", "order_by_relevance"]

#: Bytes per value while ReliefF orders the columns (measured: 34 to 35).
RELIEF_BYTES = 40


class NotScored(Exception):
    """A combination can't be scored. The message says why, to the user."""


class PlotScores(ABC):
    """The scores of one kind of plot for combinations of a table's columns, or for the
    orders of each: of all rows."""

    def __init__(self, ctx: JobContext, table: Any, params: PlotScoresParams):
        started = time.monotonic()
        self.table, self.params = table, params
        #: The columns that are combined, in the order that the combinations follow.
        self.order = list(params.columns)
        self.total = self.count()
        self.columns: dict[int, Any] = {}
        for i, index in enumerate(self.order):
            ctx.check_cancelled()
            self.report(ctx, params.first, f"Reading column {i + 1} of {len(self.order)}")
            self.columns[index] = self.read(index)
        self.reading_seconds = time.monotonic() - started

    def report(self, ctx: JobContext, scored: int, status: str) -> None:
        """Show the progress: how many combinations are ``scored``, and the ``status``."""
        ctx.progress(scored / max(1, self.total), status)

    @classmethod
    @abstractmethod
    def row_bytes(cls, table: Any, params: PlotScoresParams) -> int:
        """The memory that scoring needs, for each row of the table."""

    @abstractmethod
    def read(self, index: int) -> Any:
        """A column's values, as the scores need them."""

    @abstractmethod
    def count(self) -> int:
        """How many combinations there are."""

    @abstractmethod
    def combinations(self) -> Iterator[tuple[int, ...]]:
        """The combinations, as places in ``order``, as Orange's widget goes through them."""

    @abstractmethod
    def score(self, combination: tuple[int, ...]) -> float | None:
        """The score of a combination of columns; ``None``: it can't be drawn, or has too few
        rows. Raises :class:`NotScored` if it has no score for another reason."""


#: Held while ReliefF runs, and the last orders that it gave.
_relief_lock = threading.Lock()
_orders: OrderedDict[tuple, list[int]] = OrderedDict()
MAX_ORDERS = 32


def order_by_relevance(ctx: JobContext, key: tuple, find: Callable[[], list[int]]) -> list[int]:
    """The order of a table's columns that ``find`` gives with ReliefF, or gave before for
    the same ``key``: one at a time (see the module's documentation)."""
    while not _relief_lock.acquire(timeout=0.1):
        ctx.check_cancelled()
    try:
        if key not in _orders:
            _orders[key] = find()
            while len(_orders) > MAX_ORDERS:
                _orders.popitem(last=False)
        return list(_orders[key])
    finally:
        _relief_lock.release()
