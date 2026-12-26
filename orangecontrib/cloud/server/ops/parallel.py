"""The parts of a job's work side by side, on all cores of the machine: in the worker's
threads if the work releases Python's lock, and else in processes, which also end at once
when the job is cancelled. The work says how far it is by calling a :data:`Report`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.recipes.workers import Threads, in_parallel
from orangecontrib.cloud.server.ops.parts import RecipeParts
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import JobContext, OperationError

__all__ = ["JobProgress", "Progress", "Report", "in_processes", "in_threads"]

#: Longer work is refused: two hours. And longer work than this says how long it takes, in
#: the job's status.
MOST_SECONDS, LONG_SECONDS = 7200.0, 60.0

#: Gets how much is done of how much, and may raise an error to end the work.
Report = Callable[[int, int], None]
#: Gives the :data:`Report` of the work that takes the job's progress from one share to another.
Progress = Callable[[float, float], Report]


class JobProgress:
    """How far a job is, with the ``status`` that it shows, and the cores that it has."""

    def __init__(self, ctx: JobContext, status: str):
        self.ctx, self.status = ctx, status
        self.threads = worker_threads()

    def progress(self, start: float, stop: float) -> Report:
        """For the work that takes the job's progress from ``start`` to ``stop``. It raises an
        error when the job is cancelled."""

        def report(done: int, total: int) -> None:
            self.ctx.check_cancelled()
            self.ctx.progress(start + (stop - start) * done / max(total, 1), self.status)

        return report

    def only_says(self, seconds: float, most_seconds: float | None, too_long: str) -> bool:
        """Whether the job only says that its work takes about ``seconds``, because that is
        more than the user knows of (the param ``most_seconds``). It is refused with the
        message ``too_long``, with a place for ``time``, if it is more than
        :data:`MOST_SECONDS`."""
        if seconds > MOST_SECONDS:
            message = too_long.format(time=rough_duration(seconds))
            raise OperationError(ErrorCode.BAD_REQUEST, message)
        if most_seconds is not None and seconds > most_seconds:
            return True
        if seconds > LONG_SECONDS:
            self.status += f", {rough_duration(seconds)}"
        return False


def in_threads(
    function: Callable[[Any], None], items: Sequence[Any], threads: int, report: Report
) -> None:
    """``function(item)`` for all ``items``, in as many ``threads``. When ``report`` raises an
    error, those that run go on to their end, and no other starts."""
    pool = ThreadPoolExecutor(threads)
    try:
        for done, _ in enumerate(pool.map(function, items)):
            report(done, len(items))
    finally:
        pool.shutdown(cancel_futures=True)


def in_processes(
    ctx: JobContext,
    function: Callable[[int], Any],
    n: int,
    report: Report,
    at_once: int | None = None,
    shared: Sequence[Any] = (),
) -> list[Any]:
    """The results of ``function(i)`` for ``i`` from 0 to ``n`` - 1, computed in as many
    processes at a time as there are cores, or ``at_once`` if that is less. The processes
    share the worker's memory, and their results are pickled, but for the objects ``shared``
    of the worker, such as a table, which the results may refer to. They end at once when one
    fails, or when ``report``, called twice a second, raises an error. Where that isn't
    possible (:meth:`~.parts.RecipeParts.available`), threads do it, and those that run go
    on to their end."""
    threads = worker_threads()
    at_once = max(1, min(n, threads, at_once or threads))
    if RecipeParts.available():
        workers = RecipeParts(ctx, threads // at_once, function, shared)
    else:
        workers = Threads(function)
    return in_parallel(workers.run, n, report, at_once, workers.close)
