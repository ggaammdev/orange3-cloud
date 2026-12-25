"""The parts of a long computation side by side, until it is cancelled: Cloud Impute's models,
and jobs of the machine that hold Python's lock.

:func:`in_parallel` has them computed by :class:`Workers`. On the machine these are processes
that can be stopped (``RecipeParts`` in ``server/ops/parts.py``). :class:`Threads` can't be.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any, Protocol

__all__ = ["Threads", "Workers", "in_parallel"]

#: Seconds between two looks at whether the work was cancelled.
POLL_SECONDS = 0.5


class Workers(Protocol):
    """Where the parts are computed. It is made with a function of a part's number whose
    results can be pickled."""

    def run(self, i: int) -> Any:
        """The function's result for the part ``i``. Called from several threads."""

    def close(self) -> None:
        """Stop what still runs, if that is possible."""


class Threads:
    """Does the work in the threads that call :meth:`run`, where nothing can stop
    it: for the machine's tests on a computer that can't fork processes."""

    def __init__(self, work: Callable[[int], Any]):
        self.run = work

    def close(self) -> None:
        """What still runs goes on to its end."""


def in_parallel(
    work: Callable[[int], Any],
    n: int,
    progress: Callable[[int, int], Any],
    at_once: int,
    stop: Callable[[], None],
) -> list[Any]:
    """``work(i)`` for ``n`` parts, ``at_once`` at a time, until one fails or
    ``progress(done, n)`` raises an exception. Then no other starts, and ``stop()``
    has to end those that run."""
    pool = ThreadPoolExecutor(max(1, at_once))
    try:
        futures = [pool.submit(work, i) for i in range(n)]
        running = set(futures)
        while running:
            progress(n - len(running), n)
            done, running = wait(running, POLL_SECONDS, FIRST_COMPLETED)
            for future in done:
                future.result()  # raises what went wrong, without waiting for the rest
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        stop()
        pool.shutdown()
