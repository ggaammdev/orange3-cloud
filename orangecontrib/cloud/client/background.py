"""Requests that the user can stop at any moment, each a coroutine on one background thread.

:func:`run_in_background` runs a coroutine on the event loop of that thread, which starts when
it is first needed and stays. Cancelling the future that it returns ends the coroutine where it
waits, within milliseconds: while it connects, waits for data or pauses before another try.
(A thread that waits for a socket can't be ended from outside.)

Calls that can't be interrupted, such as looking up a name in the network or a question of the
system about its password store, run through ``asyncio.to_thread``, each on a daemon thread of
its own (:class:`_DaemonThreads`). So one that hangs holds up neither a cancelled coroutine nor
the end of Python: threads of Python's own ``ThreadPoolExecutor`` are waited for then.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Coroutine
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, TypeVar

__all__ = ["run_in_background"]

T = TypeVar("T")

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None


class _DaemonThreads(ThreadPoolExecutor):
    """Runs each call on a new daemon thread."""

    def submit(self, fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> Future[T]:
        """Start ``fn`` at once."""
        future: Future[T] = Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                result = fn(*args, **kwargs)
            except BaseException as exc:  # noqa: BLE001 - for whoever waits for the future
                future.set_exception(exc)
            else:
                future.set_result(result)

        threading.Thread(target=run, name="orange3-cloud-call", daemon=True).start()
        return future


def _background_loop() -> asyncio.AbstractEventLoop:
    """The event loop of the background thread."""
    global _loop
    with _lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            _loop.set_default_executor(_DaemonThreads())
            threading.Thread(
                target=_loop.run_forever, name="orange3-cloud-requests", daemon=True
            ).start()
        return _loop


def run_in_background(
    coroutine: Coroutine[Any, Any, T], done: Callable[[T | None, Exception | None], None]
) -> Future[T]:
    """Run ``coroutine``, and then call ``done`` with its result and ``None``, or with ``None``
    and its error. ``done`` is called on the background thread, and not at all once the returned
    future is cancelled, which ends the coroutine."""

    def on_done(future: Future[T]) -> None:
        if future.cancelled():
            return
        error = future.exception()
        if error is None:
            done(future.result(), None)
        elif isinstance(error, Exception):
            done(None, error)

    future = asyncio.run_coroutine_threadsafe(coroutine, _background_loop())
    future.add_done_callback(on_done)
    return future
