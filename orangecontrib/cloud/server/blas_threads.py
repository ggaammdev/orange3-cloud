"""The threads of the worker's matrix calculations (BLAS): all of them again after each job.

Some of scikit-learn's functions, such as k-Means, allow BLAS only one thread while they run, for
the whole process, and then set what was allowed when they began. If two jobs do so at the same
time, the first to end allows all threads again, and the second then sets what it found: one. That
would last until the machine stops. So the worker allows all threads again as soon as no job runs.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["all_threads_afterwards"]

_lock = threading.Lock()
_running = 0


@contextmanager
def all_threads_afterwards() -> Iterator[None]:
    """For the time that a job runs in this process. After the last of those that run at the
    same time, BLAS may use all of the worker's threads."""
    global _running
    with _lock:
        _running += 1
    try:
        yield
    finally:
        with _lock:
            _running -= 1
            if not _running:
                _allow_all()


def _allow_all() -> None:
    from threadpoolctl import threadpool_limits

    from orangecontrib.cloud.server.resources import worker_threads  # it imports worker.py

    threadpool_limits(limits=worker_threads(), user_api="blas")  # without "with", it stays
