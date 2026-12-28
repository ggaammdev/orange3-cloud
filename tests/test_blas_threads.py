"""The threads of the worker's matrix calculations (``server/blas_threads.py``)."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import scipy.linalg  # noqa: F401 - with a BLAS library of its own
from threadpoolctl import ThreadpoolController, threadpool_limits

from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import run_operation


def test_all_threads_after_jobs_that_overlap():
    """As two k-Means jobs: the second one's limit begins and ends after the first one's."""
    libraries = ThreadpoolController().select(user_api="blas").lib_controllers
    if not libraries or worker_threads() == 1:
        pytest.skip("BLAS has no number of threads here, as on macOS, or only one")
    begun, both, ended = threading.Event(), threading.Event(), threading.Event()

    def first(ctx):
        with threadpool_limits(1, user_api="blas"):
            begun.set()
            assert both.wait(20)
        ended.set()

    def second(ctx):
        assert begun.wait(20)
        with threadpool_limits(1, user_api="blas"):
            both.set()
            assert ended.wait(20)

    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(run_operation, f"j-{i}", "test", work, {}, {}, {})
            for i, work in enumerate((first, second))
        ]
        assert [job.result()["ok"] for job in jobs] == [True, True]
    assert {library.get_num_threads() for library in libraries} == {worker_threads()}
