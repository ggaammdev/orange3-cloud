"""Work in forked processes (Linux only): results, errors, out of memory,
crashes, stopping a child, and several jobs' children at once."""

import os
import signal
import threading
import time

import numpy as np
import pytest

from orangecontrib.cloud.server import forked
from orangecontrib.cloud.server.forked import (
    ForkedParts,
    PartCrashed,
    PartFailed,
    PartKilled,
    PartStopped,
    ResultTooLarge,
)

pytestmark = pytest.mark.skipif(not forked.available(), reason="forked processes: Linux only")

#: Shared with the children copy-on-write (set before the zygote forks).
TABLE = np.arange(1_000_000, dtype=float)


class Unpicklable:
    """A result whose pickling raises ``error``."""

    def __init__(self, error):
        self.error = error

    def __reduce__(self):
        raise self.error


def work(args):
    """What the children run: ``args`` is (what, value)."""
    what, value = args
    if what == "sum":
        return float(TABLE[: int(value)].sum()), os.getpid()
    if what == "fail":
        raise ValueError(value)
    if what == "memory":
        raise MemoryError()
    if what == "unpicklable":
        return Unpicklable(value)
    if what == "signal":
        os.kill(os.getpid(), value)
    if what == "sleep":
        time.sleep(value)
    if what == "arrays":
        large = [TABLE[:200_001] * 2, TABLE[:300_000].astype(np.float32)]
        return {"table": TABLE, "large": large, "small": TABLE[:3], "none": TABLE[:0]}
    if what == "random":
        return np.random.random()
    if what == "openmp":  # k-means computes with as many OpenMP threads as there are cores
        from sklearn.cluster import KMeans

        rows = TABLE[:6000].reshape(-1, 3) % 7
        return float(KMeans(n_clusters=3, n_init=1, random_state=0).fit(rows).inertia_)
    return None


@pytest.fixture
def parts():
    parts = ForkedParts(work)
    parts.start()
    yield parts
    parts.close()


def test_results_and_errors(parts):
    total, pid = parts.run("a", ("sum", 10))
    assert total == 45.0 and pid not in (os.getpid(), parts.zygote)
    with pytest.raises(PartFailed, match="^ValueError: bad$") as failed:
        parts.run("b", ("fail", "bad"))
    assert "in work" in failed.value.details
    with pytest.raises(PartFailed, match="^TypeError: can't$"):
        parts.run("b2", ("unpicklable", TypeError("can't")))
    with pytest.raises(MemoryError):
        parts.run("c", ("memory", None))
    with pytest.raises(MemoryError):
        parts.run("c2", ("unpicklable", MemoryError()))
    with pytest.raises(PartKilled):  # SIGKILL from outside: the OOM killer
        parts.run("d", ("signal", signal.SIGKILL))
    with pytest.raises(PartCrashed, match=r"SIGSEGV(.|\n)*Segmentation fault"):
        parts.run("e", ("signal", signal.SIGSEGV))
    # Many at once, from threads.
    results = {}
    threads = [
        threading.Thread(target=lambda i=i: results.update({i: parts.run(f"t{i}", ("sum", i))}))
        for i in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert {i: r[0] for i, r in results.items()} == {i: float(sum(range(i))) for i in range(8)}
    assert not os.listdir(parts.folder)  # result files are deleted


def test_large_results(parts):
    """The values of large arrays come back through a file of their own, and what both sides
    have comes back as itself. Each child has other random numbers."""
    result = parts.run("a", ("arrays", None))
    np.testing.assert_array_equal(result["large"][0], TABLE[:200_001] * 2)
    np.testing.assert_array_equal(result["large"][1], TABLE[:300_000].astype(np.float32))
    np.testing.assert_array_equal(result["table"], TABLE)
    assert result["small"].tolist() == [0, 1, 2] and not len(result["none"])
    result["large"][0][0] = 5  # an array like any other
    assert not os.listdir(parts.folder)
    np.random.random()  # loads the generator, whose state the children get
    sharing = ForkedParts(work, shared=[TABLE])
    sharing.start()
    try:
        assert sharing.run("a", ("arrays", None))["table"] is TABLE
        numbers = {sharing.run(f"r{i}", ("random", None)) for i in range(3)}
    finally:
        sharing.close()
    assert len(numbers) == 3


def test_large_result_needs_room(monkeypatch):
    """Dask stops a worker that uses too much memory, with all its tables. So a large result
    isn't read without room for it, and its files go."""
    monkeypatch.setattr(forked, "SMALL_RESULT", 1000)
    asked, free = [], 10**9
    parts = ForkedParts(work, make_room=lambda needed: asked.append(needed) or free)
    parts.start()
    try:
        assert len(parts.run("a", ("arrays", None))["table"]) == len(TABLE)
        free = 10**6
        with pytest.raises(ResultTooLarge) as refused:
            parts.run("b", ("arrays", None))
        assert not os.listdir(parts.folder)
    finally:
        parts.close()
    assert asked[0] == asked[1] == refused.value.needed > 2 * TABLE.nbytes


def test_random_numbers_that_another_thread_uses():
    """A child starts with random numbers of its own. It must not wait for a thread of the
    worker that used NumPy's at the moment of the fork: the child doesn't have that thread."""
    lock = np.random.mtrand._rand._bit_generator.lock
    held = threading.Event()

    def use():
        with lock:
            held.set()
            time.sleep(1)

    thread = threading.Thread(target=use)
    thread.start()
    held.wait()
    parts = ForkedParts(work)
    parts.start()
    give_up = time.monotonic() + 20
    try:
        assert 0 <= parts.run("a", ("random", None), lambda: time.monotonic() > give_up) < 1
    finally:
        parts.close()
        thread.join()


def test_memory_of_other_jobs(parts):
    """What a job counts for its processes, or what they use if that is more."""
    other = ForkedParts(work)
    assert forked.others_memory(parts) == 0 < forked.others_memory(None)
    other.start()
    try:
        assert 0 < forked.others_memory(parts) < 10**9
        other.counted = 10**12
        assert forked.others_memory(parts) == 10**12 and forked.others_memory(other) < 10**9
    finally:
        other.close()
    assert forked.others_memory(parts) == 0


def _in_thread(parts, name, errors):
    def wait():
        try:
            parts.run(name, ("sleep", 60))
        except PartStopped as exc:
            errors.append(exc)

    thread = threading.Thread(target=wait)
    thread.start()
    time.sleep(0.5)
    return thread


def test_forgotten_memory_is_free():
    """What the worker lets go of is free if the zygote forgot it when it started."""
    size = 64 * 2**20
    freed = []
    for forgets in (False, True):
        tables = {"large": np.ones(size // 8)}
        parts = ForkedParts(work, forget=tables.clear if forgets else None)
        parts.start()
        try:
            parts.run("one", ("sum", 10))  # it has started
            before = parts.memory()
            tables.clear()
            freed.append(size - (parts.memory() - before))
        finally:
            parts.close()
    assert freed[0] < size // 4 and freed[1] > size * 3 // 4


def test_stop_and_close(parts):
    stop = threading.Event()
    started = time.monotonic()
    threading.Timer(0.5, stop.set).start()
    with pytest.raises(PartStopped):  # as for a cancelled job
        parts.run("a", ("sleep", 60), should_stop=stop.is_set)
    assert time.monotonic() - started < 10
    errors = []
    thread = _in_thread(parts, "b", errors)
    assert parts.memory("b") > 0 and parts.memory() >= parts.memory("b")
    parts.stop("b")  # as when the processes use too much memory
    thread.join(10)
    assert len(errors) == 1 and not thread.is_alive()
    thread = _in_thread(parts, "c", errors)
    zygote = parts.zygote
    parts.close()
    thread.join(10)
    assert len(errors) == 2 and not thread.is_alive()
    with pytest.raises(ProcessLookupError):
        os.kill(zygote, 0)


def test_openmp_in_a_child():
    """A child computes with several OpenMP threads, also when the thread that starts
    the parts did so before: a copy of that thread would wait for its pool's threads."""
    expected = work(("openmp", None))
    parts = ForkedParts(work)
    parts.start()
    give_up = time.monotonic() + 30
    try:
        got = parts.run("a", ("openmp", None), lambda: time.monotonic() > give_up)
    finally:
        parts.close()
    assert got == pytest.approx(expected)
