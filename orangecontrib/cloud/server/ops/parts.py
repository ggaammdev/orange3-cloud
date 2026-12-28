"""The parts of an ``evaluate``, ``validate`` or ``permute`` job, run side by side in the job
worker, and those of a ``fit`` job of Stacking (:mod:`.learn`).

A part is one learner on one fold (or on the test data), and every part is
its own Dask task: the job's task secedes from the worker's thread pool
(``worker_client``) and submits the parts to the same worker, which holds
the table. The parts read the table and the splits from this process
(:data:`RUNS`), so nothing is copied between processes.

**Processes.** On Linux, so on every machine, the parts run in processes forked
from the worker (:mod:`..forked`), which share its memory copy-on-write. So
learners that hold Python's lock, such as Orange's own tree, compute side by
side too, and all parts end at once when the job is cancelled, also inside of
scikit-learn, which takes no notice of it. Elsewhere, for tests, they run in
the worker's threads, and those that run go on to their end.

**Memory.** A part starts only while the memory counted for the running
parts and the new one fits in the budget: 0.9 × the worker's memory limit,
less what the worker uses when the parts start, and at most what the machine
has available then. The processes of other jobs that run now have their share of it
(:func:`..forked.others_memory`), so two jobs don't both plan with all of it, and
so do the predictions that the parts give the worker (:attr:`Run.result_bytes`).
One part of each job always runs.

Derived tables (:mod:`..room`) go for the predictions and for the first part, if they must.
More of them go only if one more part can really run then: when it is known what it and those
that run need, because a part of each of their learners is done, and the tables that may go
free enough for it (:meth:`_PartRunner._after_making_room`). Otherwise they would be gone for
nothing, and to make them again can take many minutes. They also go, as many as it takes,
while a part that runs alone uses more than the budget.

Each process's own memory (USS) is sampled while it runs. A learner's parts
count with :data:`MIN_PART_MEMORY_FACTOR` × the tables until one of them uses
more, then with the most that one used, plus :data:`MEMORY_MARGIN` (learners that are
:attr:`Run.alike` count with the most that any of them used). When the
processes together use more than the budget, the part started last is stopped
and runs again later. No more processes run at a time than were left, until
:data:`PAUSE_SECONDS` have passed, and twice as long after each further stop: what
the parts need is known better by then, and as many start as fit. A part that the
system's OOM killer stops runs again too, but then no more run at a time to the job's end;
if it ran alone, the job fails with ``out_of_memory``. In threads, the
parts always count with that floor.

**Cores.** Each part's learner gets ``threads // parallel`` cores (``n_jobs``
of scikit-learn learners whose default is one core or all cores, also of those
that it trains inside, as Stacking does), and BLAS and OpenMP are limited the same
way, so the parts don't oversubscribe the CPUs. ``parallel`` is how many parts like it
fit into the memory, as far as is known when it starts: once a part used so much that
they run one at a time, each of the next has all cores.

:class:`RecipeParts` runs other work in such processes too: Cloud Impute's models, and
what :func:`.parallel.in_processes` does.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.pickles import loads
from orangecontrib.cloud.server import forked
from orangecontrib.cloud.server.forked import (
    ForkedParts,
    PartCrashed,
    PartFailed,
    PartKilled,
    PartStopped,
)
from orangecontrib.cloud.server.ops.learners import limit_cores
from orangecontrib.cloud.server.ops.learners import train as train_model
from orangecontrib.cloud.server.resources import LIMIT_SHARE, memory_limit, rss, worker_threads
from orangecontrib.cloud.server.room import drop_idle, idle_tables, make_room
from orangecontrib.cloud.server.worker import (
    JobContext,
    OperationError,
    current_worker,
    worker_store,
)

__all__ = [
    "MIN_PART_MEMORY_FACTOR",
    "Part",
    "RecipeParts",
    "Run",
    "Schedule",
    "free_memory",
    "parallel_plan",
    "run_parts",
]


#: Least memory counted for one part, in multiples of the tables' memory
#: (the copied training and test rows), whatever the measurement says.
MIN_PART_MEMORY_FACTOR = 2

#: Memory counted for a part: the measured memory plus this share.
MEMORY_MARGIN = 0.1

#: The forked processes' memory is sampled this often (seconds).
SAMPLE_SECONDS = 1.0

#: After a part was stopped for memory, no more run at a time for so long, and twice as long after
#: each further one.
PAUSE_SECONDS = 20.0

#: Outcomes of :func:`run_part`: done; the job is gone (cancelled); stopped
#: to run again later; killed by the system's OOM killer.
DONE, GONE, AGAIN, KILLED = "done", "gone", "again", "killed"

RESULTS_TOO_LARGE = (
    "The predictions need about {needed:.1f} GB of memory, but the machine has {free:.1f} GB free. "
    "Use fewer learners or fewer rows, or choose a larger machine size in Cloud settings."
)

Key = tuple[int, int]  # (fold, learner)

#: Held while a job starts parts, so that no other job counts on the same memory.
_PLANNING = threading.Lock()


def _all_processes_memory() -> int:
    """What the worker leaves to the processes of all jobs, those that run too."""
    from orangecontrib.cloud.server.app import machine_memory

    room = LIMIT_SHARE * memory_limit() - rss()
    return int(min(room, machine_memory()[1] + forked.used_memory()))


def free_memory() -> int:
    """The memory for the processes of a job that starts now."""
    return max(0, _all_processes_memory() - forked.others_memory(None))


def _least_memory(min_part_bytes: int) -> int:
    """What is counted for a part that nothing is known about."""
    return int((1 + MEMORY_MARGIN) * min_part_bytes)


def parallel_plan(n_parts: int, threads: int, part_bytes: int, free_bytes: int) -> tuple[int, int]:
    """How many parts run at a time, and how many cores each part's learner
    gets: ``(parallel, threads_per_part)``."""
    parallel = max(1, min(n_parts, threads))
    if part_bytes > 0:
        parallel = max(1, min(parallel, free_bytes // part_bytes))
    return parallel, max(1, threads // parallel)


# --------------------------------------------------------------------------
# One part


@dataclass
class Part:
    """The predictions of one learner on one fold."""

    fold: int
    learner: int
    n_rows: int
    failed: str | None = None
    predicted: Any = None
    probabilities: Any = None
    train_time: float = 0.0
    test_time: float = 0.0


@dataclass
class Run:
    """What the parts of one job share in this process. A subclass can give the parts other
    tables (:meth:`tables`), and use up each part when it is done (:meth:`part_done`)."""

    data: Any
    test_data: Any
    indices: list[tuple[Any, Any]] | None  # (train, test) per fold; None: test data
    learners: list[bytes]  # pickles: every part unpickles its own copy
    names: list[str]
    #: Where the parts run (set by run_parts); None: in threads.
    forked: ForkedParts | None = None
    parts: dict[Key, Part] = field(default_factory=dict)
    #: The share of the job's progress that all parts take together.
    progress: float = 0.98
    #: Whether the learners are so alike that a part of one needs about as much memory as a
    #: part of another.
    alike: bool = False
    #: What the worker needs for the parts' predictions while parts run, and besides them for
    #: what it does when all are done.
    result_bytes: int = 0
    later_bytes: int = 0

    def tables(self, fold: int, learner_i: int) -> tuple[Any, Any]:
        """The tables that a part trains on and predicts. Called where the part runs."""
        if self.indices is None:
            return self.data, self.test_data
        train_i, test_i = self.indices[fold]
        return self.data[train_i], self.data[test_i]

    def fold_name(self, fold: int) -> str:
        """What the job's status calls the fold."""
        return f"fold {fold + 1}" if self.indices is not None else "test data"

    def part_done(self, key: Key) -> None:
        """Called in the job's thread when the part ``key`` is in :attr:`parts`. It may raise
        an error, which ends the job."""


#: The parts of running jobs by job ID (each part looks them up here).
RUNS: dict[str, Run] = {}
RUNS_LOCK = threading.Lock()


def _part_name(key: Key) -> str:
    return f"{key[0]}-{key[1]}"


def run_part(job_id: str, fold: int, learner_i: int, n_jobs: int) -> str:
    """Train learner ``learner_i`` on fold ``fold``'s training rows with
    ``n_jobs`` cores and predict its test rows (as Orange's ``Validation``),
    in this thread or in a forked process. A Dask task; returns
    :data:`DONE`, :data:`GONE`, :data:`AGAIN` or :data:`KILLED`."""
    with RUNS_LOCK:
        run = RUNS.get(job_id)
    cancelled = worker_store().cancelled
    if run is None or job_id in cancelled:
        return GONE
    args = (fold, learner_i, n_jobs)
    if run.forked is not None:
        try:
            name = _part_name((fold, learner_i))
            part = run.forked.run(name, args, lambda: job_id in cancelled)
        except PartStopped:
            return GONE if job_id in cancelled else AGAIN
        except PartKilled:
            return KILLED
    else:
        part = _fit_with_cores(run, args)
    with RUNS_LOCK:
        run.parts[(fold, learner_i)] = part
    return DONE


def _start_processes(
    work: Callable[[Any], Any],
    shared: Sequence[Any] = (),
    make_room: Callable[[int], int] | None = None,
) -> ForkedParts:
    """Started :class:`~..forked.ForkedParts`, which let go of the idle derived tables: when
    the worker drops one, its memory is free."""
    _trim_memory()  # so that the zygote doesn't keep freed memory
    store = worker_store()
    idle = idle_tables(store)

    def forget() -> None:
        for table_id in idle:
            store.tables.pop(table_id, None)

    parts = ForkedParts(work, shared, make_room, forget)
    parts.start()
    parts.holds = set(store.derived_from) - set(idle)
    return parts


class RecipeParts:
    """Runs ``work(i)`` for the parts of a recipe in processes of their own, each with
    ``n_jobs`` cores, which end at once when the job is cancelled. Only on Linux and in
    a Dask worker: elsewhere :meth:`available` is false. What the results share with the
    objects ``shared`` of this process isn't copied. Other jobs count ``part_bytes`` of
    memory for each part that runs, or what it uses if that is more."""

    def __init__(
        self,
        ctx: JobContext,
        n_jobs: int,
        work: Callable[[int], Any],
        shared: Sequence[Any] = (),
        part_bytes: int = 0,
    ):
        self.ctx = ctx
        self.part_bytes = part_bytes
        #: Which Dask worker this is: the threads that call :meth:`run` don't know it.
        self._context = contextvars.copy_context()
        self.forked = _start_processes(
            functools.partial(_with_cores, work, n_jobs), shared, self._make_room
        )

    def _make_room(self, needed: int) -> int:
        return self._context.copy().run(make_room, self.ctx, needed)

    def _count(self, part_bytes: int) -> None:
        with _PLANNING:
            self.forked.counted += part_bytes

    @staticmethod
    def available() -> bool:
        """Whether parts can run in processes here."""
        return current_worker() is not None and forked.available()

    def run(self, i: int) -> Any:
        """``work(i)`` in a process. Called from several threads."""
        self._count(self.part_bytes)
        try:
            return self.forked.run(str(i), i, lambda: self.ctx.cancelled)
        except PartStopped:
            self.ctx.check_cancelled()  # raises JobCancelled
            raise
        except PartCrashed as exc:
            raise OperationError(ErrorCode.WORKER_CRASHED, str(exc)) from exc
        except PartFailed as exc:
            error = OperationError(ErrorCode.JOB_FAILED, str(exc))
            raise error from RuntimeError(exc.details)
        finally:
            self._count(-self.part_bytes)

    def close(self) -> None:
        """Stop the parts that still run."""
        self.forked.close()


def _with_cores(work: Callable[[Any], Any], n_jobs: int, args: Any) -> Any:
    """``work(args)`` with ``n_jobs`` threads for BLAS and OpenMP."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=n_jobs):
        return work(args)


def _fit_with_cores(run: Run, args: tuple[int, int, int]) -> Part:
    """:func:`_fit_predict` with the cores in ``args``."""
    return _with_cores(lambda part: _fit_predict(run, *part), args[2], args)


def _trim_memory() -> None:
    """Give memory freed by the part back to the system (Linux). glibc keeps
    a heap per thread and would otherwise keep each thread's peak, so a
    learner that needs a lot of memory would, part by part, in thread after
    thread, use up the machine's memory."""
    global _malloc_trim
    if _malloc_trim is None:
        try:
            import ctypes

            _malloc_trim = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):
            _malloc_trim = False
    if _malloc_trim:
        _malloc_trim(0)


_malloc_trim: Any = None


def _fit_predict(run: Run, fold: int, learner_i: int, n_jobs: int) -> Part:
    train, test = run.tables(fold, learner_i)
    part = Part(fold, learner_i, len(test))
    learner = loads(run.learners[learner_i])
    try:
        if not train or not test:
            raise RuntimeError("Test fold is empty")
        limit_cores(learner, train, n_jobs)
        started = time.perf_counter()
        model = train_model(learner, train)
        part.train_time = time.perf_counter() - started
        started = time.perf_counter()
        class_var = train.domain.class_var
        if class_var is not None and class_var.is_discrete:
            part.predicted, part.probabilities = model(test, model.ValueProbs)
        else:
            part.predicted = model(test, model.Value)
        part.test_time = time.perf_counter() - started
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - job runner: reported as the learner's error
        part.failed = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return part


# --------------------------------------------------------------------------
# All parts


@dataclass
class Schedule:
    """How the parts ran: values of the job's result."""

    parallel: int = 1  #: most parts that ran at a time
    threads_per_part: int = 1  #: most cores that a part had
    part_memory: dict[int, int] = field(default_factory=dict)  #: by learner
    run_again: int = 0  #: parts stopped for memory that ran again


def run_parts(
    ctx: JobContext,
    run: Run,
    keys: list[Key],
    min_part_bytes: int,
    max_parallel: int | None = None,
) -> Schedule:
    """Run the parts as Dask tasks in this worker, at most ``max_parallel``
    at a time, with progress after each (one after another in this thread
    when not in a Dask worker: tests). See the module's documentation."""
    needed = run.result_bytes + run.later_bytes
    if needed > (free := make_room(ctx, needed)):
        message = RESULTS_TOO_LARGE.format(needed=needed / 1e9, free=free / 1e9)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    runner = _PartRunner(ctx, run, keys, max_parallel)
    with RUNS_LOCK:
        RUNS[ctx.job_id] = run
    try:
        if current_worker() is None:
            runner.run_here()
        else:
            _run_in_worker(ctx, runner, min_part_bytes)
    finally:
        with RUNS_LOCK:
            RUNS.pop(ctx.job_id, None)
    return runner.schedule


def _run_in_worker(ctx: JobContext, runner: _PartRunner, min_part_bytes: int) -> None:
    from distributed import worker_client

    run = runner.run
    # The rest goes when it is known what the parts need. Now, so that no process has it.
    make_room(ctx, run.result_bytes + _least_memory(min_part_bytes))
    if forked.available():
        run.forked = _start_processes(functools.partial(_fit_with_cores, run))
    try:
        with worker_client() as client:
            runner.client = client
            try:
                runner.run_side_by_side(min_part_bytes)
            finally:
                if runner.running:
                    client.cancel(list(runner.running))
    finally:
        if run.forked is not None:
            run.forked.close()  # also stops parts still running


class _PartRunner:
    """The state of :func:`run_parts`: parts to do, running and done."""

    def __init__(self, ctx: JobContext, run: Run, keys: list[Key], max_parallel: int | None):
        self.ctx, self.run = ctx, run
        self.total = len(keys)
        self.done = 0
        self.todo = list(keys)
        self.threads = worker_threads()
        #: Most parts at a time, and as many as may run now: fewer after one ran out of memory.
        self.limit = self.most = min(self.threads, max_parallel or self.threads)
        #: When more than :attr:`limit` may run, and how long that takes after the next stop.
        self.more_at, self.pause = 0.0, PAUSE_SECONDS
        self.schedule = Schedule()
        self.running: dict[Any, Key] = {}
        self.started: dict[Key, float] = {}
        self.cores: dict[Key, int] = {}  #: of each part that was started
        self.sampled = 0.0
        self.measured: set[Key] = set()  #: parts whose memory was sampled
        self.known: set[int] = set()  #: learners with such a part that is done
        self.free = 0  #: for the processes of all jobs, when the parts start
        self.client: Any = None  #: the worker's Dask client

    def report(self, key: Key) -> None:
        """Progress after the part ``key`` (fold, learner) is done."""
        self.done += 1
        fold, learner_i = key
        self.ctx.progress(
            self.run.progress * self.done / self.total,
            f"{self.done} of {self.total} done "
            f"({self.run.names[learner_i]}, {self.run.fold_name(fold)})",
        )
        self.run.part_done(key)

    def run_here(self) -> None:
        """Run the parts one after another in this thread (tests)."""
        self.schedule.threads_per_part = self.threads
        for key in self.todo:
            self.ctx.check_cancelled()
            run_part(self.ctx.job_id, *key, self.threads)
            self.report(key)

    def submit(self, key: Key, n_jobs: int) -> None:
        """Start the part ``key`` as a Dask task with ``n_jobs`` cores."""
        self.todo.remove(key)
        job_id = self.ctx.job_id
        future = self.client.submit(
            run_part,
            job_id,
            *key,
            n_jobs,
            key=f"evaluate-{job_id}-{key[0]}-{key[1]}-{time.monotonic_ns()}",
            pure=False,
        )
        self.running[future] = key
        self.started[key] = time.monotonic()
        self.cores[key] = n_jobs
        self.schedule.threads_per_part = max(self.schedule.threads_per_part, n_jobs)

    def collect(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for running parts and handle the
        finished ones: done, or back to the parts to do."""
        from distributed import wait

        try:
            finished = wait(list(self.running), timeout=timeout, return_when="FIRST_COMPLETED").done
        except (TimeoutError, asyncio.TimeoutError):  # different before Python 3.11
            finished = set()
        self.ctx.check_cancelled()
        for future in finished:
            key = self.running.pop(future)
            if self._outcome(future) == AGAIN:
                self.todo.insert(0, key)
                self.schedule.run_again += 1
            else:
                if key in self.measured:
                    self.known |= set(self.schedule.part_memory) if self.run.alike else {key[1]}
                self.report(key)

    def _outcome(self, future: Any) -> str:
        try:
            outcome = future.result()  # raises the part's exception (e.g. MemoryError)
        except PartCrashed as exc:
            raise OperationError(ErrorCode.WORKER_CRASHED, str(exc)) from exc
        if outcome == KILLED:  # by the OOM killer: again, with fewer processes
            if self.limit <= 1:
                raise MemoryError("A part ran out of memory on its own.")
            self.limit, self.more_at = max(1, len(self.running)), math.inf
            return AGAIN
        return outcome

    def run_side_by_side(self, min_part_bytes: int) -> None:
        """Run the parts, as many at a time as cores and memory allow."""
        schedule, todo = self.schedule, self.todo
        floor = _least_memory(min_part_bytes)
        schedule.part_memory = {learner_i: floor for _, learner_i in todo}
        self.free = _all_processes_memory() - self.run.result_bytes
        if self.run.forked is not None:
            self.free -= self.run.forked.memory()  # the zygote's
        while self.todo or self.running:
            with _PLANNING:
                while (key := self._startable() or self._after_making_room()) is not None:
                    self.submit(key, self._cores_for(key, self._budget()))
                self._count_running()
            schedule.parallel = max(schedule.parallel, len(self.running))
            self.collect(0.5)
            self._watch_processes()

    def _budget(self) -> int:
        """The memory for this job's parts: other jobs' processes have theirs."""
        return self.free - forked.others_memory(self.run.forked)

    def _counted(self) -> int:
        """The memory counted for the parts that run."""
        return sum(self.schedule.part_memory[learner_i] for _, learner_i in self.running.values())

    def _count_running(self) -> None:
        """Say to other jobs how much memory is counted."""
        if self.run.forked is not None:
            self.run.forked.counted = self._counted()

    def _startable(self) -> Key | None:
        """The next part that may start now, if any."""
        if not self.todo or len(self.running) >= self.most:
            return None
        if len(self.running) >= self.limit and time.monotonic() < self.more_at:
            return None
        budget = self._budget()
        for key in self.todo:
            if not self.running or self._shortage(key, budget) <= 0:
                self.limit = max(self.limit, len(self.running) + 1)
                return key
        return None

    def _shortage(self, key: Key, budget: int) -> int:
        """How much memory is missing for the part ``key`` besides those that run."""
        return self._counted() + self.schedule.part_memory[key[1]] - budget

    def _after_making_room(self) -> Key | None:
        """The part that may start because derived tables went for it: the one that needs the
        least, of the learners whose parts' memory is known. ``None`` if too few may go (then
        none goes), or if a part runs that may still need more."""
        if self.run.forked is None or len(self.running) >= self.most:
            return None
        known = [key for key in self.todo if key[1] in self.known]
        if not known or any(learner_i not in self.known for _, learner_i in self.running.values()):
            return None
        key = min(known, key=lambda key: self.schedule.part_memory[key[1]])
        shortage = self._shortage(key, self._budget())
        if shortage <= 0:  # fewer run at a time since they used more than there is
            return None
        # A little less is enough: what is counted for a part has this margin.
        if self._drop_tables(shortage) < (1 - MEMORY_MARGIN) * shortage:
            return None
        self.limit = max(self.limit, len(self.running) + 1)
        return key

    def _drop_tables(self, needed: int, partly: bool = False) -> int:
        """Drop derived tables for the parts (:func:`~..room.drop_idle`). Returns how much
        more memory the parts have then."""
        before = _all_processes_memory()
        if not drop_idle(self.ctx, needed, forked.held_tables(), partly):
            return 0
        _trim_memory()
        freed = max(0, _all_processes_memory() - before)
        self.free += freed
        return freed

    def _cores_for(self, key: Key, budget: float) -> int:
        """The cores for the part ``key``, which starts now: its share if as many parts like
        it run at a time as the memory allows, but no more than the running ones leave."""
        possible = min(self.limit, len(self.todo) + len(self.running))
        part_bytes = self.schedule.part_memory[key[1]]
        _, cores = parallel_plan(possible, self.threads, part_bytes, int(max(budget, 0)))
        taken = sum(self.cores[k] for k in self.running.values())
        return max(1, min(cores, self.threads - taken))

    def _watch_processes(self) -> None:
        """Sample the processes' memory: raise their learners' estimates, and
        stop the part started last if they use more than the budget. If only one
        runs, derived tables go instead."""
        running = list(self.running.values())
        now = time.monotonic()
        if self.run.forked is None or not running or now - self.sampled < SAMPLE_SECONDS:
            return
        self.sampled = now
        part_memory = self.schedule.part_memory
        used = {key: self.run.forked.memory(_part_name(key)) for key in running}
        self.measured |= {key for key, uss in used.items() if uss}
        for (_, learner_i), uss in used.items():
            for i in part_memory if self.run.alike else (learner_i,):
                part_memory[i] = max(part_memory[i], int((1 + MEMORY_MARGIN) * uss))
        shortage = sum(used.values()) - self._budget()
        if shortage <= 0:
            return
        if len(running) > 1:
            last = max(running, key=self.started.__getitem__)
            self.run.forked.stop(_part_name(last))
            self.limit = len(running) - 1
            self.more_at = max(self.more_at, now + self.pause)
            self.pause *= 2
        else:
            self._drop_tables(shortage, partly=True)
