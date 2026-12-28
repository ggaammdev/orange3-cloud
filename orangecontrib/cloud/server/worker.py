"""The worker side of jobs: operations, their context and the store.

Tables and stored objects (models, distance matrices, ...) live in the job
worker's memory, in :class:`WorkerStore`; :mod:`.jobs` has the server side.

Writing an operation
--------------------
::

    @operation("fit")
    def fit(ctx: JobContext):
        data = ctx.table("data")              # a table from the job's inputs
        learner = ctx.parts["learner"]         # an unpickled part
        ctx.progress(0.1, "Training")
        ctx.check_cancelled()
        model = learner(data)
        ctx.add_object("model", model, ObjectKind.MODEL)
        return {"rows": len(data)}             # small JSON values

Operations run in a worker thread. They report progress with
:meth:`JobContext.progress`, call :meth:`JobContext.check_cancelled` now and
then, and raise :class:`OperationError` to fail with a specific error code.
Any other exception fails the job with ``job_failed`` and the traceback;
``MemoryError`` fails it with ``out_of_memory``.

A job's ``runtime_seconds`` (its time and cost in the add-on) leaves out the
time an operation spends in :meth:`JobContext.waiting`, waiting for another
job, whose own runtime already counts that time.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import traceback
import uuid
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from orangecontrib.cloud.protocol.errors import OUT_OF_MEMORY_MESSAGE, ErrorCode, ErrorResponse
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectInfo, ObjectKind
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dump, loads, qualified_class_name
from orangecontrib.cloud.protocol.recipes import split  # noqa: F401 - see below
from orangecontrib.cloud.protocol.tables import TableFormat, TableInfo

# Registers the stand-ins for the classes of Feature Constructor, Preprocess and CN2 Rule
# Induction (and split those for Split's), which need Qt, before the worker unpickles any part.
from orangecontrib.cloud.server import expressions, preprocessors, rules  # noqa: F401
from orangecontrib.cloud.server.blas_threads import all_threads_afterwards

__all__ = [
    "EVENT_TOPIC",
    "JobCancelled",
    "JobContext",
    "LoadedFrom",
    "Operation",
    "OperationError",
    "OPERATIONS",
    "Outputs",
    "WorkerStore",
    "current_worker",
    "import_orange",
    "operation",
    "pickled_size",
    "worker_store",
]

#: Dask event topic for job events (started, progress) sent by the worker.
EVENT_TOPIC = "orange3-cloud-job"
#: Finished jobs whose outputs the worker still knows: a late cancel arrives at once.
FINISHED_JOBS = 1000


def utc_now() -> datetime:
    """The current time, in UTC."""
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """A new ID for a job, table or object, such as ``t-0123456789ab``."""
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------
# Operation registry
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Operation:
    """A registered job kind and the function that runs it."""

    kind: str
    func: Callable[[JobContext], dict[str, Any] | None]
    #: May be started with ``POST /v1/jobs``; other kinds only by other
    #: endpoints (e.g. ``load_table`` by ``POST /v1/tables``).
    public: bool = True
    #: Only available when ``ServerConfig.debug_operations`` is set (tests).
    debug: bool = False


#: Registered operations by kind.
OPERATIONS: dict[str, Operation] = {}


def operation(
    kind: str | JobKind, *, public: bool = True, debug: bool = False
) -> Callable[[Callable], Callable]:
    """Register ``func(ctx: JobContext) -> dict | None`` as job kind ``kind``.

    The function's return value becomes the job result's ``values`` and must
    be JSON. The function must be importable by name (defined at module
    level), because the worker process imports it.
    """
    kind = str(getattr(kind, "value", kind))

    def decorator(func):
        old = OPERATIONS.get(kind)
        if old is not None and (old.func.__module__, old.func.__qualname__) != (
            func.__module__,
            func.__qualname__,
        ):
            raise ValueError(f"operation {kind!r} is already registered")
        OPERATIONS[kind] = Operation(kind, func, public=public, debug=debug)
        return func

    return decorator


# --------------------------------------------------------------------------
# Worker side: store, context, runner
# --------------------------------------------------------------------------


class JobCancelled(Exception):
    """Raised by :meth:`JobContext.check_cancelled` when the job is cancelled."""


class Outputs(NamedTuple):
    """What a job made: IDs of tables and objects, and files."""

    tables: list[str]
    objects: list[str]
    files: list[Path]


class OperationError(Exception):
    """Raise in an operation to fail the job with a specific error code."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class WorkerStore:
    """Tables and objects held in the worker process's memory.

    There is one per process (:func:`worker_store`). Operations reach it as
    ``ctx.store``; the server reaches it with :meth:`JobManager.run_on_worker`.

    It also knows which tables are in use and when each was last used, because
    derived tables are dropped when work needs their memory (:mod:`.room`). So
    read a table with :meth:`reading`, or as a job's input.
    """

    def __init__(self):
        self.tables: dict[str, Any] = {}
        self.objects: dict[str, Any] = {}
        #: IDs of jobs cancelled while they run.
        self.cancelled: set[str] = set()
        #: Derived tables: table ID -> the IDs of the tables that it was made
        #: from, first the one that its steps start from.
        self.derived_from: dict[str, tuple[str, ...]] = {}
        #: The derived tables that wouldn't be the same if they were made again.
        self.unrepeatable: set[str] = set()
        #: What the latest finished jobs made, until it is sure that nobody cancels
        #: them: a cancel can arrive when the job has just finished here.
        self.finished: dict[str, Outputs] = {}
        #: Tables that are the result of another job than the one that made them.
        self.claimed: set[str] = set()
        #: When each table was last used (``time.monotonic()``).
        self.last_used: dict[str, float] = {}
        #: Tables that must stay: a job's ID (queued jobs too) or a request ->
        #: the IDs it uses.
        self.in_use: dict[Any, set[str]] = {}
        #: Guards the tables' use, so none goes just as something starts to use it.
        self.lock = threading.RLock()

    def hold(self, user: Any, ids: Iterable[str]) -> list[str]:
        """Keep the tables for ``user`` until :meth:`let_go`. Returns the IDs
        that no table or object has; then it holds nothing more."""
        with self.lock:
            missing = [i for i in ids if i not in self.tables and i not in self.objects]
            if not missing:
                self.in_use.setdefault(user, set()).update(ids)
            return missing

    def let_go(self, user: Any) -> None:
        """``user`` no longer uses the tables it held."""
        with self.lock:
            for table_id in self.in_use.pop(user, ()):
                self.touch(table_id)

    def touch(self, table_id: str) -> None:
        """The table was used now, and so were the derived tables it was made
        from: whoever asks for it again starts from them."""
        now = time.monotonic()
        with self.lock:
            following = [table_id]
            while following:
                table_id = following.pop()
                if table_id in self.tables and self.last_used.get(table_id) != now:
                    self.last_used[table_id] = now
                    following += self.derived_from.get(table_id, ())

    def claim(self, table_id: str) -> bool:
        """The table is now also another job's result, so it stays if the job that made
        it fails. False if there is none."""
        with self.lock:
            if table_id in self.tables:
                self.claimed.add(table_id)
                self.touch(table_id)
            return table_id in self.tables

    def finish(self, job_id: str, outputs: Outputs) -> bool:
        """The job made ``outputs``. False if it was cancelled: then nobody gets them."""
        with self.lock:
            if job_id in self.cancelled:
                return False
            self.finished[job_id] = outputs
            while len(self.finished) > FINISHED_JOBS:
                del self.finished[next(iter(self.finished))]
            return True

    def cancel(self, job_id: str) -> None:
        """Stop the job at its next check, or if it has just finished, discard what it
        made. The server cancels no job whose result it has."""
        with self.lock:
            outputs = self.finished.pop(job_id, None)
            if outputs is None:
                self.cancelled.add(job_id)
            else:
                self.discard(outputs)

    def discard(self, outputs: Outputs) -> None:
        """Remove what a job made, but for tables that others use or have as results."""
        with self.lock:
            others = self.claimed.union(*self.in_use.values())
            for table_id in outputs.tables:
                if table_id not in others:
                    self.remove_table(table_id)
            for object_id in outputs.objects:
                self.objects.pop(object_id, None)
        for path in outputs.files:
            path.unlink(missing_ok=True)

    def droppable(self) -> list[str]:
        """The derived tables that may be dropped, oldest first: the add-on can
        have them made again, the same, and nothing is using them."""
        with self.lock:
            stay = set().union(*self.in_use.values())
            for table_id in self.unrepeatable:
                # It is found again by its steps and the table that they start
                # from, so that one stays too, and the one before it.
                following: str | None = table_id
                while following in self.derived_from:
                    stay.add(following)
                    following = self.derived_from[following][0]
            return [i for i in self.derived_from if i in self.tables and i not in stay]

    @contextmanager
    def reading(self, table_id: str) -> Iterator[Any]:
        """The table (``None`` if there is none), kept while the block runs."""
        reader = object()
        self.hold(reader, [table_id])
        try:
            yield self.tables.get(table_id)
        finally:
            self.let_go(reader)

    def remove_table(self, table_id: str) -> bool:
        """Drop a table; False if there was none."""
        with self.lock:
            self.derived_from.pop(table_id, None)
            self.unrepeatable.discard(table_id)
            self.claimed.discard(table_id)
            self.last_used.pop(table_id, None)
            return self.tables.pop(table_id, _MISSING) is not _MISSING


_MISSING = object()


_store: WorkerStore | None = None
_store_lock = threading.Lock()


def worker_store() -> WorkerStore:
    """The :class:`WorkerStore` of this process."""
    global _store
    with _store_lock:
        if _store is None:
            _store = WorkerStore()
        return _store


class _CountingWriter:
    def __init__(self):
        self.size = 0

    def write(self, data) -> int:
        n = memoryview(data).nbytes
        self.size += n
        return n


def pickled_size(obj: Any) -> int:
    """Size of ``obj``'s pickle, without holding the pickle in memory."""
    writer = _CountingWriter()
    dump(obj, writer)
    return writer.size


def current_worker() -> Any:
    """The Dask worker running this code, or ``None`` outside a worker."""
    try:
        from distributed import get_worker

        return get_worker()
    except (ImportError, ValueError):
        return None


def _emit(msg: dict[str, Any]) -> None:
    """Send a job event to the server; does nothing outside a Dask worker."""
    worker = current_worker()
    if worker is not None:
        worker.log_event(EVENT_TOPIC, msg)


@dataclass(frozen=True)
class LoadedFrom:
    """Where a table loaded from a file came from (for its :class:`TableInfo`)."""

    source: str  #: the file, as the user gave it
    format: TableFormat | None  #: ``None``: a table file (``protocol/table_file.py``)
    peak_memory_bytes: int | None = None  #: memory the load needed on top of the table


class JobContext:
    """What an operation gets: its inputs, options and ways to report back."""

    #: Smallest time between two progress events with the same status text.
    PROGRESS_INTERVAL = 0.1

    def __init__(
        self,
        job_id: str,
        kind: str,
        inputs: dict[str, str | list[str]],
        params: dict[str, Any],
        parts: dict[str, Any],
        store: WorkerStore,
    ):
        self.job_id = job_id
        self.kind = kind
        #: References from the request: names -> table/object IDs.
        self.inputs = inputs
        #: The operation's options (JSON).
        self.params = params
        #: Unpickled parts of the request, by name.
        self.parts = parts
        #: Tables and objects in this worker.
        self.store = store
        #: Outputs added with :meth:`add_table` and :meth:`add_object`.
        self.tables: dict[str, TableInfo] = {}
        self.objects: dict[str, ObjectInfo] = {}
        #: Files that the operation wrote for a later request (``downloads.new_file``
        #: adds them): they go if nobody gets the result.
        self.files: list[Path] = []
        #: Seconds spent in :meth:`waiting`, left out of the job's runtime.
        self.waited_seconds = 0.0
        self._last_progress = (0.0, None)
        self._last_sent = 0.0

    # Progress and cancel

    def progress(self, fraction: float, status: str | None = None) -> None:
        """Report progress (0 to 1) and, optionally, a short status text."""
        fraction = min(1.0, max(0.0, float(fraction)))
        now = time.monotonic()
        if status == self._last_progress[1] and now - self._last_sent < self.PROGRESS_INTERVAL:
            self._last_progress = (fraction, status)
            return
        self._last_progress = (fraction, status)
        self._last_sent = now
        msg: dict[str, Any] = {"job": self.job_id, "progress": fraction}
        if status is not None:
            msg["status"] = status
        _emit(msg)

    def found(self, values: dict[str, Any]) -> None:
        """Report what is known of the job's values before its end: all that it has found so
        far (JSON values)."""
        _emit({"job": self.job_id, "values": json.dumps(values)})  # Dask would change lists

    @property
    def cancelled(self) -> bool:
        """True once the job was cancelled."""
        return self.job_id in self.store.cancelled

    def check_cancelled(self) -> None:
        """Raise :class:`JobCancelled` if the job was cancelled."""
        if self.cancelled:
            raise JobCancelled()

    @contextmanager
    def waiting(self) -> Iterator[None]:
        """Time spent in this block waiting for another job, which the job's
        runtime leaves out (the other job's runtime counts it)."""
        start = time.monotonic()
        try:
            yield
        finally:
            self.waited_seconds += time.monotonic() - start

    # Inputs

    def _resolve(self, name: str, store: dict[str, Any], what: str) -> Any:
        if name not in self.inputs:
            raise OperationError(ErrorCode.BAD_REQUEST, f"The job needs the input '{name}'.")
        ref = self.inputs[name]
        ids = ref if isinstance(ref, list) else [ref]
        missing = [i for i in ids if i not in store]
        if missing:
            raise OperationError(ErrorCode.NOT_FOUND, f"No {what} with ID '{missing[0]}'.")
        values = [store[i] for i in ids]
        return values if isinstance(ref, list) else values[0]

    def table(self, name: str) -> Any:
        """The table (or list of tables) named ``name`` in the inputs."""
        return self._resolve(name, self.store.tables, "table")

    def object(self, name: str) -> Any:
        """The stored object (or list of them) named ``name`` in the inputs."""
        return self._resolve(name, self.store.objects, "object")

    # Outputs

    def add_table(
        self,
        name: str,
        table: Any,
        *,
        table_name: str | None = None,
        parent_id: str | None = None,
        loaded_from: LoadedFrom | None = None,
    ) -> TableInfo:
        """Store an Orange table as output ``name`` of the job."""
        table_id = new_id("t")
        domain = table.domain
        source = loaded_from.source if loaded_from else None
        info = TableInfo(
            id=table_id,
            name=table_name or getattr(table, "name", None) or name,
            n_rows=len(table),
            n_attributes=len(domain.attributes),
            n_class_vars=len(domain.class_vars),
            n_metas=len(domain.metas),
            memory_bytes=table_memory(table),
            peak_load_memory_bytes=loaded_from.peak_memory_bytes if loaded_from else None,
            source=source or (f"table:{parent_id}" if parent_id else f"job:{self.job_id}"),
            format=loaded_from.format if loaded_from else None,
            parent_id=parent_id,
            created_at=utc_now(),
        )
        self.store.tables[table_id] = table
        self.store.touch(table_id)
        self.tables[name] = info
        return info

    def release_table(self, table_id: str) -> None:
        """Drop an earlier job's table; the server forgets it at once, also
        if this job then fails or is cancelled."""
        self.tables = {name: i for name, i in self.tables.items() if i.id != table_id}
        if self.store.remove_table(table_id):
            _emit({"job": self.job_id, "released_table": table_id})

    def add_object(
        self,
        name: str,
        obj: Any,
        kind: ObjectKind = ObjectKind.OTHER,
        description: str = "",
        size_bytes: int | None = None,
    ) -> ObjectInfo:
        """Store a Python object (model, distances, ...) as output ``name``.
        ``size_bytes``: the size of its pickle, if it is known."""
        shape = getattr(obj, "shape", None)
        if not (isinstance(shape, tuple) and all(isinstance(s, int) for s in shape)):
            shape = None
        info = ObjectInfo(
            id=new_id("o"),
            kind=kind,
            type=qualified_class_name(obj),
            size_bytes=pickled_size(obj) if size_bytes is None else size_bytes,
            shape=list(shape) if shape is not None else None,
            description=description,
            created_at=utc_now(),
        )
        self.store.objects[info.id] = obj
        self.objects[name] = info
        return info

    def outputs(self) -> Outputs:
        """What the operation has made so far."""
        tables, objects = ([i.id for i in d.values()] for d in (self.tables, self.objects))
        return Outputs(tables, objects, list(self.files))


def error_dict(code: ErrorCode, message: str, exc: BaseException | None = None) -> dict:
    """An :class:`ErrorResponse` as JSON, with the traceback of ``exc``."""
    tb = None
    if exc is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return ErrorResponse(code=code, message=message, remote_traceback=tb).model_dump(mode="json")


def _input_columns(inputs: dict[str, str | list[str]], store: WorkerStore) -> dict[str, list]:
    """The columns (``domain.variables + domain.metas``) of the job's input
    tables by input name: pickled parts may refer to them by position."""
    columns = {}
    for name, table_id in inputs.items():
        table = store.tables.get(table_id) if isinstance(table_id, str) else None
        if table is not None:
            columns[name] = [*table.domain.variables, *table.domain.metas]
    return columns


def import_orange() -> None:
    """Import Orange's packages whose modules import their own package.

    Every job does this first; it costs the worker's first job about half a
    second. Two threads that first import such a package and one of its
    modules (e.g. ``Orange.classification`` and, to unpickle a learner,
    ``Orange.classification.tree``) wait for each other, and Python then lets
    them go on with a module that is only partly imported: the jobs fail, or
    names are missing from the package until the worker restarts. Here all
    threads import the same package first, so the others wait for the first.

    ``Orange.modelling`` also imports ``classification``, ``regression``,
    ``ensembles`` and ``evaluation``, and ``Orange.projection`` imports
    ``distance``. ``Orange.preprocess`` is imported with this module.
    """
    import Orange.modelling
    import Orange.projection  # noqa: F401


def run_operation(
    job_id: str,
    kind: str,
    func: Callable[[JobContext], dict[str, Any] | None],
    inputs: dict[str, str | list[str]],
    params: dict[str, Any],
    parts: dict[str, bytes],
) -> dict[str, Any]:
    """Run one job in a worker thread. Never raises: failures are returned."""
    store = worker_store()
    _emit({"job": job_id, "event": "started"})
    started = time.monotonic()
    ctx: JobContext | None = None
    try:
        if job_id in store.cancelled:
            raise JobCancelled()
        import_orange()
        refs = _input_columns(inputs, store)
        unpickled = {name: loads(data, refs) for name, data in parts.items()}
        del parts
        ctx = JobContext(job_id, kind, inputs, params, unpickled, store)
        with all_threads_afterwards():
            values = func(ctx) or {}
        if not store.finish(job_id, ctx.outputs()):
            raise JobCancelled()
        return {
            "ok": True,
            "tables": {n: i.model_dump(mode="json") for n, i in ctx.tables.items()},
            "objects": {n: i.model_dump(mode="json") for n, i in ctx.objects.items()},
            "values": values,
            "runtime_seconds": time.monotonic() - started - ctx.waited_seconds,
            "worker": getattr(current_worker(), "address", None),
        }
    except JobCancelled:
        error = error_dict(ErrorCode.CANCELLED, "The job was cancelled.")
    except MemoryError as exc:
        error = error_dict(ErrorCode.OUT_OF_MEMORY, OUT_OF_MEMORY_MESSAGE, exc)
    except OperationError as exc:
        error = error_dict(exc.code, exc.message, exc)
    except Exception as exc:  # noqa: BLE001 - job runner: reported as JOB_FAILED
        message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        error = error_dict(ErrorCode.JOB_FAILED, message, exc)
    finally:
        store.cancelled.discard(job_id)
        store.let_go(job_id)
    if ctx is not None:
        store.discard(ctx.outputs())
    return {"ok": False, "error": error}


# Small functions the server runs on the worker with ``client.run``.


def hold_inputs(job_id: str, ids: list[str]) -> list[str]:
    """Keep the tables of a job that is about to be queued until it ends;
    returns the IDs that the worker doesn't have."""
    return worker_store().hold(job_id, ids)


def mark_cancelled(job_id: str) -> None:
    """Mark a job as cancelled, so its operation stops at its next check (a
    queued one never runs), or discard what it made if it has just finished."""
    worker_store().cancel(job_id)
    worker_store().let_go(job_id)


def delete_object(object_id: str) -> bool:
    """Drop a stored object; False if there was none."""
    return worker_store().objects.pop(object_id, _MISSING) is not _MISSING


def delete_table(table_id: str) -> bool:
    """Drop a stored table; False if there was none."""
    return worker_store().remove_table(table_id)


async def in_worker_thread(func: Callable, *args: Any) -> Any:
    """Run ``func(*args)`` in a thread of the worker (with ``client.run``)."""
    # Runs on the worker's event loop (client.run), so it starts at once
    # even when all task threads are busy, and moves the work to a thread
    # so it doesn't block the worker's communication.
    return await asyncio.to_thread(func, *args)
