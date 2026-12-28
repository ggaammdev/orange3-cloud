"""Work that holds Python's GIL, in processes forked from the job worker.

The job worker is one process with many threads (:mod:`.jobs`). Code that
holds Python's GIL, such as Orange's own learners, runs in only one of those
threads at a time. :class:`ForkedParts` runs such work in child processes
instead. A child is a fork of the worker, so it shares the worker's memory
(the tables) copy-on-write: nothing is copied or pickled but the arguments
and the result, with the add-on's pickler
(:mod:`orangecontrib.cloud.protocol.pickles`), as every pickle.

**Forking safely.** A fork copies only the thread that calls it. A lock that
another thread held at that moment stays locked in the child forever, so a
child of a busy multi-threaded process may hang. Therefore:

- The worker forks only once per job: a *zygote*, when the job starts and
  before its own parts run. The zygote has a single thread; it uses no
  locks, BLAS or OpenMP, and only forks a child per piece of work, so the
  children are forks of a clean, single-threaded process.
- A new thread forks the zygote, one that never computed anything. GNU
  OpenMP keeps a pool of threads for each thread that used it, and the copy
  of such a thread in a child waits forever for the pool's threads, which
  the child doesn't have, as soon as a library there asks for more than one
  (a learner with its own number of threads does). The thread lives until
  :meth:`ForkedParts.close`, because the kernel ends the zygote with the
  thread that forked it.
- NumPy's global random numbers have a lock too, and every child needs it, because
  it starts with random numbers of its own. So the thread holds it while it forks.
- So a child can use several threads: OpenMP starts new ones there, and BLAS
  restarts its own. It writes its result to a file and ends with ``os._exit``:
  no ``atexit`` handlers and nothing of Dask's.
- The zygote and the children die with their parent (Linux's
  ``PR_SET_PDEATHSIG``), are the kernel OOM killer's first choice
  (``oom_score_adj``), so that it spares the worker and its tables, and form
  their own process group, which :meth:`ForkedParts.close` kills.

How a child ended tells what happened: a result; ``MemoryError``; another
exception, also when the result can't be pickled (:class:`PartFailed`, with its
traceback); stopped by
:meth:`ForkedParts.stop` (:class:`PartStopped`); killed with ``SIGKILL`` by
someone else, i.e. the OOM killer (:class:`PartKilled`, a ``MemoryError``);
or another signal, e.g. a segfault (:class:`PartCrashed`).

**Large results,** such as a random forest of gigabytes: the values of large arrays go to a
second file, which the worker maps into its memory instead of reading it
(:class:`_ArraysFile`). An object that copies them when it is unpickled, as scikit-learn's
trees do, then needs its memory only once. While it is read, the mapped file counts as the
worker's memory too, and Dask stops a worker that uses too much, with all its tables. So a
large result is read only if there is room for both (:class:`ResultTooLarge`), and one at a
time.

**What the worker lets go of** meanwhile, such as a table, stays in the memory as long as the
zygote or a child has it too. So the zygote first forgets what the work doesn't need
(``forget``), and :func:`held_tables` says which tables would free nothing.

**Several jobs at once** share the machine's memory. A job that starts processes says how
much it counts for them (:attr:`ForkedParts.counted`), and :func:`others_memory` tells the
other jobs, because a process that has just started doesn't use it yet.

Linux only (:func:`available`).
"""

from __future__ import annotations

import contextlib
import ctypes
import faulthandler
import json
import logging
import mmap
import os
import pickle
import shutil
import signal
import sys
import tempfile
import threading
import traceback
import warnings
import weakref
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.pickles import dump, dumps, load, loads

__all__ = [
    "READING_COPIES",
    "ForkedParts",
    "PartCrashed",
    "PartFailed",
    "PartKilled",
    "PartStopped",
    "ResultTooLarge",
    "available",
    "held_tables",
    "others_memory",
    "used_memory",
]

log = logging.getLogger(__name__)

#: Seconds between checks while waiting for a child.
POLL_SECONDS = 0.05

_EXIT_OK, _EXIT_ERROR, _EXIT_MEMORY = 0, 1, 3
_PR_SET_PDEATHSIG = 1
#: glibc's names of its settings, and what children set them to (bytes).
_M_TRIM_THRESHOLD, _M_MMAP_THRESHOLD = -1, -3
_KEPT_FREE, _KEPT_ARRAY = 64 * 2**20, 32 * 2**20
#: Children are killed first when the machine runs out of memory.
_OOM_SCORE_ADJ = "1000"

#: A result with fewer bytes is read without looking at the free memory.
SMALL_RESULT = 64 * 2**20
#: The memory for reading a larger one, or the file of a model, in multiples of its bytes
#: (measured for forests).
READING_COPIES = 2.5
#: Held while a large result is read, so that two of them don't count on the same memory.
_READING = threading.Lock()

#: Those that have a zygote now.
_STARTED: weakref.WeakSet[ForkedParts] = weakref.WeakSet()


class PartStopped(Exception):
    """The child was stopped by :meth:`ForkedParts.stop` (or ``should_stop``)."""


class PartKilled(MemoryError):
    """The child was killed with ``SIGKILL``, by the kernel's OOM killer."""


class PartCrashed(RuntimeError):
    """The child ended by a signal other than ``SIGKILL`` (e.g. a segfault)."""


class PartFailed(RuntimeError):
    """The work raised an exception in the child, or its result can't be pickled. The message
    names the exception, and ``details`` is its traceback."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.details = details


class ResultTooLarge(MemoryError):
    """There isn't enough memory to read a child's result: it takes ``needed`` bytes, and
    there are ``free``."""

    def __init__(self, needed: int, free: int):
        super().__init__(f"A result needs {needed:,} bytes of memory, and {free:,} are free.")
        self.needed, self.free = needed, free


def available() -> bool:
    """Whether work can run in forked processes here (Linux)."""
    return sys.platform.startswith("linux") and hasattr(os, "fork")


def used_memory() -> int:
    """The memory that the processes of all jobs in this worker use now."""
    return sum(parts.memory() for parts in list(_STARTED))


def others_memory(parts: ForkedParts | None) -> int:
    """The memory of the processes of all jobs in this worker but ``parts``: what they use, or
    what is counted for them if that is more."""
    return sum(max(other.counted, other.memory()) for other in list(_STARTED) if other is not parts)


def held_tables() -> set[str]:
    """The IDs of the derived tables that forked processes of any job have too."""
    return set().union(*(parts.holds for parts in list(_STARTED)))


def _die_with_parent(parent: int) -> None:
    """Have the kernel kill this process when its parent ends."""
    ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() != parent:  # the parent ended before prctl
        os._exit(_EXIT_ERROR)


def _reuse_memory() -> None:
    """Have this process keep freed memory for its next arrays. Dask has its workers give it
    back at once, so each step of a training would get new memory for each array above 128 KB,
    page by page. A child ends after its part, so it can't keep memory for long. Larger arrays
    than 32 MB (glibc's limit) are always given back."""
    with contextlib.suppress(OSError, AttributeError):  # not glibc
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(_M_MMAP_THRESHOLD, _KEPT_ARRAY)
        libc.mallopt(_M_TRIM_THRESHOLD, _KEPT_FREE)


def _signal_name(code: int) -> str:
    try:
        return signal.Signals(-code).name
    except ValueError:
        return f"signal {-code}"


class _ArraysFile:
    """The values of a result's large arrays: before each, its number of bytes."""

    #: Smaller arrays stay in the pickle.
    LARGE = 2**20
    #: Values begin at a multiple of this, as those of NumPy's own arrays.
    ALIGNED = 64

    def __init__(self, path: str):
        self.path = path

    def __enter__(self) -> _ArraysFile:
        self._file = open(self.path, "wb")  # noqa: SIM115
        return self

    def __exit__(self, *exc: Any) -> None:
        self._file.close()

    def add(self, values: pickle.PickleBuffer) -> bool:
        """Keep the values of an array (:data:`~..protocol.pickles.Aside`)."""
        raw = values.raw()
        if raw.nbytes < self.LARGE:
            return True
        self._file.write(raw.nbytes.to_bytes(self.ALIGNED, "little"))
        self._file.write(raw)
        self._file.write(bytes(-raw.nbytes % self.ALIGNED))
        return False

    def read(self) -> Iterator[memoryview]:
        """The arrays' values, in their order. They can be changed; the file stays as it is."""
        if not os.path.getsize(self.path):
            return
        with open(self.path, "rb") as f:
            everything = memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
        at = 0
        while at < len(everything):
            begin = at + self.ALIGNED
            size = int.from_bytes(everything[at:begin], "little")
            yield everything[begin : begin + size]
            at = begin + size + -size % self.ALIGNED


class ForkedParts:
    """Runs ``work(args)`` in children of a zygote forked by :meth:`start`. A result
    may refer to the objects ``shared``, which the children have too: they aren't pickled.
    ``make_room`` gets the bytes that reading a large result takes, and gives those that are
    free then. The zygote calls ``forget`` before all else: it must not use a lock.

    :meth:`run` may be called from many threads at once; each call blocks
    until its child ends. Pieces of work are named (``name``, unique while
    running); the name is also the result file's name.
    """

    def __init__(
        self,
        work: Callable[[Any], Any],
        shared: Sequence[Any] = (),
        make_room: Callable[[int], int] | None = None,
        forget: Callable[[], None] | None = None,
    ):
        self.work = work
        self._refs = {"shared": shared} if shared else None
        self._make_room = make_room
        self._forget = forget
        #: The derived tables of the worker that the processes have too.
        self.holds: set[str] = set()
        #: The memory that the job counts for the children that run now.
        self.counted = 0
        self.zygote: int | None = None  #: the zygote's process ID
        self.folder = ""
        self._requests: Any = None  # worker -> zygote: (name, args)
        self._status: Any = None  # zygote -> worker: ("started"|"exited", name, value)
        self._send_lock = threading.Lock()
        self._recv_lock = threading.Lock()
        self._pids: dict[str, int] = {}
        self._exits: dict[str, int] = {}
        self._stopping: set[str] = set()
        self._closed = False
        self._zygote_exit: int | None = None
        #: Its one thread forks the zygote, and lives as long as the zygote.
        self._forker = ThreadPoolExecutor(1, thread_name_prefix="orange3-cloud-parts")

    # ------------------------------------------------------------------
    # The worker's side

    def start(self) -> None:
        """Fork the zygote (call it where the job's own threads are idle), from a
        thread of its own: see the module's documentation."""
        self._forker.submit(self._fork_zygote).result()
        _STARTED.add(self)

    def _fork_zygote(self) -> None:
        from multiprocessing.connection import Pipe

        self.folder = tempfile.mkdtemp(prefix="orange3-cloud-parts-")
        requests_in, requests_out = Pipe(duplex=False)
        status_in, status_out = Pipe(duplex=False)
        parent = os.getpid()
        with warnings.catch_warnings():
            # Python 3.12+ warns about forking a multi-threaded process; the
            # module's documentation says why this fork is safe.
            warnings.filterwarnings("ignore", "This process", DeprecationWarning)
            with np.random.mtrand._rand._bit_generator.lock:
                pid = os.fork()
        if pid == 0:
            code = _EXIT_ERROR
            try:
                requests_out.close()
                status_in.close()
                self._zygote_main(parent, requests_in, status_out)
                code = _EXIT_OK
            finally:
                os._exit(code)
        requests_in.close()
        status_out.close()
        try:
            os.setpgid(pid, pid)  # also done by the zygote: whichever runs first
        except OSError:
            log.debug("The zygote set its process group first")
        self.zygote, self._requests, self._status = pid, requests_out, status_in

    def run(self, name: str, args: Any, should_stop: Callable[[], bool] = lambda: False) -> Any:
        """Run ``work(args)`` in a new child and return its result. Raises
        :class:`PartStopped` if it was stopped, ``MemoryError`` (or
        :class:`PartKilled` or :class:`ResultTooLarge`), :class:`PartFailed` or
        :class:`PartCrashed`."""
        with self._send_lock:
            if self._closed:
                raise PartStopped(name)
            self._requests.send_bytes(dumps((name, args)))
        killed = False
        while (code := self._exit_code(name)) is None:
            if self._closed:
                raise PartStopped(name)
            if self._zygote_lost():
                self._raise_zygote_lost()
            if not killed and (name in self._stopping or should_stop()):
                killed = self._kill(name)
        self._pids.pop(name, None)
        killed = killed or name in self._stopping
        self._stopping.discard(name)
        return self._outcome(name, code, killed)

    def stop(self, name: str) -> None:
        """Stop the child running ``name``: its :meth:`run` raises
        :class:`PartStopped` (unless it finished first)."""
        self._stopping.add(name)

    def memory(self, name: str | None = None) -> int:
        """Memory used only by the child running ``name`` (its USS; 0 if it
        isn't running), or by the zygote and all children."""
        import psutil

        pids = [self._pids.get(name)] if name is not None else [self.zygote, *self._pids.values()]
        total = 0
        for pid in pids:
            if pid is None:
                continue
            try:
                total += psutil.Process(pid).memory_full_info().uss
            except psutil.NoSuchProcess:  # ended meanwhile: uses nothing
                continue
        return total

    def close(self) -> None:
        """Kill the zygote and the children, and delete their files."""
        _STARTED.discard(self)
        if self.zygote is None:
            self._forker.shutdown()
            return
        with self._send_lock, self._recv_lock:
            self._closed = True
            for kill, target in ((os.killpg, self.zygote), (os.kill, self.zygote)):
                try:
                    kill(target, signal.SIGKILL)
                except ProcessLookupError:
                    log.debug("Forked processes already ended")
            self._reap_zygote(block=True)
            self._requests.close()
            self._status.close()
        self._forker.shutdown()  # after the zygote: it would end with the thread
        shutil.rmtree(self.folder, ignore_errors=True)

    def _exit_code(self, name: str) -> int | None:
        """The child's exit code once it ended, reading the zygote's news."""
        if name not in self._exits and self._recv_lock.acquire(timeout=POLL_SECONDS):
            try:
                if not self._closed and self._status.poll(POLL_SECONDS):
                    while True:
                        kind, key, value = loads(self._status.recv_bytes())
                        (self._pids if kind == "started" else self._exits)[key] = value
                        if not self._status.poll():
                            break
            except (EOFError, OSError):  # the zygote ended: see _zygote_lost
                self._reap_zygote(block=True)
            finally:
                self._recv_lock.release()
        return self._exits.pop(name, None)

    def _kill(self, name: str) -> bool:
        pid = self._pids.get(name)
        if pid is None:  # not started yet
            return False
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            log.debug("Child %s ended before it was stopped", name)
        return True

    def _reap_zygote(self, block: bool = False) -> None:
        if self._zygote_exit is None and self.zygote is not None:
            pid, status = os.waitpid(self.zygote, 0 if block else os.WNOHANG)
            if pid:
                self._zygote_exit = os.waitstatus_to_exitcode(status)

    def _zygote_lost(self) -> bool:
        return self._zygote_exit is not None and not self._closed

    def _raise_zygote_lost(self) -> None:
        code = self._zygote_exit or 0
        if code == -signal.SIGKILL:
            raise PartKilled("The machine ran out of memory (the forked processes were killed).")
        what = _signal_name(code) if code < 0 else f"exit code {code}"
        raise PartCrashed(f"The forked processes ended ({what}).")

    def _path(self, name: str, suffix: str) -> str:
        return os.path.join(self.folder, f"{name}.{suffix}")

    def _outcome(self, name: str, code: int, killed: bool) -> Any:
        errors = self._read_and_delete(name, "error")
        if code == _EXIT_OK:
            return self._result(name)
        for suffix in ("tmp", "arrays"):  # a result that it couldn't finish
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self._path(name, suffix))
        if killed:
            raise PartStopped(name)
        if code == _EXIT_MEMORY:
            raise MemoryError()
        if code == _EXIT_ERROR:
            raise PartFailed(*(json.loads(errors) if errors else [f"Part {name} failed."]))
        if code == -signal.SIGKILL:
            raise PartKilled(f"Part {name} was killed (out of memory).")
        what = f"killed by {_signal_name(code)}" if code < 0 else f"exit code {code}"
        message = f"A part of the computation crashed on the machine ({what})."
        raise PartCrashed(f"{message}\n\n{errors}" if errors.strip() else message)

    def _result(self, name: str) -> Any:
        """The child's result, if there is room for it. Its files go."""
        paths = self._path(name, "result"), self._path(name, "arrays")
        size = sum(os.path.getsize(path) for path in paths)
        try:
            if self._make_room is None or size < SMALL_RESULT:
                return self._read(*paths)
            with _READING:
                needed = int(READING_COPIES * size)
                if needed > (free := self._make_room(needed)):
                    raise ResultTooLarge(needed, free)
                return self._read(*paths)
        finally:
            for path in paths:
                os.unlink(path)  # the arrays' pages stay while one uses them

    def _read(self, result: str, arrays: str) -> Any:
        with open(result, "rb") as f:
            return load(f, self._refs, _ArraysFile(arrays).read())

    def _write(self, name: str, result: Any) -> None:
        """In the child: keep the result for :meth:`_read`."""
        tmp = self._path(name, "tmp")
        with open(tmp, "wb") as f, _ArraysFile(self._path(name, "arrays")) as arrays:
            dump(result, f, self._refs, arrays.add)
        os.replace(tmp, self._path(name, "result"))

    def _read_and_delete(self, name: str, suffix: str) -> str:
        """The text of the child's file (empty if there is none)."""
        path = self._path(name, suffix)
        if not os.path.exists(path):
            return ""
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        os.unlink(path)
        return text

    # ------------------------------------------------------------------
    # The zygote and the children (forked processes)

    def _zygote_main(self, parent: int, requests: Any, status: Any) -> None:
        os.setpgid(0, 0)
        _die_with_parent(parent)
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write(_OOM_SCORE_ADJ)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_DFL)
        if self._forget is not None:
            self._forget()
        me, children = os.getpid(), {}
        while True:
            if requests.poll(POLL_SECONDS):
                try:
                    name, args = loads(requests.recv_bytes())
                except EOFError:  # the worker closed: stop
                    break
                pid = os.fork()
                if pid == 0:
                    self._child_main(me, name, args, (requests, status))
                children[pid] = name
                status.send_bytes(dumps(("started", name, pid)))
            while children:
                pid, wait_status = os.waitpid(-1, os.WNOHANG)
                if not pid:
                    break
                exit_code = os.waitstatus_to_exitcode(wait_status)
                status.send_bytes(dumps(("exited", children.pop(pid), exit_code)))
        for pid in children:
            os.kill(pid, signal.SIGKILL)

    def _child_main(self, zygote: int, name: str, args: Any, pipes: tuple) -> None:
        code = _EXIT_ERROR
        try:
            for pipe in pipes:
                pipe.close()
            _die_with_parent(zygote)
            _reuse_memory()
            # Errors, and the traceback of a crash, go to a file for the worker.
            errors = open(self._path(name, "error"), "w", buffering=1, encoding="utf-8")  # noqa: SIM115
            faulthandler.enable(file=errors, all_threads=False)
            np.random.seed()  # else each child would draw the same random numbers
            try:
                self._write(name, self.work(args))
            except MemoryError:
                code = _EXIT_MEMORY
                raise
            except BaseException as exc:
                message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                errors.write(json.dumps([message, traceback.format_exc()]) + "\n")
                raise
            code = _EXIT_OK
        finally:
            os._exit(code)
