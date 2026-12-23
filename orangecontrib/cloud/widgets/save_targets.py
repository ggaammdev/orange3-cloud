"""Cloud Save Data's work off the GUI thread (:func:`save_table`).

The machine writes the table to a file on its disk, so that its size is known before
it goes anywhere. Then it goes to storage in the user's cloud account through links
(:mod:`~orangecontrib.cloud.client.providers.saving`), or to this computer.

* **Nothing is replaced silently:** a file that is at the place already is replaced only
  if it is the version that the user agreed to, or that this widget saved
  (:attr:`Saves.known`). Otherwise the work stops before it begins, with
  :class:`FileExists`.
* **One at a time:** a save that was cancelled at its very end may still put its file
  there. The widget's next one waits for that, and then knows the file as its own.
* **No half files:** in storage, a file appears when all of it is there. On this
  computer it is written next to its place, under another name, and then moved.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum
from functools import partial
from pathlib import Path

from orangecontrib.cloud.client.errors import CloudCancelled
from orangecontrib.cloud.client.providers.base import (
    ClusterProvider,
    MachineHandle,
    ProviderError,
    StorageMissingError,
    StoredFile,
)
from orangecontrib.cloud.client.providers.saving import (
    PlaceChangedError,
    StoragePlaces,
    send_file,
)
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.exports import ExportRequest, SendFileRequest
from orangecontrib.cloud.widgets.base import CloudTask
from orangecontrib.cloud.widgets.uploads import NeedsStorage

__all__ = [
    "Destination",
    "FileExists",
    "SaveRequest",
    "Saved",
    "Saves",
    "TooLarge",
    "Written",
    "local_file",
    "name_problem",
    "place_problem",
    "save_table",
    "with_extension",
]

log = logging.getLogger(__name__)

#: How far the progress bar is when the machine has written the file.
WRITTEN = 0.4

_EXTENSIONS = re.compile(r"\.(tab|tsv|csv|parquet|pq)(\.gz)?$|\.gz$", re.IGNORECASE)


class Destination(IntEnum):
    """Where a file goes."""

    STORAGE = 0  #: the add-on's storage in the user's cloud account
    PLACE = 1  #: a place in that cloud's storage that the user names
    COMPUTER = 2


@dataclass
class Written:
    """A file that the machine wrote."""

    download_id: str
    size_bytes: int
    warnings: list[str]


class Saves:
    """What the saves of one widget share."""

    def __init__(self) -> None:
        #: The files that may be replaced, those that the widget saved or that the user
        #: agreed to replace: address or path -> version.
        self.known: dict[str, str] = {}
        #: Held by a save while it runs.
        self.turn = threading.Lock()


class Finishing:
    """The moment from which a save can't be cancelled: the file is being put at its
    place."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._begun = False

    def begin(self, check: Callable[[], None]) -> None:
        """In the worker thread: from now on, unless ``check()`` raises."""
        with self._lock:
            check()
            self._begun = True

    def cancel(self, cancel: Callable[[], None]) -> bool:
        """In the GUI thread: ``cancel()``, if it isn't too late (then ``False``)."""
        with self._lock:
            if not self._begun:
                cancel()
            return not self._begun


@dataclass
class SaveRequest:
    """What a save needs, collected in the GUI thread for the worker."""

    data: RemoteTable
    export: ExportRequest
    destination: Destination
    target: str  #: the file's name (STORAGE), address (PLACE) or path (COMPUTER)
    provider: ClusterProvider | None
    handle: MachineHandle | None
    saves: Saves = field(repr=False)
    clicked: bool  #: the user clicked Save, so a question may be asked
    #: Larger files don't come to this computer without a question.
    max_bytes: float
    create_bucket: str | None = None
    #: The file from the last try, which ended with a question.
    written: Written | None = field(default=None, repr=False)
    finishing: Finishing = field(default_factory=Finishing, repr=False)


@dataclass
class Saved:
    """The file is at its place."""

    file: StoredFile
    warnings: list[str]


@dataclass
class FileExists:
    """Nothing was done: another file is there."""

    file: StoredFile


@dataclass
class TooLarge:
    """The file is on the machine, and too large to come here without a question."""

    written: Written


# --------------------------------------------------------------------------
# Names


def with_extension(name: str, export: ExportRequest) -> str:
    """``name`` with the extension of the file's format, instead of another one's."""
    extension = f".{export.format.value}{'.gz' if export.gzip else ''}"
    return _EXTENSIONS.sub("", name) + extension


def _odd_characters(text: str) -> bool:
    return any(ord(c) < 32 or ord(c) == 127 for c in text)


def name_problem(name: str) -> str | None:
    """Why ``name`` can't be a file's name in the add-on's storage (``None``: it can)."""
    if "/" in name or "\\" in name or _odd_characters(name):
        return "The file's name can't have slashes or line breaks."
    return "The file's name is too long." if len(name.encode()) > 200 else None


def place_problem(place: str, provider: ClusterProvider | None) -> str | None:
    """Why ``place`` can't be an address in the provider's storage (``None``: it can).
    Without a provider, only a link is refused, which may hold a signature."""
    if provider is None:
        is_link = re.match(r"https?:", place, re.IGNORECASE)
        return (
            "The place must be an address in your cloud's storage, not a link." if is_link else None
        )
    example = provider.storage_examples()[0]
    if not place.lower().startswith(provider.storage_schemes):
        return (
            f"The machine runs on {provider.label}, so the place must be an address in its "
            f"storage, such as {example}."
        )
    bucket, _, name = place.split("://", 1)[1].partition("/")
    if not bucket or not name or _odd_characters(place):
        return f"Name the bucket and the file, as in {example}."
    return None


# --------------------------------------------------------------------------
# Where the file goes


_Check = Callable[[], None]


class _Target(ABC):
    """A place for one file."""

    name: str  #: its address or path

    @abstractmethod
    def find(self) -> StoredFile | None:
        """The file that is there."""

    @abstractmethod
    def receive(
        self, task: CloudTask, written: Written, there: StoredFile | None, last_check: _Check
    ) -> None:
        """Bring the machine's file there, over the file that :meth:`find` found.
        ``last_check()`` may stop it right before the file appears."""


class _InStorage(_Target):
    def __init__(self, places: StoragePlaces, uri: str, label: str):
        self.places = places
        self.name = uri
        self.label = label

    def find(self) -> StoredFile | None:
        return self.places.find(self.name)

    def receive(
        self, task: CloudTask, written: Written, there: StoredFile | None, last_check: _Check
    ) -> None:
        size = written.size_bytes

        def share(sent: int) -> float:
            return WRITTEN + (1 - WRITTEN) * sent / max(1, size)

        def send(request: SendFileRequest) -> dict:
            _check(task)
            start, stop = 0, request.session.stop if request.session else 0
            if request.parts:
                start, last = request.parts[0].offset, request.parts[-1]
                stop = last.offset + last.length
            job = task.client.send_file(written.download_id, request)
            return task.wait_for_job(job, progress_range=(share(start), share(stop))).values

        task.set_status(f"Saving {format_bytes(size)} to {self.label} storage")
        save = self.places.start(self.name, size, there)
        send_file(save, send, last_check)


def local_file(path: str | os.PathLike) -> StoredFile | None:
    """The file at ``path`` on this computer (``None``: there is none)."""
    try:
        stat = os.stat(path)
    except FileNotFoundError:
        return None
    updated = datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds")
    version = f"{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}"
    return StoredFile(str(path), Path(path).name, stat.st_size, updated, version)


class _OnThisComputer(_Target):
    def __init__(self, path: str):
        self.name = str(Path(path))  # as :func:`local_file` names it, also on Windows

    def find(self) -> StoredFile | None:
        path = Path(os.path.realpath(self.name))
        if path.is_dir():
            raise ProviderError(f"{path} is a folder.")
        if not path.parent.is_dir():
            raise ProviderError(f"There is no folder {path.parent} on this computer.")
        return local_file(self.name)

    def receive(
        self, task: CloudTask, written: Written, there: StoredFile | None, last_check: _Check
    ) -> None:
        # A link stays one: the file that it leads to is the one to replace.
        path, size = Path(os.path.realpath(self.name)), written.size_bytes
        free = shutil.disk_usage(path.parent).free
        if size > free:
            raise ProviderError(
                f"The file has {format_bytes(size)}, but only {format_bytes(free)} are free "
                "on this computer's disk."
            )

        def progress(received: int, _: int | None) -> None:
            _check(task)
            task.set_progress(WRITTEN + (1 - WRITTEN) * received / max(1, size))

        task.set_status(f"Downloading the file ({format_bytes(size)})")
        try:
            # In a folder of its own, so that nobody takes it for the finished file.
            with tempfile.TemporaryDirectory(prefix=".orange3-cloud-", dir=path.parent) as folder:
                unfinished = Path(folder) / path.name
                with open(unfinished, "wb") as file:
                    task.client.download_file(written.download_id, file, progress)
                if there is not None:
                    shutil.copymode(path, unfinished)
                last_check()
                if _version(self.find()) != _version(there):
                    raise PlaceChangedError(self.name)
                os.replace(unfinished, path)
        except OSError as exc:
            raise ProviderError(f"Couldn't write {path}: {exc.strerror or exc}") from exc


def _version(file: StoredFile | None) -> str | None:
    return None if file is None else file.version


def _check(task: CloudTask) -> None:
    if task.is_cancelled():
        raise CloudCancelled(ErrorCode.CANCELLED, "The save was cancelled.")


def _target(task: CloudTask, request: SaveRequest) -> _Target:
    if request.destination is Destination.COMPUTER:
        return _OnThisComputer(request.target)
    provider = request.provider
    places = provider.saving(request.handle) if provider is not None else None
    if places is None:
        raise ProviderError("The machine has no storage. Save to this computer.")
    uri = request.target
    if request.destination is Destination.STORAGE:
        uri = places.folder(request.create_bucket, task.set_status) + request.target
    return _InStorage(places, uri, provider.label)


# --------------------------------------------------------------------------
# The work


def _write(task: CloudTask, request: SaveRequest) -> Written:
    """Have the machine write the file."""
    table_id = task.resolve(request.data)
    job = task.client.export_table(table_id, request.export)
    values = task.wait_for_file(job, progress_range=(0.0, WRITTEN))
    return Written(values["download_id"], values["size_bytes"], values["warnings"])


def save_table(
    task: CloudTask, request: SaveRequest
) -> Saved | FileExists | TooLarge | NeedsStorage:
    """In the worker thread: save the table, or say what to ask the user first."""
    while not request.saves.turn.acquire(timeout=0.2):
        _check(task)
    try:
        return _save(task, request)
    finally:
        request.saves.turn.release()


def _save(task: CloudTask, request: SaveRequest) -> Saved | FileExists | TooLarge | NeedsStorage:
    task.set_status("Looking at the place")
    try:
        target = _target(task, request)
    except StorageMissingError as exc:
        return NeedsStorage.of(exc)
    there = target.find()
    if there is not None and request.saves.known.get(target.name) != there.version:
        return FileExists(there)
    # Used once: if it isn't on the machine anymore, the next try writes it again.
    written, request.written = request.written or _write(task, request), None
    here = request.destination is Destination.COMPUTER
    if here and written.size_bytes > request.max_bytes:
        return TooLarge(written)
    try:

        def last_check() -> None:
            request.finishing.begin(partial(_check, task))
            task.set_status("Finishing the file")

        target.receive(task, written, there, last_check)
        file = _saved(target, written.size_bytes)
        # Here, because nobody hears of the end of a task that was cancelled.
        request.saves.known[file.uri] = file.version
    finally:
        task.delete_file(written.download_id)
    return Saved(file, written.warnings)


def _saved(target: _Target, size: int) -> StoredFile:
    """The file that was just saved, with its version if that can be told: another one
    may be there already, which isn't ours to replace."""
    try:
        found = target.find()
    except ProviderError as exc:
        log.info("Can't look at the saved file: %s", exc)
        found = None
    if found is not None and found.size_bytes == size:
        return found
    return StoredFile(target.name, target.name, size)
