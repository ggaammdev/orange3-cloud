"""Saving a file that the machine wrote to storage in the user's cloud account
(Cloud Save Data), without giving the machine any access to it.

A provider with storage has :class:`StoragePlaces` (``ClusterProvider.saving``). It
finds the file at a place that the user named, and starts a :class:`FileSave`: with the
user's sign-in it makes links that each take a part of that one file, and the machine
sends its file to them (:func:`send_file`). Only then the add-on finishes the file,
also with the user's sign-in. Before that, nobody sees any of it: a save that failed,
was cancelled or wasn't finished leaves the place as it was.

The links are secrets, and work for a short time. So the machine gets a few at a time,
and new ones when they were refused. They aren't saved, logged or part of any message.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, TypeVar

from orangecontrib.cloud.client.providers.base import ProviderError, StatusCallback, StoredFile
from orangecontrib.cloud.client.providers.uploads import UPLOAD_FOLDER, with_retries
from orangecontrib.cloud.protocol.exports import SendFileRequest

__all__ = [
    "LINKS_AT_ONCE",
    "PART_BYTES",
    "SAVED_FOLDER",
    "FileSave",
    "PlaceChangedError",
    "StoragePlaces",
    "part_ranges",
    "retried",
    "send_file",
]

log = logging.getLogger(__name__)
T = TypeVar("T")

#: Where saved files go in the add-on's own storage: among the uploaded ones, so that
#: "Uploaded files…" lists them and what cleans up unfinished uploads finds them.
SAVED_FOLDER = f"{UPLOAD_FOLDER}saved/"
#: Bytes per part, at least; more for files that need more parts than the storage takes.
PART_BYTES = 64 * 1024**2
#: Parts that the machine gets links for at a time.
LINKS_AT_ONCE = 16

#: ``send(request)`` has the machine send some of the file and returns the job's values.
Send = Callable[[SendFileRequest], dict[str, Any]]


class PlaceChangedError(ProviderError):
    """Someone else wrote, or deleted, the file at the place during the save."""

    def __init__(self, uri: str):
        super().__init__(
            f"{uri} was created, changed or deleted by someone else during the save, so "
            "nothing was saved. Save again to replace it."
        )


class FileSave(ABC):
    """A file on its way to a place in the user's storage."""

    def __init__(self, uri: str, size: int):
        self.uri = uri
        self.size = size

    @abstractmethod
    def next_request(self) -> SendFileRequest | None:
        """What the machine has to send next, with new links; ``None``: all of the
        file is there."""

    @abstractmethod
    def sent(self, values: dict[str, Any]) -> int:
        """Note what the machine sent for the last request (the job's values);
        returns how many bytes that were."""

    @abstractmethod
    def finish(self) -> None:
        """Make the sent bytes the file at the place. :class:`PlaceChangedError` if
        what is there isn't what it was when the save began."""

    @abstractmethod
    def abort(self) -> None:
        """Drop what was sent; the place stays as it is."""


class StoragePlaces(ABC):
    """The places in a provider's storage where the user can save files."""

    @abstractmethod
    def folder(self, create: str | None = None, on_status: StatusCallback | None = None) -> str:
        """The URI of the folder for saved files in the add-on's own storage, ending
        in ``/``. Raises ``StorageMissingError`` if the storage must be created first,
        as ``ClusterProvider.stage_file`` does; ``create`` is the name that the user
        agreed to."""

    @abstractmethod
    def find(self, uri: str) -> StoredFile | None:
        """The file at ``uri`` (``None``: there is none). Raises ``ProviderError`` if
        ``uri`` isn't a place in this storage or the user can't look there."""

    @abstractmethod
    def start(self, uri: str, size: int, replaces: StoredFile | None = None) -> FileSave:
        """Begin to save a file of ``size`` bytes at ``uri``, over the file that
        :meth:`find` found there, if any."""


def retried(
    call: Callable[[], T],
    delays: Sequence[float],
    cloud: str,
    check: Callable[[], T] | None = None,
) -> T:
    """:func:`~.uploads.with_retries` for a call of a save."""
    advice = "Nothing was saved. Save again."
    return with_retries(call, delays, cloud, check, advice)


def part_ranges(size: int, part: int) -> list[tuple[int, int]]:
    """``(offset, length)`` of each part of a file."""
    return [(start, min(part, size - start)) for start in range(0, size, part)]


def send_file(save: FileSave, send: Send, check: Callable[[], None] = lambda: None) -> None:
    """Have the machine send its file with ``send``, and finish it. If anything
    stops that, the place stays as it is. ``check()`` may raise to stop, up to the
    moment when the file appears."""
    try:
        failed = False
        while (request := save.next_request()) is not None:
            values = send(request)
            arrived = save.sent(values)
            if refused := values.get("refused"):
                # Links expire: when none of the new ones works either, it's something else.
                if failed and not arrived:
                    raise ProviderError(
                        f"The storage refused the file ({refused}), so nothing was saved."
                    )
                log.info("The storage refused a link (%s); making new ones", refused)
            failed = bool(refused) and not arrived
        check()
        save.finish()
    except BaseException:
        _abort(save)
        raise


def _abort(save: FileSave) -> None:
    """Drop what was sent. If that fails too, the first error matters more."""
    try:
        save.abort()
    except ProviderError as exc:
        log.warning("Couldn't drop the unfinished file for %s: %s", save.uri, exc)
