"""A large download from the machine, which :class:`~.api.CloudClient` continues
where it broke off: into memory (:class:`Download`, a pickle) or into a file
(:class:`FileDownload`)."""

from __future__ import annotations

from collections.abc import Callable
from typing import IO

import httpx

from orangecontrib.cloud.client.errors import CloudConnectionError, CloudError
from orangecontrib.cloud.protocol.wire import PAYLOAD_HEADER, PAYLOAD_PICKLE, PICKLE_CONTENT_TYPE

__all__ = ["Download", "DownloadProgress", "FileDownload"]

#: ``on_progress(received, total)`` for downloads, in bytes (total: ``None``
#: when unknown).
DownloadProgress = Callable[[int, "int | None"], None]


class Download:
    """The bytes of a download so far, and what continuing it needs."""

    def __init__(self, url: str, on_progress: DownloadProgress | None):
        self.url = url
        self.on_progress = on_progress
        self.data = bytearray()
        self.received = 0
        self.total: int | None = None
        self.etag: str | None = None  #: the file's version, from the first answer
        self.started = False  #: the current answer's body is coming

    def resume_headers(self) -> dict[str, str]:
        """Ask for the rest of the same file (else the machine sends all of it)."""
        if not self.received or not self.etag:
            self._clear()
            return {}
        return {"Range": f"bytes={self.received}-", "If-Range": self.etag}

    def begin(self, response: httpx.Response) -> None:
        """Check an answer's headers; a full answer starts from the beginning."""
        self._check(response)
        if response.status_code != 206:
            self._clear()
        self.etag = response.headers.get("etag")
        length = response.headers.get("content-length", "")
        self.total = self.received + int(length) if length.isdigit() else None
        self._report()

    def add(self, chunk: bytes) -> None:
        """Keep a chunk of the body."""
        self._keep(chunk)
        self.received += len(chunk)
        self._report()

    def finish(self) -> None:
        """Check that no bytes are missing."""
        if self.total is not None and self.received != self.total:
            raise CloudConnectionError(
                f"GET {self.url} ended after {self.received} of {self.total} bytes."
            )

    def _clear(self) -> None:
        self.data.clear()
        self.received = 0

    def _keep(self, chunk: bytes) -> None:
        self.data += chunk

    def _check(self, response: httpx.Response) -> None:
        content_type = response.headers.get("content-type", "").split(";")[0].strip()
        if (
            response.headers.get(PAYLOAD_HEADER) != PAYLOAD_PICKLE
            or content_type != PICKLE_CONTENT_TYPE
        ):
            raise CloudError(None, f"GET {self.url} didn't answer with a pickle.", None,
                             response.status_code)  # fmt: skip

    def _report(self) -> None:
        if self.on_progress is not None:
            self.on_progress(self.received, self.total)


class FileDownload(Download):
    """A download into ``file`` (open for writing, and empty), not into memory."""

    def __init__(self, url: str, file: IO[bytes], on_progress: DownloadProgress | None):
        super().__init__(url, on_progress)
        self.file = file

    def _clear(self) -> None:
        self.file.seek(0)
        self.file.truncate()
        self.received = 0

    def _keep(self, chunk: bytes) -> None:
        self.file.write(chunk)

    def _check(self, response: httpx.Response) -> None:
        """Any file will do; it isn't unpickled."""
