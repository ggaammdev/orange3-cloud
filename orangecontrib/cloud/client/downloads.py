"""A large download from the machine, which :class:`~.api.CloudClient` continues
where it broke off."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from orangecontrib.cloud.client.errors import CloudConnectionError, CloudError
from orangecontrib.cloud.protocol.wire import PAYLOAD_HEADER, PAYLOAD_PICKLE, PICKLE_CONTENT_TYPE

__all__ = ["Download", "DownloadProgress"]

#: ``on_progress(received, total)`` for downloads, in bytes (total: ``None``
#: when unknown).
DownloadProgress = Callable[[int, "int | None"], None]


class Download:
    """The bytes of a download so far, and what continuing it needs."""

    def __init__(self, url: str, on_progress: DownloadProgress | None):
        self.url = url
        self.on_progress = on_progress
        self.data = bytearray()
        self.total: int | None = None
        self.etag: str | None = None  #: the file's version, from the first answer
        self.started = False  #: the current answer's body is coming

    def resume_headers(self) -> dict[str, str]:
        """Ask for the rest of the same file (else the machine sends all of it)."""
        if not self.data or not self.etag:
            self.data.clear()
            return {}
        return {"Range": f"bytes={len(self.data)}-", "If-Range": self.etag}

    def begin(self, response: httpx.Response) -> None:
        """Check an answer's headers; a full answer starts from the beginning."""
        content_type = response.headers.get("content-type", "").split(";")[0].strip()
        if (
            response.headers.get(PAYLOAD_HEADER) != PAYLOAD_PICKLE
            or content_type != PICKLE_CONTENT_TYPE
        ):
            raise CloudError(None, f"GET {self.url} didn't answer with a pickle.", None,
                             response.status_code)  # fmt: skip
        if response.status_code != 206:
            self.data.clear()
        self.etag = response.headers.get("etag")
        length = response.headers.get("content-length", "")
        self.total = len(self.data) + int(length) if length.isdigit() else None
        self._report()

    def add(self, chunk: bytes) -> None:
        """Keep a chunk of the body."""
        self.data += chunk
        self._report()

    def finish(self) -> bytearray:
        """All the bytes, after checking that none are missing."""
        if self.total is not None and len(self.data) != self.total:
            raise CloudConnectionError(
                f"GET {self.url} ended after {len(self.data)} of {self.total} bytes."
            )
        return self.data

    def _report(self) -> None:
        if self.on_progress is not None:
            self.on_progress(len(self.data), self.total)
