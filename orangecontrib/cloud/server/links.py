"""Sending a file to storage in the user's cloud account through links that the
add-on made (:mod:`orangecontrib.cloud.protocol.exports`).

The machine has no access to that storage of its own: each link takes a part of one
file. So this module makes plain ``PUT`` requests, and knows of no cloud. A broken
connection, or storage that is briefly unavailable, is tried again after each of
:data:`RETRY_DELAYS`. A link that is refused, such as one that expired, ends the
sending without an error: the add-on makes new links for what is missing.

A link is a secret. Nothing here logs one, and the errors name only the storage's
error code: its whole answer may repeat the link's signature.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import http.client
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import BinaryIO
from urllib.parse import urlsplit

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.exports import SESSION_UNIT, FilePart, UploadSession
from orangecontrib.cloud.server.worker import OperationError

__all__ = ["RETRY_DELAYS", "Sent", "send_parts", "send_to_session"]

log = logging.getLogger(__name__)

#: Seconds before each new try after a broken connection.
RETRY_DELAYS = (1, 2, 4, 8, 16, 30)
#: Seconds without any progress after which a connection counts as broken.
TIMEOUT = 120
#: Bytes given to the connection at a time; the job can be cancelled in between.
BLOCK_BYTES = 1024**2
#: Bytes sent to a session with one request.
SESSION_BYTES = 256 * SESSION_UNIT  # 64 MiB

#: Answers that may be others a moment later.
_BUSY = {408, 429, 500, 502, 503, 504}
#: Google's "Resume Incomplete": it has a part and waits for more.
_INCOMPLETE = 308
_ERROR_CODE = re.compile(rb"<Code>(\w{1,60})</Code>")

#: ``report(bytes sent)``; it may raise to stop.
Report = Callable[[int], None]


@dataclass
class Sent:
    """How far the sending came."""

    #: The storage's names (``ETag``) of the parts that it has, the first ones.
    etags: list[str] = field(default_factory=list)
    #: What the storage said when it refused the next part ("": nothing did).
    refused: str = ""


@dataclass
class _Answer:
    status: int
    headers: http.client.HTTPMessage
    code: str  #: the storage's error code

    def describe(self) -> str:
        """E.g. "403 ExpiredToken"."""
        return f"{self.status} {self.code}".strip()


class _Busy(Exception):
    """The storage is briefly unavailable; its answer."""


def _send_body(
    connection: http.client.HTTPConnection, data: bytes, report: Report
) -> http.client.HTTPResponse:
    """Send ``data``, and return the answer. Storage may refuse a link without waiting
    for all of the data, and close the connection: that is an answer too."""
    view = memoryview(data)
    try:
        for start in range(0, len(data), BLOCK_BYTES):
            report(start)
            connection.send(view[start : start + BLOCK_BYTES])
        report(len(data))
    except TimeoutError:
        raise
    except OSError:
        with contextlib.suppress(OSError, http.client.HTTPException):
            response = connection.getresponse()
            if response.status >= 400:
                return response
        raise
    return connection.getresponse()


def _put(url: str, headers: dict[str, str], data: bytes, report: Report) -> _Answer:
    """One ``PUT`` request. ``report`` gets the bytes of ``data`` sent so far."""
    where = urlsplit(url)
    https = where.scheme == "https"
    connection_type = http.client.HTTPSConnection if https else http.client.HTTPConnection
    connection = connection_type(where.netloc, timeout=TIMEOUT)
    try:
        try:
            connection.putrequest("PUT", f"{where.path}?{where.query}")
        except http.client.InvalidURL:  # its message has the link
            raise OperationError(
                ErrorCode.BAD_REQUEST, "A link to the storage isn't valid."
            ) from None
        for name, value in {**headers, "Content-Length": str(len(data))}.items():
            connection.putheader(name, value)
        connection.endheaders()
        response = _send_body(connection, data, report)
        found = _ERROR_CODE.search(response.read(64 * 1024))
        answer = _Answer(response.status, response.headers, found[1].decode() if found else "")
    finally:
        connection.close()
    if answer.status in _BUSY:
        raise _Busy(answer.describe())
    return answer


def _with_retries(
    send: Callable[[], _Answer],
    check_cancelled: Callable[[], None],
    after_break: Callable[[], _Answer] | None = None,
) -> _Answer:
    """``send()``, tried again while the connection breaks; ``after_break()``
    instead, if given."""
    for delay in (*RETRY_DELAYS, None):
        try:
            return send()
        except (OSError, http.client.HTTPException, _Busy) as exc:
            reason = str(exc) or type(exc).__name__
            if delay is None:
                raise OperationError(
                    ErrorCode.JOB_FAILED,
                    f"The machine couldn't send the file to the storage ({reason}).",
                ) from None
            log.info("Sending to the storage failed (%s); trying again in %s s", reason, delay)
        until = time.monotonic() + delay
        while time.monotonic() < until:
            check_cancelled()
            time.sleep(min(0.2, delay))
        send = after_break or send
    raise AssertionError("unreachable")  # pragma: no cover


def _read(file: BinaryIO, offset: int, length: int) -> bytes:
    file.seek(offset)
    data = file.read(length)
    if len(data) != length:
        raise OperationError(ErrorCode.BAD_REQUEST, "The file ends before the part to send.")
    return data


def _progress(report: Report, check_cancelled: Callable[[], None], before: int, n: int) -> None:
    check_cancelled()
    report(before + n)


def _md5(data: bytes) -> str:
    return base64.b64encode(hashlib.md5(data, usedforsecurity=False).digest()).decode()


def send_parts(
    file: BinaryIO,
    parts: Sequence[FilePart],
    report: Report,
    check_cancelled: Callable[[], None],
) -> Sent:
    """Send parts of ``file``, one after the other. ``report`` gets the bytes sent so
    far."""
    sent, done = Sent(), 0
    for part in parts:
        data = _read(file, part.offset, part.length)
        headers = {"Content-MD5": _md5(data)} if part.with_md5 else {}
        progress = partial(_progress, report, check_cancelled, done)
        answer = _with_retries(partial(_put, part.url, headers, data, progress), check_cancelled)
        if not 200 <= answer.status < 300:
            sent.refused = answer.describe()
            return sent
        sent.etags.append(answer.headers.get("ETag", ""))
        done += part.length
    return sent


def _stored(answer: _Answer) -> int:
    """How many bytes a session has ("Range: bytes=0-N"; none without it)."""
    found = answer.headers.get("Range", "")
    return int(found.rsplit("-", 1)[1]) + 1 if "-" in found else 0


def send_to_session(
    file: BinaryIO,
    size: int,
    session: UploadSession,
    report: Report,
    check_cancelled: Callable[[], None],
) -> Sent:
    """Send the bytes of ``file`` before ``session.stop`` to an upload session, from
    where it stopped; the session's owner sends the rest of the ``size`` bytes."""

    def put(headers: dict[str, str], data: bytes, before: int) -> _Answer:
        progress = partial(_progress, report, check_cancelled, before)
        return _put(session.url, headers, data, progress)

    def ask() -> _Answer:
        """How much it has, also after a request that broke off."""
        return put({"Content-Range": f"bytes */{size}"}, b"", 0)

    def send(start: int) -> _Answer:
        data = _read(file, start, min(SESSION_BYTES, session.stop - start))
        span = f"bytes {start}-{start + len(data) - 1}/{size}"
        return put({"Content-Range": span}, data, start)

    answer = _with_retries(ask, check_cancelled)
    while answer.status == _INCOMPLETE and (start := _stored(answer)) < session.stop:
        answer = _with_retries(partial(send, start), check_cancelled, ask)
    return Sent(refused="" if answer.status == _INCOMPLETE else answer.describe())
