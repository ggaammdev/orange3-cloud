"""The collector of orange3-cloud's anonymous usage statistics.

``POST /v1/usage`` takes one message of ``orangecontrib/cloud/protocol/usage.py``,
adds the date (UTC, without the time) and writes it as a row to BigQuery.
Everything else is refused. It never reads the sender's address, writes no
access log, and its answers and logs never repeat what was sent.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from collector.bigquery import BigQueryTables, WriteError
from orangecontrib.cloud.protocol.usage import USAGE_MESSAGE, USAGE_PATH

__all__ = ["MAX_BYTES", "MAX_MESSAGES_A_DAY", "DailyLimit", "create_app", "production_app"]

log = logging.getLogger("collector")

MAX_BYTES = 16_000
MAX_MESSAGES_A_DAY = 50_000

#: The BigQuery table of each kind of message.
TABLES = {"day": "days", "summary": "summaries"}


class DailyLimit:
    """Lets ``limit`` messages through a day.

    It counts in memory. There is at most one instance, which keeps running while
    messages come, so a flood ends at the limit; a restart counts from 0 again.
    """

    def __init__(self, limit: int):
        self._limit = limit
        self._day: date | None = None
        self._count = 0

    def take(self, day: date) -> bool:
        """Count a message on ``day``; false if the limit was reached before it."""
        if day != self._day:
            self._day, self._count = day, 0
        if self._count >= self._limit:
            return False
        self._count += 1
        return True


def utc_today() -> date:
    """The date in UTC."""
    return datetime.now(UTC).date()


def refuse(status: int, reason: str) -> JSONResponse:
    """An error response, which doesn't repeat anything of the message."""
    return JSONResponse({"error": reason}, status_code=status)


async def read_body(request: Request) -> bytes | None:
    """The request's body, or ``None`` once it is larger than :data:`MAX_BYTES`."""
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            return None
    return body


def create_app(
    write: Callable[[str, dict[str, Any]], None],
    *,
    today: Callable[[], date] = utc_today,
    max_messages_a_day: int = MAX_MESSAGES_A_DAY,
) -> FastAPI:
    """The app. ``write(table, row)`` stores a row, or raises :class:`WriteError`."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    limit = DailyLimit(max_messages_a_day)

    # Not /healthz: Cloud Run keeps some paths that end in "z" for itself.
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(USAGE_PATH)
    async def usage(request: Request) -> Response:
        body = await read_body(request)
        if body is None:
            return refuse(413, f"A message has at most {MAX_BYTES} bytes.")
        try:
            message = USAGE_MESSAGE.validate_json(body)
        except ValidationError:
            return refuse(422, "This isn't a message of the usage statistics.")
        day = today()
        if not limit.take(day):
            return refuse(429, "The limit of messages a day is reached.")
        row = {"date": day.isoformat(), **message.model_dump(exclude={"kind"})}
        try:
            await run_in_threadpool(write, TABLES[message.kind], row)
        except WriteError as exc:
            log.error("A row wasn't written: %s", exc)
            return refuse(503, "The message couldn't be stored.")
        return Response(status_code=204)

    return app


def production_app() -> FastAPI:
    """The app on Cloud Run, which writes to BigQuery as its service account."""
    return create_app(BigQueryTables().write)
