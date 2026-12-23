"""The endpoint ``POST /v1/tables/{id}/stats``: computes a request's statistics
in the worker, which keeps the last answers."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.protocol.tables import StatsRequest
from orangecontrib.cloud.protocol.wire import PAYLOAD_HEADER, PAYLOAD_PICKLE, PICKLE_CONTENT_TYPE
from orangecontrib.cloud.server.errors import ApiError
from orangecontrib.cloud.server.jobs import get_jobs
from orangecontrib.cloud.server.ops.stats.columns import MissingTableError, StatsError
from orangecontrib.cloud.server.ops.stats.registration import KINDS, register_kinds
from orangecontrib.cloud.server.worker import worker_store

__all__ = ["compute_stats", "router"]

# Here, so that a worker that computes statistics has registered them too.
register_kinds()


def compute_stats(table: Any, request: StatsRequest) -> dict[str, Any]:
    """The statistics of ``table`` that ``request`` asks for (a ``dict``).
    Raises :class:`StatsError` for a request that doesn't fit the table."""
    return KINDS[request.kind](table, request)


#: Pickled answers kept in the worker: ``(table_id, request JSON)`` -> pickle.
_CACHE: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_CACHE_KEPT = 64
_cache_lock = threading.Lock()


def _stats_pickle(table_id: str, request_json: str) -> bytes | tuple[ErrorCode, str]:
    """The pickled answer, or the code and message of the error for an unknown
    table or a request that doesn't fit it."""
    try:
        with worker_store().reading(table_id) as table:
            if table is None:
                raise MissingTableError(table_id)
            return _answer(table_id, table, request_json)
    except MissingTableError as exc:
        return ErrorCode.NOT_FOUND, f"No table with ID '{exc}'."
    except StatsError as exc:
        return ErrorCode.BAD_REQUEST, str(exc)


def _answer(table_id: str, table: Any, request_json: str) -> bytes:
    """The pickled statistics of ``table``, kept for the next request."""
    store = worker_store()
    key = (table_id, request_json)
    with _cache_lock:
        for old in [k for k in _CACHE if k[0] not in store.tables]:
            del _CACHE[old]
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    data = dumps(compute_stats(table, StatsRequest.model_validate_json(request_json)))
    with _cache_lock:
        _CACHE[key] = data
        while len(_CACHE) > _CACHE_KEPT:
            _CACHE.popitem(last=False)
    return data


router = APIRouter()


@router.post("/tables/{table_id}/stats")
async def table_stats(table_id: str, body: StatsRequest, request: Request) -> Response:
    """Statistics on all rows of a table, as a pickled ``dict``."""
    manager = get_jobs(request)
    manager.table_info(table_id)
    data = await run_in_threadpool(
        manager.run_on_worker, _stats_pickle, table_id, body.model_dump_json()
    )
    if isinstance(data, tuple):
        raise ApiError(*data)
    return Response(
        content=data, media_type=PICKLE_CONTENT_TYPE, headers={PAYLOAD_HEADER: PAYLOAD_PICKLE}
    )
