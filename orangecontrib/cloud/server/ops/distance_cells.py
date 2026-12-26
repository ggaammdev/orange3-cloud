"""Looking at a distance matrix on the machine: ``GET /v1/distances/{id}`` and
``POST /v1/distances/{id}/cells``.

The first answers with what a widget has to know of all distances
(:class:`~orangecontrib.cloud.protocol.distances.MatrixInfo`): the least and the largest
one, whether some are infinite, and whether the matrix is symmetric. That reads the whole
matrix once, in tiles that the worker's threads share, and the worker remembers it.

The second answers with a part of the matrix: a page of distances, or averages of blocks
of them, in the order of the matrix or in one that an ``order_distances`` job made. An
average is of *all* distances in its block, divided by how many there are, so the smaller
blocks at the end are right too. The rows of the matrix are read one after another, with a
block's columns added up as they come: no copy of a part of the matrix is made.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from orangecontrib.cloud.protocol.distances import (
    ATTRIBUTE_NAMES,
    CellsRequest,
    ItemLabels,
    MatrixCells,
    MatrixInfo,
    n_blocks,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import ObjectKind
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.protocol.wire import PAYLOAD_HEADER, PAYLOAD_PICKLE, PICKLE_CONTENT_TYPE
from orangecontrib.cloud.server.errors import ApiError
from orangecontrib.cloud.server.jobs import JobManager, get_jobs
from orangecontrib.cloud.server.ops.heat_map import TEXT_ROWS, join_elided
from orangecontrib.cloud.server.ops.row_merging import Remembered
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import OperationError, worker_store

__all__ = ["distances_manager", "label_column", "matrix_cells", "matrix_info", "router"]

#: Side of the tiles that one thread goes through at a time.
TILE = 1024
#: What was found out about the last matrices, by their IDs.
_INFOS = Remembered(16)


def _in_threads(function: Callable, *arguments: Iterable) -> list:
    """``function`` of each of the ``arguments``, with the worker's threads. NumPy lets
    them run at the same time while it goes through an array."""
    with ThreadPoolExecutor(worker_threads()) as pool:
        return list(pool.map(function, *arguments))


def _extremes(part: np.ndarray, limit: float) -> tuple[float, float, bool]:
    """The least and the largest distance of a part of the matrix (NaN: it has none), but for
    those beyond ``limit``, and whether there are such ones."""
    least, largest = np.fmin.reduce(part, axis=None), np.fmax.reduce(part, axis=None)
    if not max(-least, largest) > limit:
        return least, largest, False
    part = part[np.abs(part) <= limit]
    if not len(part):
        return np.nan, np.nan, True
    return part.min(), part.max(), True


def _tile(matrix: np.ndarray, i: int, j: int, limit: float) -> tuple[float, float, bool, bool]:
    """The least and the largest distance of a tile above the diagonal and the one below
    that mirrors it, whether some are beyond ``limit``, and whether the tiles are the same (as
    ``DistMatrix.is_symmetric``)."""
    upper, lower = (matrix[a : a + TILE, b : b + TILE] for a, b in ((i, j), (j, i)))
    (*ends, beyond), (*others, also) = (_extremes(part, limit) for part in (upper, lower))
    least, largest = np.fmin(ends[0], others[0]), np.fmax(ends[1], others[1])
    return least, largest, beyond or also, bool(np.allclose(upper, lower.T))


def _labels(matrix: Any) -> tuple[list[str], str | None]:
    """The columns that can label the items, and the one that Orange's Distance Matrix
    takes first: the text column in the metas with the most different values, or the target."""
    if getattr(matrix, "axis", 1) == 0:
        return [ATTRIBUTE_NAMES], ATTRIBUTE_NAMES
    items = getattr(matrix, "row_items", None)
    if items is None or not hasattr(items, "domain"):
        return [], None
    domain = items.domain
    texts = [var for var in domain.metas if var.is_string]
    first = max(texts, key=lambda var: len(set(items.get_column(var))), default=domain.class_var)
    names = [var.name for var in (*domain.variables, *domain.metas)]
    return names, first.name if first is not None else None


def matrix_info(matrix: Any) -> MatrixInfo:
    """What a widget has to know of all distances of Orange's ``DistMatrix``."""
    values = np.asarray(matrix)
    n = len(values)
    if not n or values.shape != (n, n):
        raise OperationError(ErrorCode.BAD_REQUEST, "The distances aren't a square matrix.")
    corners = [(i, j) for i in range(0, n, TILE) for j in range(i, n, TILE)]
    # The sum of larger ones can be infinite. Orange's Euclidean distances to an infinite value
    # can be the largest number there is.
    limit = np.finfo(float).max / n**2
    least, largest, infinite, mirrored = zip(
        *_in_threads(lambda corner: _tile(values, *corner, limit), corners), strict=True
    )
    names, first = _labels(matrix)
    return MatrixInfo(
        n_items=n,
        axis="columns" if getattr(matrix, "axis", 1) == 0 else "rows",
        symmetric=all(mirrored),
        # NaN: without any known distance.
        least=np.nan_to_num(np.fmin.reduce(least)),
        largest=np.nan_to_num(np.fmax.reduce(largest)),
        infinite=any(infinite),
        zero_diagonal=bool(np.allclose(np.diagonal(values), 0)),
        label_columns=names,
        label=first,
    )


def label_column(matrix: Any, name: str) -> tuple[Callable[[np.ndarray], list[str]], Any, Any]:
    """The texts of items for the label ``name``, as a function of their indices, and the
    column's values and their least and largest one, if its values have colors."""
    names, _ = _labels(matrix)
    if name not in names:
        raise OperationError(ErrorCode.BAD_REQUEST, f"'{name}' can't label the distances.")
    if getattr(matrix, "axis", 1) == 0:
        columns = matrix.row_items.domain.attributes
        return (lambda items: [columns[i].name for i in items]), None, None
    var = matrix.row_items.domain[name]
    column = matrix.row_items.get_column(var)

    def texts(items: np.ndarray) -> list[str]:
        return [var.str_val(value) for value in column[items]]

    if not var.is_primitive():
        return texts, None, None
    column = column.astype(float)
    known = column[~np.isnan(column)]
    span = (float(known.min()), float(known.max())) if len(known) else None
    return texts, column, span


def _item_labels(
    matrix: Any, items: np.ndarray, request: CellsRequest, label: tuple | None
) -> ItemLabels | None:
    """The labels of ``items``, or of each block of them."""
    if request.numbers:
        label = (lambda some: [str(i + 1) for i in some]), None, None
    if label is None:
        return None
    texts, values, span = label
    if request.block == 1:
        return ItemLabels(texts(items), values if values is None else values[items], span)
    blocks = (items[i : i + request.block] for i in range(0, len(items), request.block))
    return ItemLabels([join_elided(texts(some[:TEXT_ROWS]), len(some)) for some in blocks])


def _averages(matrix: np.ndarray, rows: np.ndarray, columns: np.ndarray, block: int) -> np.ndarray:
    """The average of the distances in each block of ``block`` of the ``rows`` and
    ``columns`` (their indices, in the order in which they are shown)."""
    starts = np.arange(0, len(columns), block)
    counts = np.diff(np.append(starts, len(columns)))
    in_order = np.array_equal(columns, np.arange(columns[0], columns[0] + len(columns)))
    span = slice(int(columns[0]), int(columns[0]) + len(columns)) if in_order else columns

    def averages(first: int) -> np.ndarray:
        shown = rows[first : first + block]
        total = np.zeros(len(columns))
        for row in np.sort(shown):  # from the start of the memory to its end
            total += matrix[row][span]
        return np.add.reduceat(total, starts) / (counts * len(shown))

    return np.array(_in_threads(averages, range(0, len(rows), block)))


def matrix_cells(matrix: Any, request: CellsRequest, order: np.ndarray | None) -> MatrixCells:
    """The part of Orange's ``DistMatrix`` that ``request`` asks for. ``order``: the
    indices of the items in the order in which they are shown."""
    values = np.asarray(matrix)
    n = len(values)
    if max(request.rows[1], request.columns[1]) > n:
        message = f"The matrix has {n:,} rows and columns."
        raise OperationError(ErrorCode.BAD_REQUEST, message)
    if order is None:
        order = np.arange(n)
    rows, columns = order[slice(*request.rows)], order[slice(*request.columns)]
    if not len(rows) or not len(columns):
        cells = np.empty([n_blocks(len(part), request.block) for part in (rows, columns)])
    elif request.block == 1:
        cells = values[np.ix_(rows, columns)]
    else:
        cells = _averages(values, rows, columns, request.block)
    label = label_column(matrix, request.labels) if request.labels is not None else None
    row_labels, column_labels = (
        _item_labels(matrix, items, request, label) for items in (rows, columns)
    )
    return MatrixCells(cells, row_labels, column_labels)


# --------------------------------------------------------------------------
# In the worker
# --------------------------------------------------------------------------


def _info_json(object_id: str) -> str | tuple[ErrorCode, str]:
    """The answer to ``GET``, or the code and message of the error."""
    info = _INFOS.get((object_id,))
    if info is None:
        matrix = worker_store().objects.get(object_id)
        if matrix is None:
            return ErrorCode.NOT_FOUND, f"No object with ID '{object_id}'."
        try:
            info = matrix_info(matrix)
        except OperationError as exc:
            return exc.code, exc.message
        _INFOS.put((object_id,), info)
    return info.model_dump_json()


def _cells_pickle(object_id: str, request: CellsRequest) -> bytes | tuple[ErrorCode, str]:
    """The answer to ``POST``, or the code and message of the error."""
    objects = worker_store().objects
    for needed in (object_id, request.order):
        if needed is not None and needed not in objects:
            return ErrorCode.NOT_FOUND, f"No object with ID '{needed}'."
    matrix, order = objects.get(object_id), objects.get(request.order)
    if order is not None and (not isinstance(order, np.ndarray) or order.shape != (len(matrix),)):
        return ErrorCode.BAD_REQUEST, f"'{request.order}' isn't an order of these distances."
    try:
        return dumps(matrix_cells(matrix, request, order))
    except OperationError as exc:
        return exc.code, exc.message


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

router = APIRouter()


def distances_manager(request: Request, object_id: str) -> JobManager:
    """The job system, if ``object_id`` is a distance matrix."""
    manager = get_jobs(request)
    if manager.object_info(object_id).kind != ObjectKind.DISTANCES:
        raise ApiError(ErrorCode.BAD_REQUEST, f"'{object_id}' isn't a distance matrix.")
    return manager


@router.get("/distances/{object_id}", response_model=MatrixInfo)
async def get_matrix_info(object_id: str, request: Request) -> Response:
    """What a widget has to know of all distances."""
    manager = distances_manager(request, object_id)
    answer = await run_in_threadpool(manager.run_on_worker, _info_json, object_id)
    if isinstance(answer, tuple):
        raise ApiError(*answer)
    return Response(answer, media_type="application/json")


@router.post("/distances/{object_id}/cells")
async def get_matrix_cells(object_id: str, body: CellsRequest, request: Request) -> Response:
    """A part of the matrix, as a pickled ``MatrixCells``."""
    manager = distances_manager(request, object_id)
    answer = await run_in_threadpool(manager.run_on_worker, _cells_pickle, object_id, body)
    if isinstance(answer, tuple):
        raise ApiError(*answer)
    return Response(
        content=answer, media_type=PICKLE_CONTENT_TYPE, headers={PAYLOAD_HEADER: PAYLOAD_PICKLE}
    )
