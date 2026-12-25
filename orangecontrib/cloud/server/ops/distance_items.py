"""Ordering and picking the items of a distance matrix on the machine: the jobs
``order_distances`` and ``select_distances``.

``order_distances`` sorts the items as Orange's Distance Map does: by a hierarchical
clustering with average linkage (``dist_matrix_clustering``), and if asked, with the
leaves in the optimal order (``optimal_leaf_ordering``). The clustering needs memory next
to the matrix, which the job checks first, as Cloud Hierarchical Clustering does. The
optimal order takes minutes for a few thousand items, and eight times longer for twice as
many, so it has a limit (:data:`~orangecontrib.cloud.protocol.distances.MAX_ORDERED_LEAVES`).

The order stays on the machine: a widget names its positions, in requests for cells and in
the recipes of its selections, and never sends the items. The add-on gets the top of the
tree as lines to draw (:class:`~orangecontrib.cloud.protocol.distances.TreeTop`).

``select_distances`` makes a smaller matrix of the distances between some of the items,
as ``DistMatrix.submatrix`` does.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from orangecontrib.cloud.protocol.distances import (
    MAX_ORDERED_LEAVES,
    OrderDistancesParams,
    SelectDistancesParams,
    TreeTop,
    ordered_leaves_message,
    selection_too_large_message,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.server.ops.hclust import computed_linkage, ordered_leaves
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobCancelled, JobContext, OperationError, operation

__all__ = ["LINKAGE", "order_distances_operation", "select_distances_operation", "tree_top"]

#: The linkage of Orange's Distance Map.
LINKAGE = "average"
#: Rows of a selection that are copied between two checks for a cancel.
ROWS_AT_ONCE = 256


def _params(ctx: JobContext, model: type[BaseModel]) -> Any:
    """The job's params, checked."""
    try:
        return model.model_validate(ctx.params)
    except ValidationError as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc


def tree_top(linkage: np.ndarray, order: np.ndarray, most: int) -> TreeTop:
    """The ``most`` highest merges of SciPy's ``linkage`` as lines to draw, over items at
    the positions 0.5, 1.5, ... in ``order``. As in Orange's dendrogram, a cluster is in
    the middle between the two that it is made of."""
    n = len(order)
    centers, heights = np.empty(2 * n - 1), np.zeros(2 * n - 1)
    centers[order] = np.arange(n) + 0.5
    heights[n:] = linkage[:, 2]
    children = linkage[:, :2].astype(int)
    for cluster, (a, b) in enumerate(children.tolist(), start=n):
        centers[cluster] = (centers[a] + centers[b]) / 2
    # SciPy's merges go up: the last ones are the top of the tree.
    top = children[-most:]
    return TreeTop(centers[top], heights[top], heights[n:][-most:], n)


@operation(JobKind.ORDER_DISTANCES)
def order_distances_operation(ctx: JobContext) -> dict[str, Any]:
    """Sort the items of ``inputs["distances"]`` by clustering them (see the module's
    documentation).

    Params: :class:`~orangecontrib.cloud.protocol.distances.OrderDistancesParams`.
    Result: object ``order`` (the items' indices, an array), object ``tree`` (a
    ``TreeTop``) and values ``items``, ``digest`` (the same for the same order),
    ``memory_needed_bytes``, ``linkage_seconds`` and ``seconds``.
    """
    from scipy.cluster.hierarchy import leaves_list

    started = time.perf_counter()
    params = _params(ctx, OrderDistancesParams)
    matrix = ctx.object("distances")
    n, axis = len(matrix), "columns" if getattr(matrix, "axis", 1) == 0 else "rows"
    if params.ordered_leaves and n > MAX_ORDERED_LEAVES:
        raise OperationError(ErrorCode.BAD_REQUEST, ordered_leaves_message(n, axis))
    linkage, needed, seconds = computed_linkage(ctx, matrix, LINKAGE, axis)
    ordered = linkage
    if params.ordered_leaves:
        ctx.progress(0.3, f"Ordering the leaves of {n:,} {axis}")
        ordered = ordered_leaves(linkage, matrix)
        if ctx.cancelled:  # SciPy can't be stopped midway
            raise JobCancelled()
    order = leaves_list(ordered).astype(np.int64)
    ctx.progress(0.95, "Storing the order")
    ctx.add_object("order", order, description=f"Order of {n:,} {axis}")
    tree = tree_top(linkage, order, params.merges)
    ctx.add_object("tree", tree, description=f"The top of the tree of {n:,} {axis}")
    ctx.progress(1.0, "Ordered")
    return {
        "items": n,
        "digest": hashlib.sha256(order.tobytes()).hexdigest()[:16],
        "memory_needed_bytes": needed,
        "linkage_seconds": seconds,
        "seconds": time.perf_counter() - started,
    }


@operation(JobKind.SELECT_DISTANCES)
def select_distances_operation(ctx: JobContext) -> dict[str, Any]:
    """The distances between some of the items of ``inputs["distances"]``, as a smaller
    ``DistMatrix``.

    Params: :class:`~orangecontrib.cloud.protocol.distances.SelectDistancesParams`.
    Result: object ``distances`` and values ``items`` and ``labels`` (the names of the
    columns, between columns).
    """
    from Orange.misc import DistMatrix

    params = _params(ctx, SelectDistancesParams)
    matrix = ctx.object("distances")
    n, by_columns = len(matrix), getattr(matrix, "axis", 1) == 0
    if params.ranges[-1][1] > n:
        message = f"The matrix has {n:,} rows and columns."
        raise OperationError(ErrorCode.BAD_REQUEST, message)
    items = np.concatenate([np.arange(*positions) for positions in params.ranges])
    k, table = len(items), matrix.row_items
    # Between columns, the smaller matrix needs only their names.
    needed = 8 * k * k + (0 if by_columns else table_memory(table) * k // n)
    budget = make_room(ctx, needed)
    if needed > budget:
        message = selection_too_large_message(k, needed, budget)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    values, chosen = np.asarray(matrix), np.empty((k, k))
    for start in range(0, k, ROWS_AT_ONCE):
        ctx.check_cancelled()
        ctx.progress(0.9 * start / k, f"Copying the distances between {k:,} items")
        some = items[start : start + ROWS_AT_ONCE]
        chosen[start : start + len(some)] = values[some][:, items]
    table = _with_columns(table, items) if by_columns else table[items]
    chosen = DistMatrix(chosen, table, None, matrix.axis)
    axis = "columns" if by_columns else "rows"
    ctx.add_object(
        "distances", chosen, ObjectKind.DISTANCES, f"Selected distances between {k:,} {axis}"
    )
    labels = [var.name for var in table.domain.attributes] if by_columns else None
    return {"items": k, "labels": labels}


def _with_columns(table: Any, items: np.ndarray) -> Any:
    """No rows of ``table``, with only the features at ``items``, which label the matrix's
    columns. A copy of all rows would need memory for nothing."""
    from Orange.data import Domain

    domain = table.domain
    features = [domain.attributes[i] for i in items]
    return table[:0].transform(Domain(features, domain.class_vars, domain.metas))
