"""Places the rows of a table in a few dimensions, so that rows that are near each other stay
near: the ``manifold`` job of Cloud Manifold Learning.

It prepares all rows as Orange's Manifold Learning does, with Orange's own code: a column for each
value of a categorical feature, and missing values as the column's mean. Then one of the methods
of :mod:`.manifold_methods` and :mod:`.graph_embeddings` places them.

**Before that,** the job checks that the work fits into the memory
(:func:`~orangecontrib.cloud.protocol.memory.embedding_memory_bytes`), and how long it will take.
Work of more than two hours is refused. With the param ``most_seconds`` the job only says how long
it would take if that is more, for the widget to tell the user.

The result stays on the machine, see :mod:`~orangecontrib.cloud.protocol.recipes.embedding`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.linalg import LinAlgError
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ManifoldParams, ObjectKind
from orangecontrib.cloud.protocol.memory import embedding_memory_bytes, embedding_too_large_message
from orangecontrib.cloud.server.ops.eigenvectors import NotFound
from orangecontrib.cloud.server.ops.graph_embeddings import Isomap, LocallyLinear, Spectral
from orangecontrib.cloud.server.ops.manifold_methods import MDS, TSNE, Method, Undefined
from orangecontrib.cloud.server.ops.parallel import JobProgress
from orangecontrib.cloud.server.ops.prepared_rows import (
    NO_VALUES,
    check_rows,
    check_values,
    n_columns,
    refuse,
)
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["METHODS", "manifold"]

METHODS: dict[str, type[Method]] = {
    "tsne": TSNE,
    "mds": MDS,
    "isomap": Isomap,
    "lle": LocallyLinear,
    "spectral": Spectral,
}

SPARSE = "Sparse data is not supported."  # the message of Orange's widget
CONSTANT = "All rows have the same values, so they can't be told apart."
TOO_FEW_ROWS = "{} components need at least {} rows."
TOO_FEW_COLUMNS = (
    "{} components need at least as many columns with different values, but the table has only "
    "{}. A categorical one counts once for each of its values."
)
TOO_LONG = (
    "{name} would take {{time}} for {rows:,} rows with {columns:,} columns on this machine. Use "
    "a larger machine, another method or fewer rows (Cloud Data Sampler)."
)
NO_PLACES = (
    "The method finds no places for these rows: their neighbors don't tell enough about them. "
    "Choose more neighbors, or another method."
)
NO_END = (
    "The search for the places didn't end within the {:,} iterations. Set more of them, or "
    "choose more neighbors."
)


def _check_memory(ctx: JobContext, params: ManifoldParams, name: str, table: Any) -> None:
    """Fail with ``payload_too_large`` if there isn't enough memory."""
    needed = embedding_memory_bytes(params, len(table), n_columns(table))
    free = make_room(ctx, needed)
    if needed > free:
        message = embedding_too_large_message(name, len(table), needed, free)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


def _prepared(table: Any) -> np.ndarray:
    """The rows' values as Orange's widget embeds them."""
    from Orange.data import Domain
    from Orange.projection import SpectralEmbedding

    features = table.transform(Domain(table.domain.attributes))
    try:
        # The preparation is the same for all methods.
        return SpectralEmbedding().preprocess(features).X
    except ValueError as exc:  # no column is left
        raise refuse(NO_VALUES) from exc


@operation(JobKind.MANIFOLD)
def manifold(ctx: JobContext) -> dict[str, Any]:
    """Place the rows of ``inputs["data"]``, with :class:`ManifoldParams`. The result is the
    object ``embedding``, an array of rows and components, and the values ``rows``,
    ``expected_seconds`` and, by the method, ``groups`` (how many parts of the graph have no
    connection between them), ``undetermined`` (other embeddings fit as well) and ``not_placed``
    (rows without a place). Or only the first two, if it would take more than
    ``most_seconds``."""
    table = ctx.table("data")
    try:
        params = ManifoldParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc
    check_rows(table)
    if table.is_sparse():
        raise refuse(SPARSE)
    n_rows, n_components = len(table), params.n_components
    method = METHODS[params.method](params)
    if n_rows < n_components + 2:
        raise refuse(TOO_FEW_ROWS.format(n_components, n_components + 2))
    ctx.progress(0.0, f"Preparing {n_rows:,} rows")
    if check_values(ctx, table, "The rows can't be compared").constant.all():
        raise refuse(CONSTANT)
    try:
        method.check(n_rows)
        _check_memory(ctx, params, method.name, table)
        X = _prepared(table)
        if X.shape[1] < n_components:
            raise refuse(TOO_FEW_COLUMNS.format(n_components, X.shape[1]))
        ctx.check_cancelled()
        run = JobProgress(ctx, f"{method.name}: {n_rows:,} rows")
        method.get_ready(X, run)
        values = {"rows": n_rows, "expected_seconds": method.seconds}
        too_long = TOO_LONG.format(name=method.name, rows=n_rows, columns=X.shape[1])
        if run.only_says(method.seconds, params.most_seconds, too_long):
            return values
        embedding = method.embed(run)
    except Undefined as exc:
        raise refuse(str(exc)) from exc
    except LinAlgError as exc:
        raise refuse(NO_PLACES) from exc
    except NotFound as exc:
        # The other methods have no number of iterations that the user can set.
        raise refuse(
            NO_END.format(params.max_iter) if params.method == "lle" else NO_PLACES
        ) from exc
    ctx.check_cancelled()
    ctx.add_object("embedding", embedding, ObjectKind.OTHER, f"Embedding ({method.name})")
    return values | method.values
