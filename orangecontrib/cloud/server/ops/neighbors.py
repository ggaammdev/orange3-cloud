"""How far each row of a table is from the nearest of some reference rows: the ``neighbors``
job of Cloud Neighbors, with the distances of Orange's Neighbors
(:mod:`.neighbor_distances`).

The distances of all rows stay on the machine (:mod:`~orangecontrib.cloud.protocol.neighbors`).
The step that gives the nearest rows takes them from there, so another number of neighbors
needs no new job. The rows that are reference rows themselves are found by their IDs, as in
Orange: rows keep theirs in all tables that were made from the same loaded table.

The work grows with the rows times the reference rows. The job times a small part of it
first. Work of more than :data:`MOST_SECONDS` is refused, and with the param ``most_seconds``
the job only says how long it would take if that is more, for the widget to tell the user.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, NeighborsParams, ObjectKind
from orangecontrib.cloud.protocol.neighbors import ReferenceDistances
from orangecontrib.cloud.server.ops.parallel import JobProgress, in_threads
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["MOST_SECONDS", "neighbors"]

#: Longer work is refused: two hours.
MOST_SECONDS = 7200.0
#: Longer work says how long it takes, in its status.
LONG_SECONDS = 60.0

TOO_LONG = (
    "Comparing {rows:,} rows with {references:,} reference rows would take {time} on this "
    "machine. Use fewer reference rows, for example with Cloud Data Sampler."
)
TOO_LARGE = (
    "The distances of {rows:,} rows to {references:,} reference rows need about {needed:.1f} GB "
    "of memory, but the machine has {free:.1f} GB free. Choose a larger machine size in Cloud "
    "settings, or use fewer rows or features."
)
OTHER_FEATURES = "Data and reference have different features"  # the message of Orange's widget
NO_FEATURES = "The data has no features to compare."
NO_ROWS = "{} has no rows."
UNDEFINED = {
    "cosine": "all features of a row are 0",
    "correlation": "a row has the same value in all features",
}
NO_DISTANCES = (
    "The rows have no such distance to the reference rows: it isn't defined where {}. Choose "
    "another distance."
)


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.BAD_REQUEST, message)


def _bytes_needed(data: Any, reference: Any, metric: str, threads: int) -> int:
    """The memory for the work, at most (measured)."""
    from orangecontrib.cloud.server.ops import neighbor_distances as distances

    n_columns = len(data.domain.attributes)
    learning = distances.learning_bytes(len(data), n_columns, metric)
    of_references = 3 * 8 * len(reference) * (n_columns + 1)
    at_once = 8 * (4 * distances.VALUES_AT_ONCE + 5 * distances.PAIRS_AT_ONCE)
    at_once += 4 * 8 * n_columns  # a row at least
    return max(learning, 5 * 8 * len(data)) + 9 * len(data) + of_references + threads * at_once


def _check(ctx: JobContext, data: Any, reference: Any, params: NeighborsParams) -> None:
    """Refuse tables that can't be compared, or not with the memory that is free."""
    features = data.domain.attributes
    if set(features) != set(reference.domain.attributes):
        raise _refuse(OTHER_FEATURES)
    if not features:
        raise _refuse(NO_FEATURES)
    for name, table in (("Data", data), ("Reference", reference)):
        if not len(table):
            raise _refuse(NO_ROWS.format(name))
    needed = _bytes_needed(data, reference, params.metric, worker_threads())
    free = make_room(ctx, needed)
    if needed > free:
        message = TOO_LARGE.format(
            rows=len(data), references=len(reference), needed=needed / 1e9, free=free / 1e9
        )
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


def _nearest(data: Any, reference: Any, params: NeighborsParams, run: JobProgress) -> Any:
    """What compares the rows, after learning from ``data``."""
    from Orange.data import Domain

    from orangecontrib.cloud.server.ops import neighbor_distances as distances

    measure = distances.MEASURES[params.metric](params.normalize)
    measure.learn(data, run.threads, run.progress(0.0, 0.1))
    # Orange's own way to the table's columns: other places, and other numbers of categories.
    features = data.domain.attributes
    references = reference.transform(Domain(features)).X
    distances.check_values(references, features)
    return distances.Nearest(measure, data.X, references)


def _some_parts(nearest: Any, run: JobProgress) -> tuple[list[slice], float]:
    """Do as many of the parts as there are cores, spread over the table. Gives the other
    parts, and how many seconds all of them take."""
    every = max(1, len(nearest.parts) // run.threads)
    timed, started = nearest.parts[::every][: run.threads], time.perf_counter()
    in_threads(nearest.find, timed, run.threads, run.progress(0.1, 0.1))
    seconds = (time.perf_counter() - started) * len(nearest.parts) / len(timed)
    return [part for part in nearest.parts if part not in timed], seconds


@operation(JobKind.NEIGHBORS)
def neighbors(ctx: JobContext) -> dict[str, Any]:
    """Find how far the rows of ``inputs["data"]`` are from the nearest of those of
    ``inputs["reference"]``, with :class:`NeighborsParams`. The result is the object
    ``distances``, a :class:`ReferenceDistances`, and the values ``rows``, ``references``,
    ``excluded`` (rows that are references), ``undefined`` (other rows without a distance),
    ``imputed``, ``as_numbers``, ``left_out`` and ``expected_seconds``. There is no object if
    all rows are references, or if the work would take more than ``most_seconds``. Then only
    the first three values are there, and the last one for the long work."""
    data, reference = ctx.table("data"), ctx.table("reference")
    try:
        params = NeighborsParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise _refuse(str(exc)) from exc
    _check(ctx, data, reference, params)
    rows, references = len(data), len(reference)
    is_reference = np.isin(data.ids, reference.ids)
    excluded = int(np.count_nonzero(is_reference))
    values: dict[str, Any] = {"rows": rows, "references": references, "excluded": excluded}
    if excluded == rows:
        return values

    run = JobProgress(ctx, f"Comparing {rows:,} rows with {references:,} reference rows")
    nearest = _nearest(data, reference, params, run)
    left, seconds = _some_parts(nearest, run)
    if seconds > MOST_SECONDS:
        time_ = rough_duration(seconds)
        raise _refuse(TOO_LONG.format(rows=rows, references=references, time=time_))
    if params.most_seconds is not None and seconds > params.most_seconds:
        return values | {"expected_seconds": seconds}
    if seconds > LONG_SECONDS:
        run.status += f", {rough_duration(seconds)}"
    in_threads(nearest.find, left, run.threads, run.progress(0.1, 0.95))

    found = ReferenceDistances(nearest.distances, is_reference)
    undefined = int(np.count_nonzero(np.isnan(found.distances) & ~is_reference))
    if undefined == found.n_others:
        reason = UNDEFINED["cosine" if params.metric == "cosine" else "correlation"]
        raise _refuse(NO_DISTANCES.format(reason))
    ctx.check_cancelled()
    ctx.add_object("distances", found, ObjectKind.OTHER, f"Distances to {references:,} rows")
    measure = nearest.measure
    discrete = [var.name for var in data.domain.attributes if var.is_discrete]
    return values | {
        "undefined": undefined,
        "imputed": measure.imputes and nearest.missing,
        "as_numbers": discrete if measure.as_numbers else [],
        "left_out": measure.left_out,
        "expected_seconds": seconds,
    }
