"""Normalized and inverted distances: the ``transform_distances`` job, which makes a second
matrix as Orange's Distance Transformation does.

The formulas are Orange's. They need the least and the largest distance of the whole matrix,
so the job goes through it in turns: once to find these (for an interval), once to normalize,
and once more to invert if that needs the largest of the normalized distances. Each turn works
on blocks of rows that fit into a processor's cache, on all cores.

A missing distance stays missing, and the least and the largest are those of the others.
Orange's "max(X) - X" loses all distances then, because its largest one is missing too.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.distances import (
    TransformDistancesParams,
    second_matrix_too_large_message,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind
from orangecontrib.cloud.server.ops.parallel import JobProgress, Report, in_threads
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["transform_distances_operation", "transformed"]

#: About how many distances a thread works on at a time (2 MB).
CELLS_AT_ONCE = 2**18
#: The ends of the intervals.
INTERVALS = {"unit": (0, 1), "symmetric": (-1, 1)}

_Change = Callable[[np.ndarray], np.ndarray]


def _same(x: np.ndarray) -> np.ndarray:
    return x


def _to_interval(least: float, largest: float, ends: tuple[int, int]) -> _Change:
    """Orange's ``scale`` for a part of a matrix with this ``least`` and ``largest`` value."""
    low, high = ends
    width = largest - least
    if width == 0:
        return lambda x: np.clip(x, low, high)
    return lambda x: (-least + x) / width * (high - low) + low


def _inverse(inversion: str, largest: float) -> _Change:
    """Orange's inversions; ``largest`` is that of all values."""
    return {
        "none": _same,
        "negative": lambda x: -x,
        "one_minus": lambda x: 1 - x,
        "largest_minus": lambda x: largest - x,
        "reciprocal": lambda x: 1 / x,
    }[inversion]


class Seen(NamedTuple):
    """What a turn saw of all values: the least and the largest, but for missing ones, and how
    many are infinite and missing."""

    least: float
    largest: float
    infinite: int
    missing: int


def _each_block(block: Callable[[slice], np.ndarray], n: int, threads: int, report: Report) -> Seen:
    """Calls ``block(rows)`` with a slice for each block of the ``n`` rows, and says what the
    values that it returns are."""
    size = max(1, CELLS_AT_ONCE // max(n, 1))
    starts = range(0, n, size)
    found = np.empty((4, len(starts)))

    def one(start: int) -> None:
        with np.errstate(all="ignore"):  # 1/0 and what comes of infinite distances
            values = block(slice(start, start + size))
            found[:, start // size] = (
                np.fmin.reduce(values, axis=None),
                np.fmax.reduce(values, axis=None),
                np.count_nonzero(np.isinf(values)),
                np.count_nonzero(np.isnan(values)),
            )

    in_threads(one, starts, threads, report)
    return Seen(
        float(np.fmin.reduce(found[0])),
        float(np.fmax.reduce(found[1])),
        int(found[2].sum()),
        int(found[3].sum()),
    )


def transformed(
    matrix: np.ndarray, params: TransformDistancesParams, job: JobProgress
) -> tuple[np.ndarray, Seen]:
    """The new values of ``matrix``, as Orange's Distance Transformation computes them, and
    what they are."""
    values = np.asarray(matrix)
    new = np.empty(values.shape)
    n, threads = len(values), job.threads
    normalize: _Change = _same
    if params.normalization in INTERVALS:
        seen = _each_block(lambda some: values[some], n, threads, job.progress(0.0, 0.2))
        with np.errstate(all="ignore"):
            ends = INTERVALS[params.normalization]
            normalize = _to_interval(seen.least, seen.largest, ends)
    elif params.normalization == "sigmoid":

        def normalize(x: np.ndarray) -> np.ndarray:
            return 1 / (1 + np.exp(-x))

    needs_largest = params.inversion == "largest_minus"
    invert = _same if needs_largest else _inverse(params.inversion, np.nan)

    def fill(some: slice) -> np.ndarray:
        new[some] = invert(normalize(values[some]))
        return new[some]

    seen = _each_block(fill, n, threads, job.progress(0.2, 0.7 if needs_largest else 1.0))
    if needs_largest:
        turn_around = _inverse(params.inversion, seen.largest)

        def invert_in_place(some: slice) -> np.ndarray:
            new[some] = turn_around(new[some])
            return new[some]

        seen = _each_block(invert_in_place, n, threads, job.progress(0.7, 1.0))
    return new, seen


@operation(JobKind.TRANSFORM_DISTANCES)
def transform_distances_operation(ctx: JobContext) -> dict[str, Any]:
    """Normalize and invert the distances of ``inputs["distances"]`` (see the module's
    documentation).

    Params: :class:`~orangecontrib.cloud.protocol.distances.TransformDistancesParams`.
    Result: object ``distances``, a new ``DistMatrix`` between the same items, and values
    ``items``, ``infinite`` and ``missing`` (how many distances are), ``memory_needed_bytes``
    and ``seconds``.
    """
    from Orange.misc import DistMatrix

    started = time.perf_counter()
    try:
        params = TransformDistancesParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    matrix = ctx.object("distances")
    n, axis = len(matrix), "columns" if getattr(matrix, "axis", 1) == 0 else "rows"
    needed = 8 * int(np.prod(matrix.shape))
    budget = make_room(ctx, needed)
    if needed > budget:
        message = second_matrix_too_large_message(n, axis, needed, budget)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    job = JobProgress(ctx, f"Transforming the distances between {n:,} {axis}")
    new, seen = transformed(matrix, params, job)
    ctx.add_object(
        "distances",
        DistMatrix(new, matrix.row_items, matrix.col_items, matrix.axis),
        ObjectKind.DISTANCES,
        f"Transformed distances between {n:,} {axis}",
    )
    return {
        "items": n,
        "infinite": seen.infinite,
        "missing": seen.missing,
        "memory_needed_bytes": needed,
        "seconds": time.perf_counter() - started,
    }
