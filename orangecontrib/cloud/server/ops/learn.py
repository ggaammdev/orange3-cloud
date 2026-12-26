"""Training models on the machine: the ``fit`` job.

``fit`` gets a pickled Orange learner (part ``learner``, with any attached
preprocessors) and a table (input ``data``), trains the learner on all rows
of the table and keeps the model on the machine as object ``model``. The
add-on downloads it only when the user asks (``GET /v1/objects/{id}``); the
object's ``size_bytes`` says how big the download is.

* **A process of its own.** On Linux the learner trains in a process forked from the
  worker (:func:`.parallel.in_processes`), with all cores and the worker's table. So a
  cancelled training ends at once, also inside of scikit-learn, other jobs don't wait for
  Python's lock, and a training that runs out of memory doesn't take the machine's tables
  with it. The model comes back as a pickle, without the training rows and the columns that
  it shares with the table. If there isn't enough memory to read it, the job says so.
* **Learners inside a learner** get all cores too (:func:`.learners.use_all_cores`), and
  Stacking's folds are trained side by side (:mod:`.stacking`).
* **CN2 Rule Induction** can take hours. It says how far it is after each rule, and with the
  param ``most_seconds`` the job first finds out how long it takes (:mod:`.rule_time`).
"""

from __future__ import annotations

import mmap
import time
import traceback
from typing import Any, NamedTuple

import numpy as np

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.server.forked import ResultTooLarge
from orangecontrib.cloud.server.ops.learners import learner_name, resolved, train, use_all_cores
from orangecontrib.cloud.server.ops.model_files import TOO_LARGE_MESSAGE
from orangecontrib.cloud.server.ops.parallel import in_processes
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR
from orangecontrib.cloud.server.ops.rule_time import is_rule_learner, only_says
from orangecontrib.cloud.server.ops.stacking import train_folds
from orangecontrib.cloud.server.ops.viewer_data import for_viewers
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobCancelled, JobContext, OperationError, operation

__all__ = ["fit_operation"]

#: The share of the job's progress that Stacking's folds take, and that of all training.
FOLDS, TRAINED = 0.7, 0.98


class _RulesFound:
    """How far CN2 is: its process and the job's thread share two numbers."""

    def __init__(self, ctx: JobContext, learner: Any):
        self.ctx = ctx
        self.numbers = np.frombuffer(mmap.mmap(-1, 16), dtype=float)
        learner.set_progress_advance_callback(self._after_rule)

    def _after_rule(self, share: float) -> None:
        self.numbers += (share, 1)
        self.ctx.check_cancelled()  # for a training in a thread, which nothing else stops

    def text(self) -> str:
        share, rules = self.numbers
        return f": {rules:,.0f} rules for {share:.0%} of the rows"


class _Failed(NamedTuple):
    """What went wrong in a training."""

    message: str
    details: str


def _train(ctx: JobContext, learner: Any, data: Any, status: str, start: float) -> Any:
    """The model of ``learner`` for ``data``, trained in a process where that is possible."""
    trained = resolved(learner, data)
    found = _RulesFound(ctx, trained) if is_rule_learner(trained) else None

    def work(_: int) -> Any:
        try:
            return for_viewers(train(learner, data), data)
        except (JobCancelled, MemoryError):
            raise
        except Exception as exc:  # noqa: BLE001 - job runner: reported as the job's error
            message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            return _Failed(message, traceback.format_exc())

    def report(_done: int, _n: int) -> None:
        ctx.check_cancelled()
        if found is not None and found.numbers[1]:
            ctx.progress(start + (TRAINED - start) * found.numbers[0], status + found.text())

    shared = [data, *data.domain.variables, *data.domain.metas]
    part_bytes = MIN_PART_MEMORY_FACTOR * table_memory(data)
    try:
        [model] = in_processes(ctx, work, 1, report, part_bytes, shared=shared)
    except ResultTooLarge as exc:
        name, needed, free = learner_name(learner), exc.needed / 1e9, exc.free / 1e9
        message = TOO_LARGE_MESSAGE.format(name=name, needed=needed, free=free)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message) from exc
    if isinstance(model, _Failed):
        error = OperationError(ErrorCode.JOB_FAILED, model.message)
        raise error from RuntimeError(model.details)
    return model


@operation(JobKind.FIT)
def fit_operation(ctx: JobContext) -> dict[str, Any]:
    """Train ``parts["learner"]`` on ``inputs["data"]``.

    Result: object ``model`` and values ``rows``, ``learner`` (its name),
    ``model_type`` and ``training_seconds``, and for the learner of Feature as Predictor the
    ``intercept`` and ``coefficient`` of its function (``None`` without one). If it would take
    longer than the param ``most_seconds``, no object, and only ``rows``, ``learner`` and
    ``expected_seconds``.
    """
    from Orange.base import Learner
    from Orange.modelling.column import ColumnModel

    data = ctx.table("data")
    learner = ctx.parts.get("learner")
    if not isinstance(learner, Learner):
        raise OperationError(ErrorCode.BAD_REQUEST, "The job needs an Orange learner, 'learner'.")
    name = learner_name(learner)
    rows = len(data)
    status = f"Training {name} on {rows:,} rows"
    ctx.progress(0.0, status)
    ctx.check_cancelled()
    if (only := only_says(ctx, [learner], data, rows)) is not None:
        return only
    make_room(ctx, MIN_PART_MEMORY_FACTOR * table_memory(data))
    started = time.monotonic()
    use_all_cores(learner, data)
    in_folds = train_folds(ctx, learner, data, FOLDS)
    ctx.progress(FOLDS if in_folds else 0.0, status)
    model = _train(ctx, learner, data, status, FOLDS if in_folds else 0.0)
    seconds = time.monotonic() - started
    ctx.check_cancelled()
    ctx.progress(0.99, "Measuring the model")
    info = ctx.add_object(
        "model", model, ObjectKind.MODEL, description=f"{name} trained on {rows:,} rows"
    )
    ctx.progress(1.0, "Trained")
    values = {
        "rows": rows,
        "learner": name,
        "model_type": info.type,
        "training_seconds": seconds,
    }
    if isinstance(model, ColumnModel):
        for name in ("intercept", "coefficient"):
            number = getattr(model, name)
            values[name] = None if number is None else float(number)
    return values
