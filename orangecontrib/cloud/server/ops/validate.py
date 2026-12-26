"""How well learners do on the rows that they are trained on, and on others: the ``validate``
job, for Cloud Parameter Fitter (:mod:`.permute` uses its :class:`Validation` too).

``validate`` gets pickled Orange learners (part ``learners``) and a table (input ``data``). It
gives two scores for each learner, with the scorer that Orange's Parameter Fitter uses for the
target: the area under the ROC curve (AUC), or R² for a numeric one.

* **Trained on all rows,** and scored on the same rows.
* **Cross-validated,** with the folds of Orange's widget: ``CrossValidation(k)``, so stratified
  and with its default seed, 0. All rows' predictions are scored together.

**Parts.** Every learner × fold is a part, and so is every learner on all rows (:mod:`.parts`).
They run side by side, one learner's after the other's. When a learner's last part is done, it
is scored and its predictions go, so many learners need no more memory than a few. The add-on
gets the scores at once (``JobInfo.values``), also those before an error or a cancel.

**Rows without a target value** are left out before the folds are made, as in Orange's Test &
Score. Its Parameter Fitter keeps them: then it stops with an error, or, if the target has two
values, takes them for rows with the first one.

:class:`Validation` can also give each learner a table and folds of its own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ValidateParams, ValidateResult
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server.ops.evaluate import (
    cells_per_row,
    check_learners,
    predictions_bytes,
    score,
    scoring_bytes,
)
from orangecontrib.cloud.server.ops.folds import (
    Folds,
    make_folds,
    rows_with_target,
    target_of,
    these,
)
from orangecontrib.cloud.server.ops.learners import learner_name
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR, Key, Run, run_parts
from orangecontrib.cloud.server.ops.prepared_rows import refuse
from orangecontrib.cloud.server.ops.rule_time import only_says
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["Validation", "validate_operation"]

#: The part of a learner that is trained on all rows. The folds have the numbers from 1 on.
ALL_ROWS = 0


class Validation(Run):
    """The learners of a job, scored as soon as their parts are done, with ``k`` folds. Here all
    of them have the same table and folds; override :meth:`table` and :meth:`folds` for others."""

    def __init__(self, ctx: JobContext, data: Any, learners: list[bytes], names: list[str], k: int):
        super().__init__(
            data=data,
            test_data=None,
            indices=None,
            learners=learners,
            names=names,
            alike=True,  # one learner, with several values of a parameter or several targets
        )
        self.ctx = ctx
        self.k = k
        self.rows = rows_with_target(data)
        #: The target values of these rows.
        self.known = target_of(data, self.rows)
        if len(self.known) < k:
            raise refuse(f"At least {k} instances are needed.")
        self._folds = self.folds_for(self.known)
        #: A learner's predictions, for all rows twice, are put together when they are scored.
        #: Its last parts run next to the first ones of others.
        at_once = 1 + math.ceil(worker_threads() / (k + 1))
        class_var, rows = data.domain.class_var, len(self.known)
        predictions = predictions_bytes(class_var, rows, 2 * at_once + 1)
        self.result_bytes = predictions + scoring_bytes(rows, cells_per_row(class_var))
        #: For each learner: its score on its training data, and cross-validated.
        self.scores: list[tuple[float | None, float | None] | None] = [None] * len(learners)

    def folds_for(self, target: np.ndarray) -> Folds:
        """The folds that Orange's widget makes when the rows with a target value have these."""
        from Orange.evaluation import CrossValidation

        return make_folds(CrossValidation(k=self.k), target, self.data.domain.class_var, self.rows)

    def table(self, learner_i: int) -> Any:
        """The table for a learner. Its columns are those of ``data``."""
        return self.data

    def folds(self, learner_i: int) -> Folds:
        """The rows to train on and those to predict, for each fold of a learner."""
        return self._folds

    def keys(self) -> list[Key]:
        """All parts, those of one learner after those of the other. The part with all rows,
        which takes longest and needs the most memory, comes first."""
        return [
            (fold, i) for i in range(len(self.learners)) for fold in range(ALL_ROWS, self.k + 1)
        ]

    # Called for the parts

    def tables(self, fold: int, learner_i: int) -> tuple[Any, Any]:
        """The tables that a part trains on and predicts."""
        table = self.table(learner_i)
        if fold == ALL_ROWS:
            table = these(table, self.rows)
            return table, table
        train, test = self.folds(learner_i)[fold - 1]
        return table[train], table[test]

    def fold_name(self, fold: int) -> str:
        """What the job's status calls the fold."""
        return "all rows" if fold == ALL_ROWS else f"fold {fold}"

    def part_done(self, key: Key) -> None:
        """Score the learner if all of its parts are done. Its last ones may have ended at the
        same moment: then the first call scores it."""
        i, folds = key[1], range(ALL_ROWS + 1, self.k + 1)
        parts = [self.parts.get((fold, i)) for fold in (ALL_ROWS, *folds)]
        for part in parts:
            if part is not None and part.failed is not None:
                raise OperationError(ErrorCode.JOB_FAILED, f"{self.names[i]}: {part.failed}")
        if self.scores[i] is not None or any(part is None for part in parts):
            return
        target = self.table(i).Y
        tested = np.concatenate([test for _, test in self.folds(i)])
        self.scores[i] = (
            self._score(i, [ALL_ROWS], these(target, self.rows)),
            self._score(i, folds, target[tested]),
        )
        self.ctx.found(self.found())

    def found(self) -> dict[str, Any]:
        """The job's values so far (``JobInfo.values``)."""
        return {"scores": list(self.scores)}

    def _score(self, learner_i: int, folds: Sequence[int], actual: np.ndarray) -> float | None:
        """The score of the predictions in these ``folds``, which go then."""
        from Orange.evaluation import Results

        parts = [self.parts.pop((fold, learner_i)) for fold in folds]
        probabilities = None
        if parts[0].probabilities is not None:
            probabilities = np.concatenate([part.probabilities for part in parts])[None]
        results = Results(
            domain=self.data.domain,
            actual=actual,
            predicted=np.concatenate([np.ravel(part.predicted) for part in parts])[None],
            probabilities=probabilities,
            score_by_folds=False,
        )
        return score(self.scorer, results)

    @property
    def scorer(self) -> type:
        """Orange's scorer for the target."""
        from Orange.evaluation import AUC, R2

        return AUC if self.data.domain.has_discrete_class else R2


@operation(JobKind.VALIDATE)
def validate_operation(ctx: JobContext) -> dict[str, Any]:
    """Score ``parts["learners"]`` on ``inputs["data"]``, with :class:`ValidateParams` (see the
    module's documentation). The values are a :class:`ValidateResult`, or what
    :func:`~.rule_time.only_says` says."""
    try:
        params = ValidateParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc
    data = ctx.table("data")
    learners = check_learners(ctx.parts.get("learners"))
    names = params.names or [learner_name(learner) for learner in learners]
    if len(names) != len(learners):
        raise refuse("The job needs a name for each learner.")
    if data.domain.class_var is None:
        raise refuse("The data has no target variable.")
    ctx.progress(0.0, f"Splitting {len(data):,} rows into {params.folds} folds")
    run = Validation(ctx, data, [dumps(learner) for learner in learners], names, params.folds)
    rows = len(run.known)
    if (only := only_says(ctx, learners, data, rows, params.folds)) is not None:
        return only
    keys = run.keys()
    ctx.progress(0.0, f"Training on {rows:,} rows")
    schedule = run_parts(ctx, run, keys, MIN_PART_MEMORY_FACTOR * table_memory(data))
    ctx.check_cancelled()
    ctx.progress(1.0, "Scored")
    return ValidateResult(
        rows=rows,
        rows_without_target=len(data) - rows,
        scorer=run.scorer.__name__,
        scores=run.scores,
        parts=len(keys),
        parallel=schedule.parallel,
        threads_per_part=schedule.threads_per_part,
        part_memory_bytes=[schedule.part_memory.get(i, 0) for i in range(len(learners))],
        parts_run_again=schedule.run_again,
    ).model_dump(mode="json")
