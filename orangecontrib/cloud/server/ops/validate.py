"""How well learners do on the rows that they are trained on, and on others: the ``validate``
job, for Cloud Parameter Fitter.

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

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ValidateParams, ValidateResult
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server.ops.evaluate import check_learners, score
from orangecontrib.cloud.server.ops.learners import learner_name
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR, Key, Run, run_parts
from orangecontrib.cloud.server.ops.prepared_rows import refuse
from orangecontrib.cloud.server.ops.rule_time import only_says
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["Validation", "folds_of", "rows_with_target", "validate_operation"]

#: The part of a learner that is trained on all rows. The folds have the numbers from 1 on.
ALL_ROWS = 0

#: Row numbers; ``None`` for all rows.
Rows = np.ndarray | None


def rows_with_target(table: Any) -> Rows:
    """The rows of ``table`` that have a target value."""
    known = np.isfinite(table.Y)
    return None if known.all() else np.flatnonzero(known)


def folds_of(target: np.ndarray, class_var: Any, k: int) -> list[tuple[Any, Any]]:
    """The rows to train on and those to predict in each of the ``k`` folds that Orange's
    Parameter Fitter makes for rows with these values of the ``target``."""
    from Orange.data import Domain, Table
    from Orange.evaluation import CrossValidation

    only_target = Table.from_numpy(Domain([], class_var), np.empty((len(target), 0)), target)
    return CrossValidation(k=k).get_indices(only_target)


class Validation(Run):
    """The learners of a job, scored as soon as their parts are done. Here all of them have the
    same table and folds; override :meth:`table` and :meth:`folds` for others."""

    def __init__(self, ctx: JobContext, data: Any, learners: Sequence[Any], names: list[str]):
        super().__init__(
            data=data,
            test_data=None,
            indices=None,
            learners=[dumps(learner) for learner in learners],
            names=names,
            alike=True,  # one learner with several values of a parameter
        )
        self.ctx = ctx
        self.rows = rows_with_target(data)
        #: For each learner: its score on its training data, and cross-validated.
        self.scores: list[tuple[float | None, float | None] | None] = [None] * len(learners)
        self._folds: list[tuple[Any, Any]] = []

    def split(self, k: int) -> None:
        """Make the ``k`` folds, or refuse the data."""
        target = self.data.Y if self.rows is None else self.data.Y[self.rows]
        if len(target) < k:
            raise refuse(f"At least {k} instances are needed.")
        class_var = self.data.domain.class_var
        if class_var.is_discrete and len(np.unique(target)) < 2:
            raise refuse("All rows have the same target value, so there is nothing to predict.")
        folds = folds_of(target, class_var, k)
        if self.rows is not None:
            folds = [(self.rows[train], self.rows[test]) for train, test in folds]
        self._folds = folds

    def table(self, learner_i: int) -> Any:
        """The table for a learner. Its columns are those of ``data``."""
        return self.data

    def folds(self, learner_i: int) -> list[tuple[Any, Any]]:
        """The rows to train on and those to predict, for each fold of a learner."""
        return self._folds

    def keys(self) -> list[Key]:
        """All parts, those of one learner after those of the other. The part with all rows,
        which takes longest and needs the most memory, comes first."""
        return [
            (fold, i)
            for i in range(len(self.learners))
            for fold in range(ALL_ROWS, len(self.folds(i)) + 1)
        ]

    # Called for the parts

    def tables(self, fold: int, learner_i: int) -> tuple[Any, Any]:
        """The tables that a part trains on and predicts."""
        table = self.table(learner_i)
        if fold == ALL_ROWS:
            table = table if self.rows is None else table[self.rows]
            return table, table
        train, test = self.folds(learner_i)[fold - 1]
        return table[train], table[test]

    def fold_name(self, fold: int) -> str:
        """What the job's status calls the fold."""
        return "all rows" if fold == ALL_ROWS else f"fold {fold}"

    def part_done(self, key: Key) -> None:
        """Score the learner if all of its parts are done. Its last ones may have ended at the
        same moment: then the first call scores it."""
        i, folds = key[1], self.folds(key[1])
        parts = [self.parts.get((fold, i)) for fold in range(len(folds) + 1)]
        for part in parts:
            if part is not None and part.failed is not None:
                raise OperationError(ErrorCode.JOB_FAILED, f"{self.names[i]}: {part.failed}")
        if self.scores[i] is not None or any(part is None for part in parts):
            return
        tested = np.concatenate([test for _, test in folds])
        self.scores[i] = (
            self._score(i, [ALL_ROWS], self.rows),
            self._score(i, range(1, len(folds) + 1), tested),
        )
        self.ctx.found({"scores": list(self.scores)})

    def _score(self, learner_i: int, folds: Sequence[int], rows: Rows) -> float | None:
        """The score of the predictions for ``rows`` in these ``folds``, which go then."""
        from Orange.evaluation import Results

        parts = [self.parts.pop((fold, learner_i)) for fold in folds]
        target = self.table(learner_i).Y
        probabilities = None
        if parts[0].probabilities is not None:
            probabilities = np.concatenate([part.probabilities for part in parts])[None]
        results = Results(
            domain=self.data.domain,
            actual=target if rows is None else target[rows],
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
    run = Validation(ctx, data, learners, names)
    run.split(params.folds)
    rows = len(data) if run.rows is None else len(run.rows)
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
