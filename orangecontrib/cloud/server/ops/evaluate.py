"""Evaluating learners on the machine: the ``evaluate`` job.

``evaluate`` gets pickled Orange learners (part ``learners``, a list) and a
table (input ``data``; with ``params["method"] == "test_on_test_data"`` also
input ``test_data``). It runs cross-validation (``folds``, ``stratified``)
or tests on the test data, the way Orange's Test & Score does (the same
splits: ``CrossValidation(k, stratified, random_state=42)``), on all rows that
have a target value. As in Orange, the others are removed first, from the data
and the test data, and the values ``rows_without_target`` and
``test_rows_without_target`` say how many. The row indices in the results are
those of the whole table.

**Parallelism.** Every learner × fold is a part, its own Dask task, in the
worker that holds the table (:mod:`.parts`). On Linux the parts run in
processes forked from the worker, which share the table copy-on-write. They
run side by side as far as the worker's threads and memory allow. The values
``parallel``, ``threads_per_part``, ``part_memory_bytes``, ``processes`` and
``parts_run_again`` report how.

**Memory.** With many classes, the learners' predictions can be much larger than the data. So
each part's go to their place in the result when it is done, and the job refuses if the result
and the scores don't fit (:func:`predictions_bytes`, :func:`scoring_bytes`).

**Result.** An Orange ``Results`` object is assembled on the machine and
stored as object ``results`` (kind ``results``; its ``size_bytes`` is the
download size). The values hold the scores, computed with
``Orange.evaluation.scoring`` on all rows like Orange's Test & Score: per
learner for the average over classes (key ``""``) and, for a categorical
target, for each target class (one against the rest). Each score takes one core, and with
many rows seconds, so processes compute them side by side.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Sequence
from operator import attrgetter
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server.ops.folds import (
    Rows,
    count,
    make_folds,
    rows_with_target,
    target_of,
    these,
)
from orangecontrib.cloud.server.ops.learners import learner_name
from orangecontrib.cloud.server.ops.model_columns import few_names, missing_columns
from orangecontrib.cloud.server.ops.parallel import JobProgress, Report, in_processes
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR, Key, Run, run_parts
from orangecontrib.cloud.server.ops.prepared_rows import refuse
from orangecontrib.cloud.server.ops.rule_time import only_says
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    operation,
)

__all__ = [
    "CROSS_VALIDATION",
    "RANDOM_STATE",
    "TEST_ON_TEST_DATA",
    "Evaluation",
    "cells_per_row",
    "check_learners",
    "evaluate_operation",
    "predictions_bytes",
    "results_one_vs_rest",
    "score",
    "score_results",
    "scoring_bytes",
    "usable_scorers",
]

log = logging.getLogger(__name__)

CROSS_VALIDATION = "cross_validation"
TEST_ON_TEST_DATA = "test_on_test_data"

#: The seed of Orange's Test & Score widget, so the folds are the same.
RANDOM_STATE = 42

#: Orange's widget says so, and doesn't stratify the folds then.
CANT_STRATIFY = (
    "Can't run stratified {}-fold cross validation; the least common class has only {} instances."
)

MISSING_COLUMNS = (
    "The test data hasn't all columns that the models are trained on. They count as missing "
    "values: {}."
)

#: Scores per target class only for targets with at most this many values.
MAX_TARGET_SCORES = 50
#: Fewer rows than this, counted once for each score, are scored at once: starting the
#: processes would take longer than they save.
SPLIT_SCORES_FROM = 5_000_000
#: The memory for one score, in copies of the learner's predictions and probabilities
#: (measured with 2, 5 and 20 classes: at most 4.9).
SCORE_COPIES = 5


# --------------------------------------------------------------------------
# Scores (as Orange's Test & Score computes them, without its Qt code)


def usable_scorers(domain: Any) -> list[type]:
    """Orange's scorers for the domain's target, in Test & Score's order."""
    from Orange.evaluation import scoring

    if domain is None or domain.class_var is None:
        return []
    candidates = [
        s
        for s in scoring.Score.registry.values()
        if s.is_scalar
        and not s.__dict__.get("abstract")
        and s.is_compatible(domain)
        and s.class_types
    ]
    return sorted(candidates, key=attrgetter("priority"))


def results_one_vs_rest(results: Any, pos_index: int) -> Any:
    """``results`` as a binary problem: class ``pos_index`` against the rest
    (Orange's Test & Score does the same for a chosen target class)."""
    from Orange.data import DiscreteVariable, Domain
    from Orange.evaluation import Results
    from Orange.preprocess.transformation import Indicator

    res = Results()
    res.actual = results.actual == pos_index
    res.predicted = results.predicted == pos_index
    if results.probabilities is not None:
        c = results.probabilities.shape[2]
        neg = [i for i in range(c) if i != pos_index]
        pos_prob = results.probabilities[:, :, [pos_index]]
        neg_prob = np.sum(results.probabilities[:, :, neg], axis=2, keepdims=True)
        res.probabilities = np.dstack((neg_prob, pos_prob))
    else:
        res.probabilities = None
    res.folds = results.folds
    res.row_indices = results.row_indices
    class_var = results.domain.class_var
    indicator = DiscreteVariable(
        f"I({class_var.name}=={class_var.values[pos_index]})",
        values=("False", "True"),
        compute_value=Indicator(class_var, pos_index),
    )
    res.data = None
    res.domain = Domain(results.domain.attributes, [indicator], results.domain.metas)
    return res


def score(scorer: type, results: Any, target: int | None = None) -> float | None:
    """The score of the only learner in ``results``; ``None`` where it can't be computed."""
    import warnings

    from sklearn.exceptions import UndefinedMetricWarning

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "((F-score|Precision)) is ill-defined.*", UndefinedMetricWarning
            )
            if scorer.is_binary:
                value = scorer(results, target=target, average="weighted")
            else:
                value = scorer(results)
        value = float(np.asarray(value).reshape(-1)[0])
    except Exception:  # noqa: BLE001 - job runner: reported as an empty score, as in Orange
        return None
    return value if math.isfinite(value) else None


def score_results(
    results: Any,
    scorers: Sequence[type],
    *,
    one_vs_rest: bool = True,
    ctx: JobContext | None = None,
    report: Report | None = None,
) -> dict[str, list[list[float | None]]]:
    """Scores per learner (rows) and scorer (columns), for the average over
    classes (key ``""``) and, for a categorical target with at most
    :data:`MAX_TARGET_SCORES` values, for each class value: one against the
    rest (Orange's Test & Score) or, with ``one_vs_rest=False``, with that
    value as the scorers' target (Orange's Predictions). Failed learners
    get ``None``. A job (``ctx``) computes the scores of many rows side by side, and its
    ``report`` says how many are done."""
    class_var = results.domain.class_var
    targets: list[tuple[str, int | None]] = [("", None)]
    if class_var.is_discrete and len(class_var.values) <= MAX_TARGET_SCORES:
        targets += [(value, i) for i, value in enumerate(class_var.values)]
    learners = list(results.split_by_model())
    scores: dict[str, list[list[float | None]]] = {
        key: [[None] * len(scorers) for _ in learners] for key, _ in targets
    }
    todo = [
        (key, target, learner_i, scorer_i)
        for learner_i, single in enumerate(learners)
        if not bool(single.failed[0])
        for key, target in targets
        for scorer_i in range(len(scorers))
    ]

    def compute(i: int) -> float | None:
        _, target, learner_i, scorer_i = todo[i]
        single, scorer = learners[learner_i], scorers[scorer_i]
        if target is not None and one_vs_rest:
            return score(scorer, results_one_vs_rest(single, target), 1)
        return score(scorer, single, target)

    rows = len(results.actual)
    if ctx is None or report is None or rows * len(todo) < SPLIT_SCORES_FROM:
        values = [compute(i) for i in range(len(todo))]
    else:
        part_bytes = SCORE_COPIES * 8 * rows * cells_per_row(class_var)
        values = in_processes(ctx, compute, len(todo), report, part_bytes)
    for (key, _, learner_i, scorer_i), value in zip(todo, values, strict=True):
        scores[key][learner_i][scorer_i] = value
    return scores


def cells_per_row(class_var: Any) -> int:
    """How many numbers a learner gives for a row: its prediction, and a probability for each
    class."""
    return 1 + len(getattr(class_var, "values", ()))


def scoring_bytes(rows: int, cells: int) -> int:
    """The memory for the scores of a learner that gave ``cells`` numbers for each of the
    ``rows``: its prediction and the probabilities (measured: up to ten copies of them)."""
    return 80 * rows * cells


def predictions_bytes(class_var: Any, rows: int, learners: int) -> int:
    """The memory for the predictions of so many ``learners`` for ``rows``."""
    return 8 * rows * cells_per_row(class_var) * learners


# --------------------------------------------------------------------------
# The rows


class Evaluation(Run):
    """The learners of a job, trained and tested on the rows with a target value."""

    def __init__(self, data: Any, test_data: Any, learners: Sequence[Any]):
        super().__init__(
            data=data,
            test_data=test_data,
            indices=None,
            learners=[dumps(learner) for learner in learners],
            names=[learner_name(learner) for learner in learners],
        )
        self.rows = rows_with_target(data)
        self.test_rows: Rows = None
        self.results: Any = None
        #: Why learners failed: the first fold where they did, and the error.
        self.failures: dict[int, tuple[int, str]] = {}
        self._target = target_of(data, self.rows)
        if test_data is not None:
            if test_data.domain.class_var != data.domain.class_var:
                raise refuse("The test data's target differs from the data's.")
            self.test_rows = rows_with_target(test_data)
            if not count(test_data, self.test_rows):
                raise refuse("No row of the test data has a target value.")

    def split(self, ctx: JobContext) -> list[str]:
        """Make the folds that the job's params ask for. Returns warnings about them."""
        from Orange.evaluation import CrossValidation

        k, n_rows = int(ctx.params.get("folds", 10)), len(self._target)
        if not 2 <= k <= n_rows:
            raise refuse(f"Can't make {k} folds of {n_rows:,} rows.")
        class_var, warnings = self.data.domain.class_var, []
        stratified = bool(ctx.params.get("stratified", True)) and class_var.is_discrete
        if stratified:
            least = min(filter(None, np.bincount(self._target.astype(int))))
            if least < k:  # Orange's class would stratify the other classes
                stratified = False
                warnings.append(CANT_STRATIFY.format(k, least))
        ctx.progress(0.0, f"Splitting {n_rows:,} rows into {k} folds")
        validation = CrossValidation(k=k, stratified=stratified, random_state=RANDOM_STATE)
        self.indices = make_folds(validation, self._target, class_var, self.rows)
        return warnings

    def tables(self, fold: int, learner_i: int) -> tuple[Any, Any]:
        """The tables that a part trains on and predicts."""
        if self.indices is not None:
            return super().tables(fold, learner_i)
        return these(self.data, self.rows), these(self.test_data, self.test_rows)

    def make_results(self, learners: list[Any]) -> None:
        """Make Orange's ``Results`` (as ``Validation`` does), which the parts fill."""
        from Orange.evaluation import Results

        if self.indices is None:
            row_indices, table = self.test_rows, self.test_data
            if row_indices is None:
                row_indices = np.arange(len(table))
            folds: list[Any] = [Ellipsis]
        else:
            tests = [test_i for _, test_i in self.indices]
            stops = np.cumsum([len(test_i) for test_i in tests]).tolist()
            folds = [slice(*ends) for ends in zip([0, *stops], stops, strict=False)]
            row_indices, table = np.concatenate(tests, axis=0), self.data
        n = len(learners)
        self.results = Results(
            domain=table.domain,
            nrows=len(row_indices),
            learners=learners,
            row_indices=row_indices,
            folds=folds,
            actual=table.Y[row_indices],  # not table[row_indices].Y: no copy of the table
            score_by_folds=False,
            train_time=np.zeros(n),
            test_time=np.zeros(n),
        )
        rows, class_var = len(row_indices), table.domain.class_var
        self.result_bytes = predictions_bytes(class_var, rows, n)
        self.later_bytes = scoring_bytes(rows, cells_per_row(class_var))

    def part_done(self, key: Key) -> None:
        """Put the part's predictions in their place in the result. They go then."""
        part, results = self.parts.pop(key), self.results
        values = np.asarray(part.predicted) if part.failed is None else np.empty(0)
        failed = part.failed
        if values.ndim > 1 and values.shape[1] > 1:
            failed = "Multiple targets are not supported."
        fold, learner_i = key
        if failed is not None:
            first = min((fold, failed), self.failures.get(learner_i, (fold, failed)))
            self.failures[learner_i] = first
            results.failed[learner_i] = RuntimeError(first[1])
            return
        where = results.folds[fold]
        results.predicted[learner_i][where] = values
        results.train_time[learner_i] += part.train_time
        results.test_time[learner_i] += part.test_time
        if part.probabilities is not None:
            results.probabilities[learner_i][where, :] = part.probabilities


# --------------------------------------------------------------------------
# The operation


def check_learners(learners: Any) -> list[Any]:
    """The job's part ``learners``, if it is a list of Orange's learners."""
    from Orange.base import Learner

    if not isinstance(learners, (list, tuple)) or not learners:
        raise OperationError(ErrorCode.BAD_REQUEST, "The job needs a list of learners, 'learners'.")
    if not all(isinstance(learner, Learner) for learner in learners):
        raise OperationError(ErrorCode.BAD_REQUEST, "'learners' must be Orange learners.")
    return list(learners)


def _successful(results: Any, keep: list[int], names: list[str]) -> Any:
    """The results of the learners ``keep`` only, named ``names`` (Orange's
    evaluation widgets read the names from ``learner_names``). Their predictions
    take the places of the others', because there may be no memory for a copy."""
    results = copy.copy(results)
    if len(keep) < len(results.learners):
        results.learners = [results.learners[i] for i in keep]
        for name in ("predicted", "probabilities"):
            if (values := getattr(results, name)) is not None:
                for place, i in enumerate(keep):
                    values[place] = values[i]
                setattr(results, name, values[: len(keep)])
        results.failed = [results.failed[i] for i in keep]
        results.train_time = results.train_time[keep]
        results.test_time = results.test_time[keep]
    results.learner_names = names
    return results


def _missing_from(test_data: Any, data: Any) -> list[str]:
    """A warning that names the features of ``data`` that ``test_data`` hasn't, if there are any:
    the models get missing values instead."""
    names = missing_columns(data.domain.attributes, test_data.domain)
    return [MISSING_COLUMNS.format(few_names(names))] if names else []


def _max_parallel(params: dict[str, Any]) -> int | None:
    value = params.get("max_parallel")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OperationError(ErrorCode.BAD_REQUEST, "'max_parallel' must be a positive integer.")
    return value


@operation(JobKind.EVALUATE)
def evaluate_operation(ctx: JobContext) -> dict[str, Any]:
    """Cross-validate ``parts["learners"]`` on ``inputs["data"]``, or test
    them on ``inputs["test_data"]`` (see the module's documentation).

    Params: ``method`` (``cross_validation`` or ``test_on_test_data``),
    ``folds`` (default 10), ``stratified`` (default true), ``max_parallel``
    (most parts at a time; default: as many as fit), ``most_seconds`` (if the learners of
    CN2 Rule Induction take longer, the job only says so: values ``rows``, ``learner``,
    their names, and ``expected_seconds``).
    Result: object ``results`` (without failed learners; none if all
    failed) and values ``rows``, ``rows_without_target``,
    ``test_rows_without_target``, ``method``, ``folds``,
    ``learners`` (name, failed, train and test seconds per learner),
    ``scorers`` (id, name, long name), ``scores``, ``warnings``,
    ``parallel``, ``threads_per_part``, ``part_memory_bytes`` (per
    learner), ``processes`` (per learner: its parts ran in forked processes)
    and ``parts_run_again``.
    """
    data = ctx.table("data")
    learners = check_learners(ctx.parts.get("learners"))
    method = ctx.params.get("method", CROSS_VALIDATION)
    if data.domain.class_var is None:
        raise refuse("The data has no target variable.")
    if method not in (CROSS_VALIDATION, TEST_ON_TEST_DATA):
        raise refuse(f"Unknown method '{method}'.")
    test_data = ctx.table("test_data") if method == TEST_ON_TEST_DATA else None
    run = Evaluation(data, test_data, learners)
    warnings = run.split(ctx) if test_data is None else _missing_from(test_data, data)
    n_folds = 1 if run.indices is None else len(run.indices)
    rows = count(data, run.rows) if test_data is None else count(test_data, run.test_rows)

    n_train = count(data, run.rows) if run.indices is None else len(run.indices[0][0])
    if (only := only_says(ctx, learners, data, n_train, n_folds)) is not None:
        return only

    run.make_results(learners)
    names = run.names
    keys = [(fold, i) for fold in range(n_folds) for i in range(len(learners))]
    min_part_bytes = MIN_PART_MEMORY_FACTOR * (
        table_memory(data) + (table_memory(test_data) if test_data is not None else 0)
    )
    schedule = run_parts(ctx, run, keys, min_part_bytes, _max_parallel(ctx.params))
    log.info(
        "evaluate %s: %d parts (%d learners x %d folds), up to %d at a time with %d "
        "cores each; memory per part (MB): %s",
        ctx.job_id,
        len(keys),
        len(learners),
        n_folds,
        schedule.parallel,
        schedule.threads_per_part,
        {names[i]: b // 2**20 for i, b in schedule.part_memory.items()},
    )
    if ctx.cancelled:
        raise JobCancelled()

    status = "Computing the scores"
    ctx.progress(0.98, status)
    results = run.results
    failures = [run.failures.get(i, (0, None))[1] for i in range(len(learners))]
    scorers = usable_scorers(results.domain)
    report = JobProgress(ctx, status).progress(0.98, 0.99)
    scores = score_results(results, scorers, ctx=ctx, report=report)
    ctx.check_cancelled()
    ctx.progress(0.99, "Measuring the results")
    what = f"{n_folds}-fold cross-validation" if test_data is None else "test on test data"
    valid = [i for i, failed in enumerate(failures) if failed is None]
    if valid:  # like Orange's Test & Score, the output leaves out failed learners
        output = _successful(results, valid, [names[i] for i in valid])
        ctx.add_object(
            "results",
            output,
            ObjectKind.RESULTS,
            description=f"{what} of {len(valid)} learners on {rows:,} rows",
        )
    ctx.progress(1.0, "Evaluated")
    return {
        "rows": rows,
        "rows_without_target": len(data) - count(data, run.rows),
        "test_rows_without_target": 0 if test_data is None else len(test_data) - rows,
        "method": method,
        "folds": n_folds,
        "learners": [
            {
                "name": names[i],
                "failed": failures[i],
                "train_time": float(results.train_time[i]),
                "test_time": float(results.test_time[i]),
            }
            for i in range(len(learners))
        ],
        "scorers": [{"id": s.__name__, "name": s.name, "long_name": s.long_name} for s in scorers],
        "scores": scores,
        "warnings": warnings,
        "parallel": schedule.parallel,
        "threads_per_part": schedule.threads_per_part,
        "part_memory_bytes": [schedule.part_memory.get(i) for i in range(len(learners))],
        "processes": [run.forked is not None] * len(learners),
        "parts_run_again": schedule.run_again,
    }
