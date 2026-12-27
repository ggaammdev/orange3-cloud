"""Predicting on the machine: the ``predict`` job.

``predict`` gets a table (input ``data``) and models stored on the machine
(input ``models``, a list of object IDs, e.g. from ``fit``). Every model
predicts every row, the way Orange's Predictions widget calls it (on the
data without its target), in blocks of rows so that memory stays bounded.

**Processes.** Every model × block is a part. On Linux the parts run in processes forked
from the worker (:func:`.parallel.in_processes`), as many at a time as there are cores and
memory for, and write their predictions into memory that the worker shares with them. So a
cancelled job ends at once, also inside of scikit-learn, and a model that needs too much
memory doesn't take the machine's tables with it.

**Memory.** The predictions of a model with many classes can be much larger than the data. The
job refuses if they, their scores and the new table don't fit.

**Missing columns.** A model may need columns that the data hasn't, and that can't be computed
from it (:mod:`.model_columns`). As in Orange, their values count as missing, and the job names
them. A model that gets no value at all fails.

**Result.** A new table, output ``table``: the data with, for each model
that didn't fail, a prediction column and, for a categorical target, a
probability column per class value ("name (value)"), added as meta
attributes like the output of Orange's Predictions widget. It stays on the
machine. The values hold, when the data has the target that a model
predicts, the scores of the predictions on all rows with a known target,
computed with ``Orange.evaluation.scoring`` as Orange's Predictions widget
computes them.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.server.ops.evaluate import score_results, scoring_bytes, usable_scorers
from orangecontrib.cloud.server.ops.learners import learner_name
from orangecontrib.cloud.server.ops.model_columns import missing_columns
from orangecontrib.cloud.server.ops.parallel import JobProgress, in_processes, shared_array
from orangecontrib.cloud.server.ops.prepared_rows import check_free
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["BLOCK_BYTES", "predict_operation"]

#: Rows are predicted in blocks of at most about this many bytes of input data, and in one for
#: each core if they have more rows than :data:`BLOCK_ROWS`.
BLOCK_BYTES, BLOCK_ROWS = 256 * 1024**2, 10_000
#: What a model needs to predict a block, in copies of its rows (measured), with its own columns.
PART_COPIES = 4
#: A number in a table's metas next to text is a Python object, with a place in the array.
OBJECT_BYTES = 40
#: How far the job is when the rows are predicted, and when the models are scored.
PREDICTED, SCORED = 0.9, 0.95

MULTIPLE_TARGETS = "Multiple targets are not supported."
NO_VALUES = "the data has no values in the columns that the model was trained on."
TOO_LARGE_MESSAGE = (
    "Predicting {rows:,} rows with {models} needs about {needed:.1f} GB of memory, but the "
    "machine has {free:.1f} GB free. Use fewer models at a time, or choose a larger machine size "
    "in Cloud settings."
)


class _Prediction:
    """One model's predictions on all rows."""

    def __init__(self, model: Any, name: str):
        self.model = model
        self.name = name
        self.failed: str | None = None
        self.values: np.ndarray | None = None  # in the model's class values
        self.probabilities: np.ndarray | None = None
        self.seconds = 0.0
        self.missing_columns: list[str] = []
        target = model.domain.class_var
        self.discrete = target is not None and target.is_discrete
        #: The numbers for each row: the prediction, and a probability for each class.
        self.cells = 1 + (len(target.values) if self.discrete else 0)

    def make_arrays(self, rows: int) -> None:
        """Room for the predictions, which the processes fill."""
        self.values = shared_array((rows,), float)
        if self.discrete:
            self.probabilities = shared_array((rows, self.cells - 1), float)


def _missing_columns(model: Any, domain: Any) -> list[str]:
    """The columns that the model was trained on and a table with ``domain`` hasn't. As in
    Orange, all their values count as missing. The model of Feature as Predictor needs only its
    own column."""
    from Orange.modelling.column import ColumnModel

    trained_on = getattr(model, "original_domain", model.domain)
    if isinstance(model, ColumnModel):
        trained_on = model.domain
    return missing_columns(trained_on.attributes, domain)


def _row_bytes(data: Any, models: list[Any]) -> int:
    """The memory of a row of ``data``, or of the columns of the ``models`` if they are more:
    many have one for each value of a categorical one. A sparse table stays sparse."""
    row_bytes = array_bytes(data) // max(1, len(data))
    if not hasattr(data.X, "indices"):
        row_bytes = max(row_bytes, *(8 * len(model.domain.attributes) for model in models))
    return max(1, row_bytes)


class _Blocks:
    """The data without its target, some rows at a time."""

    def __init__(self, data: Any, row_bytes: int):
        from Orange.data import Domain

        self.data = data
        most = max(1000, BLOCK_BYTES // row_bytes)
        self.step = min(most, max(BLOCK_ROWS, -(-len(data) // worker_threads())))
        self.starts = list(range(0, len(data), self.step)) or [0]
        self.classless = Domain(data.domain.attributes, None, data.domain.metas)

    def __len__(self) -> int:
        return len(self.starts)

    def rows(self, i: int) -> slice:
        """The rows of the block ``i``."""
        return slice(self.starts[i], self.starts[i] + self.step)

    def __getitem__(self, i: int) -> Any:
        # A slice of a table shares its arrays; transform() copies only the
        # block's class-less view.
        return self.data[self.rows(i)].transform(self.classless)

    def row_with_values(self, model: Any) -> Any:
        """The first row with values that the model predicts from, as a table, if there is one."""
        for i in range(len(self)):
            if (rows := np.flatnonzero(_with_values(model, self[i]))).size:
                return self[i][rows[:1]]
        return None


def _known_in_rows(x: Any) -> np.ndarray:
    """Which rows of a matrix have any value: all rows of a sparse one, or of one without columns
    (then the model's are in the metas)."""
    if isinstance(x, np.ndarray) and x.shape[1]:
        return ~np.isnan(x).all(axis=1)
    return np.ones(x.shape[0], dtype=bool)


def _with_values(model: Any, block: Any) -> np.ndarray:
    """Which rows have any value in the columns that the model was trained on, and in those that
    it predicts from."""
    trained_on = block.transform(model.original_domain)
    return _known_in_rows(trained_on.X) & _known_in_rows(trained_on.transform(model.domain).X)


def _model_output(pred: _Prediction, block: Any) -> tuple[np.ndarray, np.ndarray | None]:
    from Orange.base import Model

    if pred.discrete:
        values, probs = pred.model(block, Model.ValueProbs)
        return np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    return np.asarray(pred.model(block, Model.Value), dtype=float), None


def _predict_block(
    pred: _Prediction, block: Any, blocks: _Blocks
) -> tuple[np.ndarray, np.ndarray | None]:
    """The predictions for some of the rows. Models refuse a table without any value in their
    columns, but other rows may have some: then one of these is predicted too."""
    try:
        values, probs = _model_output(pred, block)
    except Exception:
        if _with_values(pred.model, block).any():
            raise
        row = blocks.row_with_values(pred.model)
        if row is None:
            raise ValueError(NO_VALUES) from None
        values, probs = _model_output(pred, type(block).concatenate([block, row]))
        values, probs = values[:-1], None if probs is None else probs[:-1]
    if values.ndim > 1 and values.shape[1] > 1:
        raise ValueError(MULTIPLE_TARGETS)
    return values.reshape(-1), probs


def _from_nothing(model: Any, block: Any) -> bool:
    """Whether a model whose columns seem to be missing really gets none of the values of
    ``block``: then it gets the same for all rows. (A formula may hide what it reads.)"""
    x = block[:BLOCK_ROWS].transform(getattr(model, "original_domain", model.domain)).X
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x, dtype=float)
    return bool(len(x)) and np.array_equal(x, np.broadcast_to(x[:1], x.shape), equal_nan=True)


def _check_columns(pred: _Prediction, blocks: _Blocks) -> None:
    """Name the columns that the model misses. It fails if that is all of them."""
    trained_on = getattr(pred.model, "original_domain", pred.model.domain).attributes
    try:
        pred.missing_columns = _missing_columns(pred.model, blocks.data.domain)
        all_missing = {var.name for var in trained_on} <= set(pred.missing_columns)
        if pred.missing_columns and all_missing and _from_nothing(pred.model, blocks[0]):
            raise ValueError(NO_VALUES)
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - job runner: reported as the model's error
        pred.failed = _said(exc)


def _said(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _predict(ctx: JobContext, blocks: _Blocks, preds: list[_Prediction], status: str) -> None:
    """Fill in each model's predictions, block by block of rows, side by side."""
    preds = [pred for pred in preds if pred.failed is None]
    if not preds:
        return
    #: Set when a model failed: its other blocks aren't predicted.
    failed = shared_array((len(preds),), np.uint8)

    def predict(part: int) -> tuple[float, str | None]:
        number, i = divmod(part, len(blocks))
        pred, started = preds[number], time.perf_counter()
        if failed[number]:
            return 0.0, None
        try:
            values, probs = _predict_block(pred, blocks[i], blocks)
            pred.values[blocks.rows(i)] = values
            if pred.discrete:
                pred.probabilities[blocks.rows(i)] = probs
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - job runner: reported as the model's error
            failed[number] = 1
            return 0.0, _said(exc)
        return time.perf_counter() - started, None

    def report(done: int, parts: int) -> None:
        ctx.check_cancelled()
        ctx.progress(PREDICTED * done / parts, status)

    row_bytes = _row_bytes(blocks.data, [pred.model for pred in preds])
    cells = max(pred.cells for pred in preds)
    part_bytes = min(blocks.step, len(blocks.data)) * (PART_COPIES * row_bytes + 16 * cells)
    found = in_processes(ctx, predict, len(preds) * len(blocks), report, part_bytes)
    for number, pred in enumerate(preds):
        own = found[number * len(blocks) : (number + 1) * len(blocks)]
        pred.seconds = sum(seconds for seconds, _ in own)
        pred.failed = next((message for _, message in own if message), None)


def _needed_bytes(data: Any, preds: list[_Prediction]) -> int:
    """The memory for the predictions, and besides them for the scores of a model or for the
    new table."""
    rows, cells = len(data), sum(pred.cells for pred in preds)
    metas = data.domain.metas
    text = not all(var.is_primitive() for var in metas)
    table = 8 * len(metas) + cells * (OBJECT_BYTES if text else 8)
    scores = scoring_bytes(rows, max(pred.cells for pred in preds))
    return 8 * rows * cells + max(rows * table, scores)


def _output_table(data: Any, preds: list[_Prediction]) -> Any:
    """The data with the prediction (and probability) columns as metas, as
    Orange's Predictions widget outputs it. Shares the data's attributes."""
    from Orange.data import ContinuousVariable, DiscreteVariable, Domain
    from Orange.data.util import get_unique_names

    new_vars, columns = [], []  # the columns share the predictions' memory
    for pred in preds:
        if pred.failed is not None:
            continue
        target = pred.model.domain.class_var
        if pred.discrete:
            values = list(target.values)
            new_vars.append(DiscreteVariable(pred.name, values=values))
            columns.append(pred.values)
            for i, value in enumerate(values):
                new_vars.append(ContinuousVariable(f"{pred.name} ({value})"))
                columns.append(pred.probabilities[:, i])
        else:
            new_vars.append(ContinuousVariable(pred.name))
            columns.append(pred.values)
    domain = data.domain
    names = [var.name for var in domain.variables + domain.metas]
    unique = []
    for var in new_vars:
        name = get_unique_names(names, var.name)
        unique.append(var if name == var.name else var.copy(name=name))
        names.append(name)
    out_domain = Domain(domain.attributes, domain.class_vars, domain.metas + tuple(unique))
    table = data.transform(out_domain)  # shares X; the new metas are empty
    with table.unlocked(table.metas):
        for place, column in enumerate(columns, start=len(domain.metas)):
            table.metas[:, place] = column
    return table


def _scorable(pred: _Prediction, data: Any) -> tuple[np.ndarray, np.ndarray | None] | None:
    """The model's predictions in the data's class values, if it predicts
    the data's target (as Orange's Predictions widget maps them); else None."""
    class_var = data.domain.class_var
    target = pred.model.domain.class_var
    if pred.failed is not None or class_var is None or target != class_var:
        return None
    values, probs = pred.values, pred.probabilities
    if target is not class_var and target.is_discrete:
        backmappers, n_values = pred.model.get_backmappers(data)
        if backmappers is not None:
            probs = pred.model.backmap_probs(probs, n_values, backmappers)
            values = pred.model.backmap_value(values, probs, n_values, backmappers)
    return np.asarray(values, dtype=float).reshape(-1), probs


def _scores(ctx: JobContext, data: Any, preds: list[_Prediction]) -> dict[str, Any]:
    """Scores of the models that predict the data's target, on all rows
    with a known target (keys of :func:`score_results`; ``None`` rows for
    models without scores)."""
    job = JobProgress(ctx, "Computing the scores")
    job.progress(PREDICTED, SCORED)(0, 1)
    class_var = data.domain.class_var
    scorers = usable_scorers(data.domain)
    empty = {"scorers": [], "scores": {}, "scored_rows": 0, "missing_targets": 0}
    if class_var is None or not scorers:
        return empty
    actual = np.asarray(data.Y, dtype=float).reshape(-1)
    known = ~np.isnan(actual)
    scored = [_scorable(pred, data) is not None for pred in preds]
    result = {
        "scorers": [{"id": s.__name__, "name": s.name, "long_name": s.long_name} for s in scorers],
        "scores": {},
        "scored_rows": int(known.sum()),
        "missing_targets": int((~known).sum()),
        "scored": scored,
    }
    if not any(scored) or not known.any():
        return result
    by_model: list[dict[str, list]] = [{} for _ in preds]
    share = (SCORED - PREDICTED) / len(preds)
    for i, pred in enumerate(preds):  # each needs a copy: one model at a time
        ctx.check_cancelled()
        if not scored[i]:
            continue
        report = job.progress(PREDICTED + i * share, PREDICTED + (i + 1) * share)
        found = _results(pred, data, actual, known)
        # Orange's Predictions scores a target class directly, not one against the rest.
        scores = score_results(found, scorers, one_vs_rest=False, ctx=ctx, report=report)
        by_model[i] = {key: rows[0] for key, rows in scores.items()}
    keys = next(scores for scores in by_model if scores)
    result["scores"] = {key: [scores.get(key) for scores in by_model] for key in keys}
    return result


def _results(pred: _Prediction, data: Any, actual: np.ndarray, known: np.ndarray) -> Any:
    """Orange's ``Results`` of a model, on the rows whose target is ``known``."""
    from Orange.evaluation import Results

    rows = slice(None) if known.all() else known
    values, probabilities = _scorable(pred, data)
    return Results(
        domain=data.domain,
        nmethods=1,
        learners=[pred.name],
        train_time=np.zeros(1),
        test_time=np.zeros(1),
        row_indices=np.arange(known.sum()),
        folds=[Ellipsis],
        actual=actual[rows],
        predicted=values[rows][None],
        probabilities=probabilities[rows][None] if data.domain.class_var.is_discrete else None,
    )


@operation(JobKind.PREDICT)
def predict_operation(ctx: JobContext) -> dict[str, Any]:
    """Predict ``inputs["data"]`` with the models ``inputs["models"]`` (see
    the module's documentation).

    Params: ``names`` (optional, a name per model for its columns; default
    the model's name).
    Result: table ``table`` (none if every model failed) and values
    ``rows``, ``models`` (name, failed, target, scored, seconds and
    ``missing_columns``, those the model was trained on and the data hasn't,
    per model),
    ``scorers``, ``scores`` (per target, rows are models, ``null`` for
    models without scores), ``scored_rows``, ``missing_targets`` and
    ``predict_seconds``.
    """
    from Orange.base import Model

    data = ctx.table("data")
    if not isinstance(ctx.inputs.get("models"), list) or not ctx.inputs["models"]:
        raise OperationError(ErrorCode.BAD_REQUEST, "The job needs a list of models, 'models'.")
    models = ctx.object("models")
    if not all(isinstance(model, Model) for model in models):
        raise OperationError(ErrorCode.BAD_REQUEST, "'models' must be Orange models.")
    names = ctx.params.get("names") or []
    preds = [
        _Prediction(
            model,
            str(names[i]) if i < len(names) and names[i] else learner_name(model),
        )
        for i, model in enumerate(models)
    ]
    rows = len(data)
    with_models = preds[0].name if len(preds) == 1 else f"{len(preds)} models"
    status = f"Predicting {rows:,} rows with {with_models}"
    ctx.progress(0.0, status)
    needed = _needed_bytes(data, preds)
    check_free(ctx, needed, TOO_LARGE_MESSAGE, rows=rows, models=with_models)
    started = time.monotonic()
    blocks = _Blocks(data, _row_bytes(data, models))
    for pred in preds:
        _check_columns(pred, blocks)
        pred.make_arrays(rows)
    _predict(ctx, blocks, preds, status)
    scores = _scores(ctx, data, preds)
    ctx.check_cancelled()
    if any(pred.failed is None for pred in preds):
        ctx.progress(SCORED, "Storing the predictions")
        table = _output_table(data, preds)
        name = f"{data.name} predictions" if getattr(data, "name", "") else "predictions"
        ctx.add_table("table", table, table_name=name, parent_id=ctx.inputs["data"])
    ctx.progress(1.0, "Predicted")
    scored = scores.pop("scored", [False] * len(preds))
    return {
        "rows": rows,
        "models": [
            {
                "name": pred.name,
                "failed": pred.failed,
                "target": (
                    pred.model.domain.class_var.name if pred.model.domain.class_var else None
                ),
                "scored": scored[i],
                "seconds": pred.seconds,
                "missing_columns": pred.missing_columns,
            }
            for i, pred in enumerate(preds)
        ],
        **scores,
        "predict_seconds": time.monotonic() - started,
    }
