"""Which rows are outliers: the ``outliers`` job of Cloud Outliers.

It prepares all rows as Orange's Outliers does, with Orange's own code: a column for each
value of a categorical feature, missing values as the column's mean, and for the SVM each
column normalized. Then one of the methods of :mod:`.outlier_methods` learns from the rows
and judges them.

**Rows without a target value** are judged, but the methods don't learn from them, because
Orange's learners leave them out. The value ``learned_from`` says how many rows were left.

**Before it learns,** the job checks that the work fits into the memory, and how long it will
take. Work of more than :data:`MOST_SECONDS` is refused. With the param ``most_seconds`` the
job only says how long it would take if that is more, for the widget to tell the user.

The result stays on the machine, see :mod:`~orangecontrib.cloud.protocol.recipes.outliers`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind, OutliersParams
from orangecontrib.cloud.protocol.outliers import FoundOutliers
from orangecontrib.cloud.server.ops.cross_products import ColumnValues, summary
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

if TYPE_CHECKING:
    from orangecontrib.cloud.server.ops.outlier_methods import Method, Run

__all__ = ["MOST_SECONDS", "outliers"]

#: Longer work is refused: two hours.
MOST_SECONDS = 7200.0
#: Longer work says how long it takes, in its status.
LONG_SECONDS = 60.0
#: The memory for preparing the rows, in copies of the values that come out (measured).
PREPARED_COPIES = 3.5
#: Larger numbers have no usable squares, and an Isolation Forest computes with 32 bits.
LARGEST, LARGEST_32 = 1e150, 1e38

TOO_LONG = (
    "{name} would take {time} for {rows:,} rows with {columns:,} columns on this machine. "
    "Use Isolation Forest, which takes seconds, or fewer rows (Cloud Data Sampler)."
)
TOO_LARGE = (
    "{name} needs about {needed:.1f} GB of memory for {rows:,} rows with {columns:,} columns, "
    "but the machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, "
    "another method, or fewer {fewer}{categories}."
)
CATEGORIES = " (a categorical one counts once for each of its values: '{}' has {:,})"
INFINITE = (
    "Outliers can't be found, because these features have infinite or very large values: {}. "
    "Leave out the features with Select Columns, or their rows with Select Rows."
)
SPARSE = "{} can't be used with sparse data. Choose another {}."
NO_VALUES = "None of the features has values, or more than one category."
NO_FEATURES = "At least 1 feature is required"
NO_ROWS = "At least 1 data instance is required"
TOO_FEW_ROWS = "{name} needs at least 2 rows{with_target}."
NO_TARGETS = (
    "None of the rows has a target value, and the methods learn only from rows with one, as "
    "in Orange. Make the target a meta attribute with Select Columns."
)


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.BAD_REQUEST, message)


class _Rows(NamedTuple):
    """The prepared values of a table's rows."""

    learned: Any
    others: Any  #: those without a target value, from which the methods don't learn
    is_learned: np.ndarray


def _stays_sparse(table: Any) -> bool:
    """Whether the prepared values are sparse, as the table's. Orange makes them dense unless
    most of the columns are marked as sparse."""
    from Orange.data.domain import Domain, DomainConversion

    features = Domain(table.domain.attributes)
    return hasattr(table.X, "tocsr") and DomainConversion(table.domain, features).sparse_X


def _check_sparse(params: OutliersParams) -> None:
    """Refuse what scikit-learn can't do with sparse data."""
    if params.method == "covariance":
        raise _refuse(SPARSE.format("Covariance Estimator", "method"))
    if params.method == "lof" and params.metric in ("hamming", "jaccard"):
        raise _refuse(SPARSE.format(f"The {params.metric.title()} metric", "metric"))


def _with_target(table: Any) -> np.ndarray:
    """Which rows have a value of each target."""
    Y = table.Y.toarray() if hasattr(table.Y, "toarray") else table.Y
    return ~np.isnan(Y.reshape(len(table), -1)).any(axis=1)


def _check_values(ctx: JobContext, table: Any, largest: float) -> None:
    """Refuse a table with values that can't be compared, or without any."""
    features = table.domain.attributes
    found = summary(ColumnValues(table, features), lambda done, total: ctx.check_cancelled())
    if not found.counts.any():
        raise _refuse(NO_VALUES)
    extremes = np.fmax(np.abs(found.low), np.abs(found.high))
    names = [var.name for var, value in zip(features, extremes, strict=True) if value > largest]
    if names:
        raise _refuse(INFINITE.format(", ".join(names)))


def _n_columns(table: Any) -> int:
    """How many columns the prepared rows have, at most."""
    return sum(len(var.values) if var.is_discrete else 1 for var in table.domain.attributes)


def _check_memory(ctx: JobContext, table: Any, method: Method) -> None:
    """Fail with ``payload_too_large`` if there isn't enough memory."""
    n_rows, n_columns = len(table), _n_columns(table)
    values = 8 * n_rows * n_columns
    if _stays_sparse(table):
        values = min(values, 16 * table.X.nnz + 8 * n_rows)
    needed = int(max(PREPARED_COPIES * values, values + method.working_bytes(n_rows, values)))
    free = make_room(ctx, needed)
    if needed <= free:
        return
    largest = max(
        (var for var in table.domain.attributes if var.is_discrete),
        key=lambda var: len(var.values),
        default=None,
    )
    message = TOO_LARGE.format(
        name=method.learner.name,
        needed=needed / 1e9,
        free=free / 1e9,
        rows=n_rows,
        columns=n_columns,
        fewer="neighbors or features" if method.params.method == "lof" else "features",
        categories="" if largest is None else CATEGORIES.format(largest.name, len(largest.values)),
    )
    raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


def _prepared(table: Any, method: Method) -> _Rows:
    """The rows' values as Orange's learner gets them."""
    from Orange.data import Domain

    is_learned = _with_target(table)
    if not is_learned.any():
        raise _refuse(NO_TARGETS)
    if method.params.method in ("lof", "covariance") and np.count_nonzero(is_learned) < 2:
        with_target = "" if is_learned.all() else " with a target value"
        raise _refuse(TOO_FEW_ROWS.format(name=method.learner.name, with_target=with_target))
    table = table.transform(Domain(table.domain.attributes, table.domain.class_vars))
    try:
        fitted = method.learner.preprocess(table)
    except ValueError as exc:  # no column is left
        raise _refuse(NO_VALUES) from exc
    others = table[~is_learned].transform(Domain(fitted.domain.attributes)).X
    return _Rows(fitted.X, others, is_learned)


def _in_order(is_learned: np.ndarray, learned: np.ndarray, others: np.ndarray) -> np.ndarray:
    """What was found for the rows ``learned`` and the ``others``, in the table's order."""
    found = np.empty(len(is_learned), dtype=learned.dtype)
    found[is_learned], found[~is_learned] = learned, others
    return found


def _found(method: Method, rows: _Rows, run: Run) -> FoundOutliers:
    """Which of the rows the ``method``, which has learned, finds to be outliers."""
    flags, distances = method.judge(rows.learned, run)
    if not rows.is_learned.all():
        other_flags, other_distances = method.judge(rows.others, run)
        flags = _in_order(rows.is_learned, flags, other_flags)
        if distances is not None:
            distances = _in_order(rows.is_learned, distances, other_distances)
    return FoundOutliers(flags, distances)


@operation(JobKind.OUTLIERS)
def outliers(ctx: JobContext) -> dict[str, Any]:
    """Find the outliers among the rows of ``inputs["data"]``, with :class:`OutliersParams`.
    The result is the object ``outliers``, a :class:`FoundOutliers`, and the values ``rows``,
    ``outliers``, ``learned_from`` and ``expected_seconds``; or only the last one, if that is
    more than ``most_seconds``."""
    from orangecontrib.cloud.server.ops.outlier_methods import METHODS, MethodFailed, Run

    table = ctx.table("data")
    try:
        params = OutliersParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise _refuse(str(exc)) from exc
    if not table.domain.attributes:
        raise _refuse(NO_FEATURES)
    if not len(table):
        raise _refuse(NO_ROWS)
    if _stays_sparse(table):
        _check_sparse(params)
    method = METHODS[params.method](params)
    name, n_rows = method.learner.name, len(table)
    ctx.progress(0.0, f"Preparing {n_rows:,} rows")
    _check_values(ctx, table, LARGEST_32 if params.method == "isolation_forest" else LARGEST)
    _check_memory(ctx, table, method)
    rows = _prepared(table, method)
    run = Run(ctx, f"{name}: {n_rows:,} rows")
    ctx.check_cancelled()
    method.get_ready(rows.learned, run.threads)
    if method.seconds > MOST_SECONDS:
        time, n_columns = rough_duration(method.seconds), rows.learned.shape[1]
        raise _refuse(TOO_LONG.format(name=name, time=time, rows=n_rows, columns=n_columns))
    if params.most_seconds is not None and method.seconds > params.most_seconds:
        return {"expected_seconds": method.seconds}
    if method.seconds > LONG_SECONDS:
        run.status += f", {rough_duration(method.seconds)}"
    try:
        method.learn(run)
        found = _found(method, rows, run)
    except MethodFailed as exc:
        raise _refuse(str(exc)) from exc
    ctx.check_cancelled()
    ctx.add_object("outliers", found, ObjectKind.OTHER, f"Outliers ({name})")
    return {
        "rows": n_rows,
        "outliers": found.n_outliers,
        "learned_from": int(np.count_nonzero(rows.is_learned)),
        "expected_seconds": method.seconds,
    }
