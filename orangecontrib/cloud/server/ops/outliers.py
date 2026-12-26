"""Which rows are outliers: the ``outliers`` job of Cloud Outliers.

It prepares all rows as Orange's Outliers does, with Orange's own code: a column for each
value of a categorical feature, missing values as the column's mean, and for the SVM each
column normalized. Then one of the methods of :mod:`.outlier_methods` learns from the rows
and judges them.

**Rows without a target value** are judged, but the methods don't learn from them, because
Orange's learners leave them out. The value ``learned_from`` says how many rows were left.

**Before it learns,** the job checks that the work fits into the memory, and how long it will
take. Work of more than two hours is refused. With the param ``most_seconds`` the
job only says how long it would take if that is more, for the widget to tell the user.

The result stays on the machine, see :mod:`~orangecontrib.cloud.protocol.recipes.outliers`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind, OutliersParams
from orangecontrib.cloud.protocol.outliers import FoundOutliers
from orangecontrib.cloud.server.ops.prepared_rows import (
    LARGEST,
    NO_VALUES,
    PREPARED_COPIES,
    check_memory,
    check_rows,
    check_values,
    prepared_bytes,
    refuse,
    stays_sparse,
)
from orangecontrib.cloud.server.worker import JobContext, operation

if TYPE_CHECKING:
    from orangecontrib.cloud.server.ops.outlier_methods import Method, Run

__all__ = ["outliers"]

#: An Isolation Forest computes with 32 bits.
LARGEST_32 = 1e38

TOO_LONG = (
    "{name} would take {{time}} for {rows:,} rows with {columns:,} columns on this machine. "
    "Use Isolation Forest, which takes seconds, or fewer rows (Cloud Data Sampler)."
)
TOO_LARGE = (
    "{name} needs about {{needed:.1f}} GB of memory for {{rows:,}} rows with {{columns:,}} "
    "columns, but the machine has {{free:.1f}} GB free. Choose a larger machine size in Cloud "
    "settings, another method, or fewer {fewer}{{categories}}."
)
SPARSE = "{} can't be used with sparse data. Choose another {}."
TOO_FEW_ROWS = "{name} needs at least 2 rows{with_target}."
NO_TARGETS = (
    "None of the rows has a target value, and the methods learn only from rows with one, as "
    "in Orange. Make the target a meta attribute with Select Columns."
)


class _Rows(NamedTuple):
    """The prepared values of a table's rows."""

    learned: Any
    others: Any  #: those without a target value, from which the methods don't learn
    is_learned: np.ndarray


def _check_sparse(params: OutliersParams) -> None:
    """Refuse what scikit-learn can't do with sparse data."""
    if params.method == "covariance":
        raise refuse(SPARSE.format("Covariance Estimator", "method"))
    if params.method == "lof" and params.metric in ("hamming", "jaccard"):
        raise refuse(SPARSE.format(f"The {params.metric.title()} metric", "metric"))


def _with_target(table: Any) -> np.ndarray:
    """Which rows have a value of each target."""
    Y = table.Y.toarray() if hasattr(table.Y, "toarray") else table.Y
    return ~np.isnan(Y.reshape(len(table), -1)).any(axis=1)


def _check_memory(ctx: JobContext, table: Any, method: Method) -> None:
    """Fail with ``payload_too_large`` if there isn't enough memory."""
    values = prepared_bytes(table)
    needed = max(PREPARED_COPIES * values, values + method.working_bytes(len(table), values))
    fewer = "neighbors or features" if method.params.method == "lof" else "features"
    check_memory(ctx, table, needed, TOO_LARGE.format(name=method.learner.name, fewer=fewer))


def _prepared(table: Any, method: Method) -> _Rows:
    """The rows' values as Orange's learner gets them."""
    from Orange.data import Domain

    is_learned = _with_target(table)
    if not is_learned.any():
        raise refuse(NO_TARGETS)
    if method.params.method in ("lof", "covariance") and np.count_nonzero(is_learned) < 2:
        with_target = "" if is_learned.all() else " with a target value"
        raise refuse(TOO_FEW_ROWS.format(name=method.learner.name, with_target=with_target))
    table = table.transform(Domain(table.domain.attributes, table.domain.class_vars))
    try:
        fitted = method.learner.preprocess(table)
    except ValueError as exc:  # no column is left
        raise refuse(NO_VALUES) from exc
    if not fitted.X.shape[1]:  # the same for a sparse table, without an error
        raise refuse(NO_VALUES)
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
        raise refuse(str(exc)) from exc
    check_rows(table)
    if stays_sparse(table):
        _check_sparse(params)
    method = METHODS[params.method](params)
    name, n_rows = method.learner.name, len(table)
    ctx.progress(0.0, f"Preparing {n_rows:,} rows")
    largest = LARGEST_32 if params.method == "isolation_forest" else LARGEST
    check_values(ctx, table, "Outliers can't be found", largest)
    _check_memory(ctx, table, method)
    rows = _prepared(table, method)
    run = Run(ctx, f"{name}: {n_rows:,} rows")
    ctx.check_cancelled()
    method.get_ready(rows.learned, run.threads)
    too_long = TOO_LONG.format(name=name, rows=n_rows, columns=rows.learned.shape[1])
    if run.only_says(method.seconds, params.most_seconds, too_long):
        return {"expected_seconds": method.seconds}
    try:
        method.learn(run)
        found = _found(method, rows, run)
    except MethodFailed as exc:
        raise refuse(str(exc)) from exc
    ctx.check_cancelled()
    ctx.add_object("outliers", found, ObjectKind.OTHER, f"Outliers ({name})")
    return {
        "rows": n_rows,
        "outliers": found.n_outliers,
        "learned_from": int(np.count_nonzero(rows.is_learned)),
        "expected_seconds": method.seconds,
    }
