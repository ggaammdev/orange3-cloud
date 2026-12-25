"""Projections of a table's rows into a plane: the ``project`` job, for Cloud Linear
Projection, Cloud Radviz and Cloud FreeViz.

Orange's own classes find the projection, on all rows of the table: its LDA with the
settings of Orange's Linear Projection, and the scaling of its Radviz and FreeViz. The PCA is
that of Cloud PCA (:mod:`.pca`), whose components are Orange's.
The answer is a :class:`~orangecontrib.cloud.protocol.projections.Projection`, a few
numbers from which everything else follows. The circular placement needs nothing from the
rows, so the add-on has it without a job.

**Missing values.** As in Orange, LDA and PCA fill in the column's average, and Radviz and
FreeViz leave out the rows with a missing value in one of the columns. An infinite value
counts as missing. For LDA, and for FreeViz with a numeric target, so does a row without a
target, where Orange stops with an error or doesn't move the anchors. In FreeViz with
classes, a row without one is a class of its own, as in Orange.

**FreeViz** is optimized in jobs of a few seconds, each from where the last one ended: the
widget shows the anchors after each of them, and stops at once. It is Orange's
optimization, step by step, with its rule for when to stop (:func:`_optimize`): only the
forces between the rows are added up in another way (:mod:`.pair_forces`).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ProjectParams, ProjectResult
from orangecontrib.cloud.protocol.projections import Projection, circular_anchors
from orangecontrib.cloud.server.ops.pair_forces import EVERY_PAIR, PairForces
from orangecontrib.cloud.server.ops.pca import principal_components
from orangecontrib.cloud.server.ops.stats.columns import StatsError, column_values, variable
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["fitted", "plain_variable", "project", "projector"]

#: Orange's FreeViz looks after this many iterations whether the anchors still move.
ROUND = 10
#: Bytes per value while a projection is found, and per row besides; for FreeViz' forces per
#: row, and for each thread that computes them.
VALUE_BYTES, ROW_BYTES = 32, 60
FORCES_ROW_BYTES, FORCES_THREAD_BYTES = 900, 50_000_000

TOO_LARGE = (
    "Projecting {rows:,} rows of {columns:,} columns needs about {needed:.1f} GB of memory, "
    "but the machine has {free:.1f} GB free. Choose a larger machine size in Cloud settings, "
    "or fewer columns."
)
FEW_CLASSES = "LDA needs a categorical target with at least three distinct values in the data."
# The messages of Orange's widgets.
NO_VALID_DATA = "No projection due to no valid data"
ONE_CLASS = "Target variable must have at least two unique values."
FEW_ROWS = "Number of features exceeds the number of instances."
CONSTANT = "All data columns are constant."
FAILED = "An error occurred while projecting data.\n{}"


def _check_memory(ctx: JobContext, n_rows: int, params: ProjectParams) -> None:
    """Fail with ``payload_too_large`` if there isn't enough memory."""
    needed = n_rows * (VALUE_BYTES * (len(params.columns) + 1) + ROW_BYTES)
    if params.method == "freeviz":
        needed += n_rows * FORCES_ROW_BYTES + worker_threads() * FORCES_THREAD_BYTES
    free = make_room(ctx, needed)
    if needed > free:
        message = TOO_LARGE.format(
            rows=n_rows, columns=len(params.columns), needed=needed / 1e9, free=free / 1e9
        )
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


def plain_variable(table: Any, index: int) -> Any:
    """A copy of a column's variable for a new table that has its values: without its
    formula, and not sparse, which Orange doesn't normalize."""
    var = variable(table, index).copy(compute_value=None)
    var.sparse = False
    return var


def _data(ctx: JobContext, table: Any, params: ProjectParams) -> Any:
    """A table with only the columns to project, as its features, and the target, without
    the rows that can't take part."""
    from Orange.data import Domain, Table

    def values(index: int) -> np.ndarray:
        ctx.check_cancelled()
        if not variable(table, index).is_primitive():
            raise StatsError(f"'{variable(table, index).name}' is a text column.")
        column = column_values(table, variable(table, index))
        column[~np.isfinite(column)] = np.nan
        return column

    X = np.empty((len(table), len(params.columns)))
    for i, index in enumerate(params.columns):
        X[:, i] = values(index)
    attributes = [plain_variable(table, index) for index in params.columns]
    if params.target is None:
        return Table.from_numpy(Domain(attributes), X)
    if params.target in params.columns:
        raise StatsError("The target can't be projected.")
    target = plain_variable(table, params.target)
    y = values(params.target)
    known = np.ones(len(X), dtype=bool)
    if params.method == "lda" or target.is_continuous:
        known &= ~np.isnan(y)
    if params.method == "freeviz":
        known &= ~np.isnan(X).any(axis=1)
    if not known.all():
        X, y = X[known], y[known]
    return Table.from_numpy(Domain(attributes, target), X, y)


def _problem(data: Any, n_rows: int, params: ProjectParams) -> str | None:
    """Why ``data``, from a table of ``n_rows`` rows, can't be projected; ``None`` if it can."""
    if params.method == "lda" and len(np.unique(data.Y)) < 3:
        return FEW_CLASSES
    missing = np.isnan(data.X)
    if params.method in ("radviz", "freeviz"):
        missing = missing.any(axis=1)
    if missing.all():  # or there are no rows
        return NO_VALID_DATA
    if params.method != "freeviz":
        return None
    if len(params.columns) > n_rows:
        return FEW_ROWS
    known = data.Y[~np.isnan(data.Y)]
    if data.domain.class_var.is_discrete and len(np.unique(known)) < 2:
        return ONE_CLASS
    return CONSTANT if not np.ptp(data.X, axis=0).any() else None


def projector(method: str) -> Any:
    """Orange's projector with the settings of its widget. The PCA is for the rankings, whose
    scores can depend on its last digits; :func:`fitted` finds the one that is drawn."""
    from Orange.preprocess import Normalize
    from Orange.projection import LDA, PCA, FreeViz, RadViz

    if method == "lda":
        return LDA(solver="eigen", n_components=2)
    if method == "pca":
        # For many columns, scikit-learn begins with random numbers: the same each time.
        pca = PCA(n_components=2, random_state=0)
        pca.preprocessors = (*PCA.preprocessors, Normalize())
        return pca
    return RadViz() if method == "radviz" else FreeViz(scale=False, center=False)


def _orange_steps(var: Any) -> tuple[Any, float, float, float]:
    """What Orange's preprocessors did to a column: its own variable, what was taken off its
    values, what they were multiplied by then, and what stands for a missing one."""
    from Orange.preprocess.impute import ReplaceUnknowns
    from Orange.preprocess.transformation import Normalizer

    offset, factor, average = 0.0, 1.0, 0.0
    while var.compute_value is not None:
        step = var.compute_value
        if isinstance(step, Normalizer):
            offset, factor = step.offset, step.factor
        elif isinstance(step, ReplaceUnknowns):
            average = step.value
        var = step.variable
    return var, offset, factor, average


def _numbers(domain: Any, columns: Any, anchors: np.ndarray, method: str) -> Projection:
    """The projection with these ``anchors`` for the attributes of ``domain``, which
    Orange's preprocessors made from ``columns``. Orange drops those without any value,
    which then have no part in it."""
    found = {}
    for var, anchor in zip(domain.attributes, anchors, strict=True):
        source, *numbers = _orange_steps(var)
        found[source.name] = anchor, *numbers
    nothing = np.zeros(anchors.shape[1]), 0.0, 1.0, 0.0
    numbers = [found.get(var.name, nothing) for var in columns]
    anchors, offsets, factors, averages = zip(*numbers, strict=True)
    fill = tuple(float(x) for x in averages) if method == "lda" else None
    return Projection.of(np.array(anchors), offsets, factors, fill=fill, by_sum=method == "radviz")


def _principal_plane(data: Any) -> Projection:
    """The first two principal components, as Orange's widget computes them."""
    columns = data.domain.attributes
    found = principal_components(data, columns, 2)
    anchors, means = np.zeros((len(columns), len(found))), np.zeros(len(columns))
    factors = np.ones(len(columns))
    anchors[found.columns] = found.loadings.T
    means[found.columns], factors[found.columns] = found.means, found.factors
    return Projection.of(anchors, means, factors, fill=tuple(means.tolist()))


def fitted(data: Any, method: str) -> Projection:
    """The projection that Orange's projector gives; for FreeViz, that with its scaling and
    the anchors on a circle."""
    if method == "pca":
        return _principal_plane(data)
    if method == "freeviz":
        domain = projector(method).preprocess(data).domain
        anchors = circular_anchors(len(data.domain.attributes))
    else:
        model = projector(method)(data)
        domain, anchors = model.pre_domain, np.asarray(model.components_).T
    return _numbers(domain, data.domain.attributes, anchors, method)


# --------------------------------------------------------------------------
# FreeViz


def _steps(
    ctx: JobContext, data: Any, projection: Projection, params: ProjectParams, run: Any
) -> Iterator[np.ndarray]:
    """The anchors after each iteration of Orange's FreeViz, as long as they move."""
    from Orange.projection import FreeViz

    discrete = data.domain.class_var.is_discrete
    forces = PairForces(data.Y, discrete, run, ctx.check_cancelled)

    class AllRows(FreeViz):
        """Orange's FreeViz, with the forces of all pairs of rows from :class:`PairForces`."""

        @classmethod
        def freeviz_gradient(cls, X, y, embedding, *, gravity=None, **_):
            forces_ = forces(embedding[:, 0] + 1j * embedding[:, 1], gravity)
            return X.T @ np.column_stack([forces_.real, forces_.imag])

    X = (data.X - projection.offsets) * projection.factors
    anchors = projection.anchors
    while True:
        last = anchors
        _, anchors, _, _ = AllRows.freeviz(
            X,
            data.Y,
            center=False,
            scale=False,
            maxiter=1,
            initial=last,
            gravity=params.gravity,
            is_class_discrete=discrete,
        )
        # Orange makes no step of less than 1e-5.
        if np.allclose(last, anchors, rtol=0, atol=1e-9):
            return
        yield anchors


def _optimize(
    ctx: JobContext, data: Any, projection: Projection, params: ProjectParams
) -> ProjectResult:
    """Go on with FreeViz from the anchors of ``projection`` for the job's time, and by at
    least one iteration. As Orange's widget, it is ``done`` when the last :data:`ROUND`
    iterations have moved the anchors by less than 0.0001."""
    end = time.monotonic() + params.seconds
    iteration, moved, done = params.iteration, None, False
    before = projection.anchors if params.ten_before is None else np.array(params.ten_before)
    anchors = projection.anchors
    with ThreadPoolExecutor(worker_threads()) as threads:
        for anchors in _steps(ctx, data, projection, params, threads):
            iteration += 1
            if iteration % ROUND == 0:
                moved = float(np.abs(before - anchors).max())
                done = bool(np.allclose(before, anchors, rtol=1e-5, atol=1e-4))
                before = anchors
            if done or time.monotonic() >= end:
                break
        else:
            done = True
    return ProjectResult(
        projection=projection.with_anchors(anchors),
        iteration=iteration,
        ten_before=before.tolist(),
        moved=moved,
        done=done,
        every_pair=len(data) <= EVERY_PAIR,
    )


# --------------------------------------------------------------------------
# The job


@operation(JobKind.PROJECT)
def project(ctx: JobContext) -> dict[str, Any]:
    """Find a projection of ``inputs["data"]`` (see the module's documentation), with
    :class:`ProjectParams`. The result is a :class:`ProjectResult`."""
    table = ctx.table("data")
    try:
        params = ProjectParams.model_validate(ctx.params)
        _check_memory(ctx, len(table), params)
        ctx.progress(0.0, f"Reading {len(table):,} rows")
        data = _data(ctx, table, params)
    except (StatsError, ValidationError) as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    problem = _problem(data, len(table), params)
    if problem is not None:
        raise OperationError(ErrorCode.BAD_REQUEST, problem)
    ctx.progress(0.3, f"Projecting {len(data):,} rows")
    try:
        projection = params.start or fitted(data, params.method)
    except np.linalg.LinAlgError as exc:  # LDA, for example of a constant column
        raise OperationError(ErrorCode.BAD_REQUEST, FAILED.format(exc)) from exc
    ctx.check_cancelled()
    result = ProjectResult(projection=projection)
    if params.method == "freeviz" and params.seconds:
        result = _optimize(ctx, data, projection, params)
    return result.model_dump(mode="json")
