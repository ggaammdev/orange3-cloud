"""Principal components from all rows: the ``pca`` job of Cloud PCA, and the plane of the
``project`` job for Cloud Linear Projection.

The components are those of Orange's PCA (``Orange.projection.PCA`` as its widget runs it),
up to their sign: a column for each value of a categorical feature, missing values as the
column's mean, and if the user wants, each column divided by its standard deviation, but
for times.

**Always exact.** Orange leaves the method to scikit-learn, which finds the components of a
table with more than 125 columns only approximately, unless it has ten times as many rows
(and at most 1,000 columns). Here they always come from the products of all columns with
each other (:mod:`.cross_products`), a matrix that has to fit into the memory, or for a
table with fewer rows than columns from the singular values of a copy of it. Both are
checked first. Of a sparse table with many columns, Lanczos' method finds them, as in Orange.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, ObjectKind, PCAParams
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.principal_components import (
    PrincipalComponents,
    feature_values,
    numeric_features,
)
from orangecontrib.cloud.server.ops.cross_products import (
    LEAST_AT_ONCE,
    VALUES_AT_ONCE,
    ColumnValues,
    Moments,
    moments,
    nothing_reported,
    summary,
)
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["memory_needed", "pca", "principal_components"]

#: The memory at the most (measured): in matrices of all products, for columns that all have
#: the same standard deviation and for others, and in copies of the values, for a table with
#: fewer rows than columns and for a sparse one.
EVEN_MATRICES, UNEVEN_MATRICES, WIDE_COPIES, SPARSE_COPIES = 1.5, 10, 5.5, 7
#: A sparse table with more columns than this isn't made dense, some rows at a time.
DENSE_COLUMNS = 2000
#: Larger numbers have no usable squares.
LARGEST = 1e150
#: Columns whose standard deviations differ by more than this lose digits in their products.
UNEVEN = 1e3

TOO_LARGE = (
    "The principal components of {rows:,} rows and {columns:,} columns need about "
    "{needed:.1f} GB of memory, but the machine has {free:.1f} GB free. Choose a larger "
    "machine size in Cloud settings, or fewer columns{categories}."
)
CATEGORIES = " (a categorical one counts once for each of its values: '{}' has {:,})"
INFINITE = (
    "There are no principal components, because these features have infinite or very large "
    "values: {}. Leave out the features with Select Columns, or their rows with Select Rows."
)
NO_VALUES = "None of the features has values, or more than one category."
# The messages of Orange's widget.
NO_FEATURES = "At least 1 feature is required"
NO_INSTANCES = "At least 1 data instance is required"


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.BAD_REQUEST, message)


# --------------------------------------------------------------------------
# Memory


def _stays_sparse(table: Any, n_columns: int, n_components: int) -> bool:
    """Whether the components are found without making the values dense: they then have to be
    fewer than the rows and the columns."""
    fewer = n_components < min(len(table), n_columns)
    return hasattr(table.X, "tocsr") and n_columns > DENSE_COLUMNS and fewer


def memory_needed(
    table: Any,
    variables: Sequence[Any],
    n_components: int,
    normalize: bool = True,
    made_dense: bool = False,
) -> int:
    """The memory for the components of the rows of ``table`` in the columns ``variables``.
    ``made_dense``: its values aren't sparse any more then."""
    n_rows, n_columns = len(table), len(variables)
    smaller = min(n_rows, n_columns)
    vectors = 8 * n_components * (n_columns + 4 * smaller)
    if not made_dense and _stays_sparse(table, n_columns, n_components):
        return SPARSE_COPIES * array_bytes(table) + vectors
    if n_rows < n_columns:
        return 8 * n_rows * (WIDE_COPIES * n_columns + 4 * n_rows) + vectors
    even = normalize and _is_scaled(variables).all()
    matrices = (EVEN_MATRICES if even else UNEVEN_MATRICES) * n_columns**2
    at_once = 4 * max(VALUES_AT_ONCE, LEAST_AT_ONCE * n_columns)
    return int(8 * (matrices + at_once)) + vectors


def _check_memory(ctx: JobContext, table: Any, variables: Sequence[Any], params: PCAParams) -> None:
    """Fail with ``payload_too_large`` if there isn't enough memory."""
    needed = memory_needed(table, variables, params.components, params.normalize)
    free = make_room(ctx, needed)
    if needed <= free:
        return
    largest = max(
        (var for var in table.domain.attributes if var.is_discrete),
        key=lambda var: len(var.values),
        default=None,
    )
    message = TOO_LARGE.format(
        rows=len(table),
        columns=len(variables),
        needed=needed / 1e9,
        free=free / 1e9,
        categories="" if largest is None else CATEGORIES.format(largest.name, len(largest.values)),
    )
    raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


# --------------------------------------------------------------------------
# The components


def _check_values(variables: Sequence[Any]) -> Callable[[Moments], None]:
    def check(found: Moments) -> None:
        if not found.counts.any():
            raise _refuse(NO_VALUES)
        largest = np.fmax(np.abs(found.low), np.abs(found.high))
        if (largest > LARGEST).any():
            names = (
                var.name for var, value in zip(variables, largest, strict=True) if value > LARGEST
            )
            raise _refuse(INFINITE.format(", ".join(names)))

    return check


def _is_scaled(variables: Sequence[Any]) -> np.ndarray:
    """Which columns Orange's Normalize divides by their standard deviation."""
    if all(var.attributes.get("skip-normalization", False) for var in variables):
        return np.zeros(len(variables), dtype=bool)
    return np.array([not var.is_time for var in variables], dtype=bool)


def _factors(scaled: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """What the columns are multiplied by: those ``scaled`` by one over their standard
    deviation, unless they are constant."""
    factors = np.ones(len(variances))
    scaled = scaled & (variances > 0)
    factors[scaled] = 1 / np.sqrt(variances[scaled])
    return factors


def _spectrum(products: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``n`` largest eigenvalues of a matrix of products, of which the lower triangle is
    given and which is overwritten, and their vectors, a row for each."""
    from scipy.linalg import eigh, lapack, svd

    sizes = np.sqrt(np.diagonal(products))
    scales = np.where(sizes > 0, sizes, sizes.max() or 1.0)  # constant columns count for nothing
    if scales.max() < UNEVEN * scales.min():
        last = len(products) - 1
        values, vectors = eigh(
            products,
            lower=True,
            subset_by_index=[last - n + 1, last],
            overwrite_a=True,
            check_finite=False,
        )
        return np.maximum(values[::-1], 0.0), vectors[:, ::-1].T
    # Next to the products of a time, those of other columns are lost in its rounding. The
    # singular values of a square root of the matrix are not.
    products /= scales
    products /= scales[:, None]
    root, order, rank, _ = lapack.dpstrf(products, lower=1, overwrite_a=1)
    root = np.tril(root)
    root[:, rank:] = 0.0
    root[order - 1] = root.copy()
    root *= scales[:, None]
    vectors, values, _ = svd(root, overwrite_a=True, check_finite=False)
    return np.square(values[:n]), vectors[:, :n].T


def _same_direction(vectors: np.ndarray) -> np.ndarray:
    """The rows of ``vectors``, each with the sign that scikit-learn gives it: its largest
    number is positive. Of equally large ones, as those of two categories are, the first
    one counts, and not the one that rounding makes the largest."""
    sizes = np.abs(vectors)
    largest = (sizes >= sizes.max(axis=1, keepdims=True) * (1 - 1e-9)).argmax(axis=1)
    return vectors * np.where(vectors[np.arange(len(vectors)), largest] < 0, -1.0, 1.0)[:, None]


def _by_columns(
    values: ColumnValues, n: int, normalize: bool, report: Callable[[int, int], None]
) -> tuple[Any, ...]:
    """From the products of each two columns."""
    found = moments(values, check=_check_values(values.variables), report=report)
    used = np.flatnonzero(found.counts)
    products = found.products
    if len(used) < len(found.counts):
        products = np.asfortranarray(products[np.ix_(used, used)])
    constant = found.constant[used]
    products[constant] = 0.0
    products[:, constant] = 0.0
    factors = np.ones(len(used))
    if normalize:
        scaled = _is_scaled(values.variables)[used]
        factors = _factors(scaled, np.diagonal(products) / found.n_rows)
        products *= factors[:, None]
        products *= factors
    total = np.trace(products)
    variances, vectors = _spectrum(products, min(n, len(used), found.n_rows))
    return used, found.means[used], factors, vectors, variances, total


def _by_rows(
    values: ColumnValues, n: int, normalize: bool, report: Callable[[int, int], None]
) -> tuple[Any, ...]:
    """From the values themselves, of a table with fewer rows than columns."""
    from scipy.linalg import svd

    n_rows, n_columns = values.shape
    found = summary(values, report)
    _check_values(values.variables)(found)
    X = np.empty(values.shape, order="F")
    for columns in values.slices(1):
        report(columns.start, n_columns)
        np.subtract(values.part(slice(None), columns), found.means[columns], out=X[:, columns])
    X[np.isnan(X)] = 0.0
    X[:, found.constant] = 0.0
    used = np.flatnonzero(found.counts)
    X = X if len(used) == n_columns else X[:, used]
    factors = np.ones(len(used))
    if normalize:
        factors = _factors(_is_scaled(values.variables)[used], np.square(X).mean(axis=0))
        X *= factors
    total = np.square(X).sum()
    n = min(n, len(used), n_rows)
    _, sizes, vectors = svd(X, full_matrices=False, overwrite_a=True, check_finite=False)
    return used, found.means[used], factors, vectors[:n], np.square(sizes[:n]), total


def _of_sparse(
    values: ColumnValues, n: int, normalize: bool, report: Callable[[int, int], None]
) -> tuple[Any, ...]:
    """From the values of a sparse table with many columns, without making it dense: by
    Lanczos' method, as Orange does, which stops when nothing changes any more."""
    from scipy.sparse.linalg import LinearOperator, svds

    X = feature_values(values.table, values.variables).tocsr(copy=True).astype(float)
    n_rows, n_columns = X.shape
    missing = np.isnan(X.data)
    counts = n_rows - np.bincount(X.indices[missing], minlength=n_columns)
    X.data[missing] = 0.0
    low, high = (extreme(axis=0).toarray().ravel() for extreme in (X.min, X.max))
    means = np.asarray(X.sum(axis=0)).ravel() / np.maximum(counts, 1)
    _check_values(values.variables)(Moments(n_rows, counts, means, low, high))
    X.data[missing] = means[X.indices[missing]]
    factors, used = np.ones(n_columns), np.flatnonzero(counts)
    stored = np.bincount(X.indices, minlength=n_columns)
    variances = np.bincount(X.indices, np.square(X.data - means[X.indices]), n_columns)
    variances = (variances + (n_rows - stored) * np.square(means)) / n_rows
    variances[(stored == n_rows) & (low == high)] = 0.0
    if normalize:
        factors = _factors(_is_scaled(values.variables), variances)
        X.data *= factors[X.indices]
    X, center = X[:, used], (means * factors)[used]
    turned = X.T.tocsr()

    def times(vectors: np.ndarray) -> np.ndarray:
        report(1, 2)  # how many more there will be isn't known
        return X @ vectors - center @ vectors

    def turned_times(vectors: np.ndarray) -> np.ndarray:
        sums = vectors.sum(axis=0)
        return turned @ vectors - (np.outer(center, sums) if vectors.ndim > 1 else center * sums)

    operator = LinearOperator(X.shape, times, turned_times, times, float, turned_times)
    start = np.random.default_rng(0).uniform(-1, 1, min(X.shape))
    _, sizes, vectors = svds(operator, min(n, *X.shape), v0=start)
    total = (variances * np.square(factors))[used].sum() * n_rows
    return used, means[used], factors[used], vectors[::-1], np.square(sizes[::-1]), total


def principal_components(
    table: Any,
    variables: Sequence[Any],
    n: int,
    normalize: bool = True,
    report: Callable[[int, int], None] = nothing_reported,
) -> PrincipalComponents:
    """The first ``n`` principal components of all rows of ``table`` in the columns
    ``variables`` (numeric ones, or formulas that give numbers); fewer if there are fewer
    rows or columns. ``report`` is called as by :func:`~.cross_products.moments`."""
    values = ColumnValues(table, variables)
    n_rows, n_columns = values.shape
    if _stays_sparse(table, n_columns, n):
        method = _of_sparse
    else:
        method = _by_columns if n_columns <= n_rows else _by_rows
    found = method(values, n, normalize, report)
    used, means, factors, vectors, variances, total = found
    with np.errstate(invalid="ignore"):
        ratio = variances / total if len(table) > 1 else np.full(len(variances), np.nan)
    return PrincipalComponents(used, means, factors, _same_direction(vectors), ratio)


# --------------------------------------------------------------------------
# The job


@operation(JobKind.PCA)
def pca(ctx: JobContext) -> dict[str, Any]:
    """Find the principal components of ``inputs["data"]``, with :class:`PCAParams`. The
    result is the object ``components``, a :class:`PrincipalComponents`, and the value
    ``rows``."""
    table = ctx.table("data")
    try:
        params = PCAParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise _refuse(str(exc)) from exc
    n_rows = len(table)
    if not table.domain.attributes:
        raise _refuse(NO_FEATURES)
    if not n_rows:
        raise _refuse(NO_INSTANCES)
    variables = numeric_features(table.domain)
    if not variables:
        raise _refuse(NO_VALUES)
    _check_memory(ctx, table, variables, params)
    status = f"Computing the components of {n_rows:,} rows"
    ctx.progress(0.0, status)

    def report(done: int, total: int) -> None:
        ctx.check_cancelled()
        ctx.progress(0.9 * done / total, status)

    found = principal_components(table, variables, params.components, params.normalize, report)
    ctx.check_cancelled()
    ctx.add_object("components", found, ObjectKind.OTHER, "Principal components")
    return {"rows": n_rows}
