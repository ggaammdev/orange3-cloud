"""Tables whose categories become columns of zeros and ones, without the zeros.

Orange's learners give scikit-learn a column for each value of a category, so with a few
categories most of the matrix is zeros: four fifths of the taxi demo's, and nearly all if a
category has thousands of values. :class:`SparseRows` makes the rows that Orange's own
preprocessors make, but doesn't write the zeros if that takes less memory. This is faster too,
and more parts of a cross-validation fit side by side. For learners that can use such a matrix.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse

__all__ = ["SparseRows", "is_large", "usual_steps"]

#: Smaller matrices (rows × columns) are trained as Orange does.
LARGE_FROM = 1_000_000
#: The largest share of values that aren't zeros: each takes half as much memory again.
MOST_FILLED = 0.5


def is_large(rows: int, columns: int) -> bool:
    """Whether a matrix is so large that it is worth it to train in another way than Orange."""
    return rows * columns >= LARGE_FROM


class SparseRows:
    """What Orange's preprocessors ``usual`` (:func:`usual_steps`) make of a table, with its
    zeros left out if that is worth it."""

    def __init__(self, usual: Sequence[Any]):
        self.usual = usual

    def __call__(self, data: Any) -> Any:
        """The prepared table."""
        prepared = self.usual[0](data[:1]).domain.attributes  # no other row matters for them
        if _worth_it(data, len(prepared)):
            return self._sparse(data, prepared)
        for step in self.usual:
            data = step(data)
        return data

    def _sparse(self, data: Any, prepared: Sequence[Any]) -> Any:
        from Orange.data import Domain, Table

        matrix, means = _matrix(data)
        # The mean of a single row is the row. So Orange's own steps make the columns, which
        # fill in the means, from a table of them. They leave out columns without a value.
        filled = Table.from_numpy(Domain(prepared), means[None])
        for step in self.usual[1:]:
            filled = step(filled)
        if np.isnan(means).any():
            matrix = matrix[:, ~np.isnan(means)]
        domain = Domain(filled.domain.attributes, data.domain.class_vars, data.domain.metas)
        return Table.from_numpy(domain, matrix, data.Y, data.metas, data.W)


def _matrix(data: Any) -> tuple[sparse.csr_matrix, np.ndarray]:
    """The columns that Orange makes of those of ``data``, without the zeros and with the means
    in place of missing values, and these means: a number stays as it is, and a category
    becomes a column for each value, unless it has fewer than two."""
    kept = [(i, var) for i, var in enumerate(data.domain.attributes) if _columns(var)]
    sizes = [_columns(var) for _, var in kept]
    starts = np.cumsum([0, *sizes])
    shape = len(data), len(kept)  # each row has a value for each of them
    values, places, means = np.ones(shape), np.empty(shape, dtype=np.int32), []
    unknown = []
    for k, ((i, var), start, size) in enumerate(zip(kept, starts, sizes, strict=False)):
        column = data.X[:, i]
        missing = np.isnan(column)
        known = len(column) - np.count_nonzero(missing)
        if var.is_discrete:
            codes = np.where(missing, 0, column).astype(np.int32)
            counts = np.bincount(codes[~missing], minlength=size)
            mean = counts / known if known else np.full(size, np.nan)
            places[:, k], values[missing, k] = start + codes, 0
            if known < len(column):  # the mean of each of the category's columns
                rows = np.flatnonzero(missing)
                unknown.append((np.repeat(rows, size), start + np.arange(size), mean))
        else:
            mean = np.array([np.mean(column[~missing]) if known else np.nan])
            places[:, k], values[:, k] = start, np.where(missing, mean, column)
        means.append(mean)
    whole = len(data), int(starts[-1])
    ends = np.arange(len(data) + 1) * len(kept)
    matrix = sparse.csr_matrix((values.ravel(), places.ravel(), ends), shape=whole)
    for rows, columns, mean in unknown:
        times = len(rows) // len(columns)
        where = rows, np.tile(columns, times)
        matrix = matrix + sparse.csr_matrix((np.tile(mean, times), where), shape=whole)
    return matrix, np.concatenate(means)


def _columns(var: Any) -> int:
    """How many columns Orange makes of the column ``var``."""
    if not var.is_discrete:
        return 1
    return len(var.values) if len(var.values) > 1 else 0


def _worth_it(data: Any, columns: int) -> bool:
    """Whether the prepared rows, with so many ``columns``, are many and mostly zeros."""
    attributes = data.domain.attributes
    if hasattr(data.X, "tocsr") or any(var.sparse for var in attributes):
        return False
    filled = sum(_columns(var) > 0 for var in attributes)  # one of a category's isn't zero
    if not is_large(len(data), columns) or filled > MOST_FILLED * columns:
        return False
    return not np.isinf(data.X).any()  # scikit-learn refuses these, and says so


def usual_steps(learner: Any) -> tuple[list[Any], list[Any]] | None:
    """The preprocessors of ``learner``: those of the user, and Orange's for scikit-learn's
    learners. ``None`` if these aren't the last ones, or have other settings."""
    from Orange.preprocess import Continuize, RemoveNaNColumns, SklImpute

    steps, usual = list(learner.active_preprocessors), (Continuize, RemoveNaNColumns, SklImpute)
    last = steps[-len(usual) :]
    if [type(step) for step in last] != list(usual):
        return None
    if any(vars(step) != vars(type(step)()) for step in last):
        return None
    return steps[: -len(usual)], last
