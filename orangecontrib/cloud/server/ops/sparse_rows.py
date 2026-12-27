"""Logistic Regression on many rows with categories, trained on a sparse matrix.

Orange's learner gives scikit-learn a column of zeros and ones for each value of a category,
so with a few categories most of the matrix is zeros: four fifths of the taxi demo's. Each step
of the training goes through all of them, on tens of gigabytes, and the memory's speed is the
limit, not the cores. Without the zeros (:class:`SparseRows`) the training takes a third of the
time on one core, and so little memory that several folds fit side by side.

It is the same training: scikit-learn's own (solver ``lbfgs``), on the same numbers. But the sums
are added up in another order, so their last digits differ. Where the training ends before it
has settled, as it often does with Orange's 100 iterations and columns that aren't normalized,
the coefficients then differ too, about as much as Orange's own on two kinds of computers.

So it is only for large tables that are mostly zeros (:data:`LARGE_FROM`, :data:`MOST_FILLED`).
All others are trained as Orange does, with the same result to the last digit, and so is every
learner with other settings, whose solvers treat sparse data differently.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from scipy import sparse

__all__ = ["SparseRows", "trained_sparse"]

#: Smaller matrices (rows × columns) are trained in seconds as they are.
LARGE_FROM = 10_000_000
#: The largest share of values that aren't zeros: each takes half as much memory again.
MOST_FILLED = 0.5
#: So many values (rows × columns) are prepared at a time, with the zeros: 40 MB.
BLOCK_VALUES = 5_000_000


class SparseRows:
    """What Orange's preprocessors ``usual`` (:func:`_usual_steps`) make of a table, with its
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

        columns, rows = Domain(prepared), max(1, BLOCK_VALUES // len(prepared))
        blocks, sums, known = [], np.zeros(len(prepared)), np.zeros(len(prepared))
        for start in range(0, len(data), rows):
            values = data[start : start + rows].transform(columns).X
            sums += np.nansum(values, axis=0)
            known += np.count_nonzero(~np.isnan(values), axis=0)
            blocks.append(sparse.csr_matrix(values))  # missing values aren't zeros
        matrix = sparse.vstack(blocks, format="csr")
        del blocks
        means = np.full(len(prepared), np.nan)
        np.divide(sums, known, out=means, where=known > 0)
        missing = np.isnan(matrix.data)
        matrix.data[missing] = means[matrix.indices[missing]]
        if not known.all():  # Orange leaves out columns without a value
            matrix = matrix[:, known > 0]
        # The mean of a single row is the row. So Orange's own steps make the columns, which
        # fill in the means, from a table of them.
        filled = Table.from_numpy(columns, means[None])
        for step in self.usual[1:]:
            filled = step(filled)
        domain = Domain(filled.domain.attributes, data.domain.class_vars, data.domain.metas)
        return Table.from_numpy(domain, matrix, data.Y, data.metas, data.W)


def _worth_it(data: Any, columns: int) -> bool:
    """Whether the prepared rows, with so many ``columns``, are many and mostly zeros."""
    attributes = data.domain.attributes
    if hasattr(data.X, "tocsr") or any(var.sparse for var in attributes):
        return False
    # Of a category's columns one isn't zero, and it has none if it has fewer than two values.
    filled = sum(not var.is_discrete or len(var.values) > 1 for var in attributes)
    return len(data) * columns >= LARGE_FROM and filled <= MOST_FILLED * columns


def _usual_steps(learner: Any) -> tuple[list[Any], list[Any]] | None:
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


def _same_when_sparse(learner: Any) -> bool:
    """Whether ``learner`` does the same with a sparse matrix. The solvers of the L1 penalty
    take other steps for the intercept then."""
    from Orange.classification import LogisticRegressionLearner

    if type(learner) is not LogisticRegressionLearner:
        return False
    solver, penalty = learner.params.get("solver"), learner.params.get("penalty")
    return solver == "lbfgs" or (solver == "auto" and penalty != "l1")


@contextmanager
def trained_sparse(learners: Iterable[Any]) -> Iterator[None]:
    """While this lasts, those of the ``learners`` that may prepare their rows with
    :class:`SparseRows`."""
    names, changed = ("preprocessors", "use_default_preprocessors"), []
    try:
        for learner in filter(_same_when_sparse, learners):
            if (steps := _usual_steps(learner)) is None:
                continue
            first, usual = steps
            changed.append((learner, {k: v for k, v in vars(learner).items() if k in names}))
            learner.preprocessors = (*first, SparseRows(usual))
            learner.use_default_preprocessors = False
        yield
    finally:
        for learner, before in changed:
            for name in names:
                vars(learner).pop(name, None)
            vars(learner).update(before)
