"""Logistic Regression on large tables, in tens of steps instead of hundreds or thousands.

scikit-learn's solver (``lbfgs``) needs few steps if the columns are about equally large and
not related to each other, and very many otherwise. Orange's data is seldom like that: a
distance in miles stands next to an amount in dollars, and the columns that Orange makes of a
category always add up to one. Orange's widget lets the solver go on for 10,000 steps.

So :class:`LargeLogisticRegression` minimizes the same function with the same method, but first
changes the variables (:class:`_Variables`): in the new ones, the columns are about equally large
and not related. This changes the way to the minimum, not the minimum. It works for any number of
target values and of columns, with and without zeros left out
(:mod:`~orangecontrib.cloud.server.ops.sparse_rows`). Blocks of rows are added up side by side,
on as many cores as the learner has.

There is one minimum, and ``lbfgs`` often stops before it. This gets closer, so the
coefficients differ a little from Orange's. Small tables are trained as Orange does, with the
same result to the last digit, and so are learners with the L1 penalty or another solver.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from orangecontrib.cloud.server.ops.sparse_rows import SparseRows, is_large, usual_steps

__all__ = ["LargeLogisticRegression", "trained_large"]

#: So many values are added up at a time by each core.
BLOCK_VALUES = 1_000_000
#: How the columns are related is seen in so many rows, or fewer if they have more values.
SAMPLE_ROWS, SAMPLE_VALUES = 50_000, 20_000_000
#: With more columns, only their sizes are evened out: the relations take too long to find.
MOST_RELATED = 2_000
#: Directions in which the columns hardly differ count as at least so large, for rounding errors,
#: and so does the spread of a column, as a share of its mean square.
LEAST_SIZE, LOST = 1e-10, 1e-14
#: The steps end when the gradient in the new variables is this share of the learner's ``tol``.
TOLERANCE = 0.1


@dataclass
class _Rows:
    """What the function is a sum over. ``weights`` add up to 1."""

    X: Any
    codes: np.ndarray
    weights: np.ndarray
    intercept: bool
    pool: ThreadPoolExecutor

    @cached_property
    def blocks(self) -> list[tuple[Any, slice]]:
        """Some rows of ``X`` at a time, and which they are. They aren't copies: to cut them out
        for each step took three times as long as the step."""
        rows, columns = self.X.shape
        stored = self.X.nnz if hasattr(self.X, "tocsr") else rows * columns
        size = max(1, BLOCK_VALUES * rows // max(1, stored))
        blocks = [slice(start, min(start + size, rows)) for start in range(0, rows, size)]
        return [(_view(self.X, block), block) for block in blocks]

    def summed(self, work: Callable[[Any, slice], tuple]) -> tuple:
        """The sums of what ``work`` returns for each block of rows."""
        results = self.pool.map(lambda block: work(*block), self.blocks)
        totals = next(results)
        for each in results:  # one after the other: all at once may take much memory
            totals = tuple(total + part for total, part in zip(totals, each, strict=True))
        return totals

    @cached_property
    def moments(self) -> tuple[np.ndarray, np.ndarray]:
        """The mean and the mean square of each column."""

        def work(X: Any, block: slice) -> tuple:
            weights, squares = self.weights[block], X.multiply(X) if hasattr(X, "tocsr") else X * X
            return X.T @ weights, squares.T @ weights

        return self.summed(work)

    def loss(self, coefficients: np.ndarray) -> tuple[float, np.ndarray]:
        """The mean loss and its gradient. ``coefficients`` have a column for each target value
        (one if there are two values), and the intercepts in the last row."""
        columns = self.X.shape[1]

        def work(X: Any, block: slice) -> tuple:
            raw = X @ coefficients[:columns]
            if self.intercept:
                raw += coefficients[columns]
            loss, slope = _losses(raw, self.codes[block])
            weights = self.weights[block]
            slope *= weights[:, None]
            return loss @ weights, X.T @ slope, slope.sum(axis=0)

        loss, gradient, intercepts = self.summed(work)
        return loss, np.vstack([gradient, intercepts]) if self.intercept else gradient


def _view(X: Any, block: slice) -> Any:
    """Some rows of a matrix, which use its memory: SciPy would copy those of a sparse one."""
    if not hasattr(X, "tocsr"):
        return X[block]
    ends = X.indptr[block.start : block.stop + 1]
    values = slice(ends[0], ends[-1])
    parts = X.data[values], X.indices[values], ends - ends[0]
    return type(X)(parts, shape=(block.stop - block.start, X.shape[1]), copy=False)


def _losses(raw: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The loss of each row, and how it changes with its ``raw`` predictions."""
    if raw.shape[1] == 1:
        raw = raw[:, 0]
        # With NumPy's exp and log1p, which take several values at a time, unlike logaddexp.
        less = np.exp(-np.abs(raw))
        likely = 1 / (1 + less)
        slope = np.where(raw > 0, likely, less * likely) - codes
        return np.log1p(less) + np.maximum(raw, 0) - codes * raw, slope[:, None]
    rows = np.arange(len(raw))
    raw -= raw.max(axis=1, keepdims=True)
    slope = np.exp(raw)
    total = slope.sum(axis=1)
    loss = np.log(total) - raw[rows, codes]
    slope /= total[:, None]
    slope[rows, codes] -= 1
    return loss, slope


class _Variables:
    """The change of variables: from differences from the columns' means, in units in which the
    function curves about equally in all directions, to the coefficients and the intercepts.

    ``varies`` has a number for each target value: the function curves with its square, and rare
    values change it less. The penalty is the same for all, so it counts for more beside the data
    if a value is rare, and each value has units of its own."""

    def __init__(self, rows: _Rows, penalty: float, varies: np.ndarray):
        means, squares = rows.moments
        self.means = means if rows.intercept else np.zeros(len(means))
        spread = np.maximum(squares - self.means**2, LOST * squares)
        self.intercept = rows.intercept
        self.varies, penalties = varies, penalty / varies**2
        #: The directions as a matrix. If there are many columns, each is a direction.
        self.directions = None
        if 0 < len(means) <= MOST_RELATED:
            self.directions, sizes = _unrelated(rows, self.means, spread, penalties)
        else:
            sizes = spread[:, None] + penalties
        #: The unit of each direction (a row) for each target value (a column).
        self.units = _inverse_root(sizes) / varies

    def coefficients(self, variables: np.ndarray) -> np.ndarray:
        """The coefficients, with the intercepts in the last row, for ``variables``."""
        columns = len(self.means)
        of_columns = self.units * variables[:columns]
        if self.directions is not None:
            of_columns = self.directions @ of_columns
        if not self.intercept:
            return of_columns
        return np.vstack([of_columns, variables[columns] / self.varies - self.means @ of_columns])

    def gradient(self, gradient: np.ndarray) -> np.ndarray:
        """How the function changes with the variables, from how it does with the coefficients."""
        columns = len(self.means)
        of_columns = gradient[:columns]
        if self.intercept:
            of_columns = of_columns - self.means[:, None] * gradient[columns]
        if self.directions is not None:
            of_columns = self.directions.T @ of_columns
        of_columns = self.units * of_columns
        if not self.intercept:
            return of_columns
        return np.vstack([of_columns, gradient[columns] / self.varies])


def _inverse_root(sizes: np.ndarray) -> np.ndarray:
    return np.divide(1, np.sqrt(sizes), out=np.zeros(sizes.shape), where=sizes > 0)


def _unrelated(
    rows: _Rows, means: np.ndarray, spread: np.ndarray, penalties: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Directions in which the columns are unrelated, as the columns of a matrix, and how large
    they are in each with each of the ``penalties``. How the columns are related is seen in a
    sample of the rows, and how much they vary is their ``spread``."""
    from scipy.linalg import eigh

    count, columns = rows.X.shape
    size = min(count, SAMPLE_ROWS, max(1, SAMPLE_VALUES // columns))
    chosen = np.sort(np.random.default_rng(0).choice(count, size, replace=False))
    X = rows.X[chosen]
    X = (X.toarray() if hasattr(X, "tocsr") else X) - means
    related = X.T @ (X * rows.weights[chosen, None])
    seen = np.sqrt(np.diag(related))
    least = penalties.min()
    factors = _inverse_root(spread + least)
    ratio = factors * np.divide(np.sqrt(spread), seen, out=np.zeros(columns), where=seen > 0)
    related *= ratio * ratio[:, None]
    np.fill_diagonal(related, 1.0)  # with the least penalty
    values, directions = eigh(related)
    directions /= np.sqrt(np.maximum(values, LEAST_SIZE * values[-1]))
    directions *= factors[:, None]
    more = penalties - least
    if not more.any():
        return directions, np.ones((columns, len(penalties)))
    # Now the size is 1 in every direction with the least penalty. Turned like this, they stay
    # unrelated with any other, and only their sizes change: one turn does for all values.
    values, turned = eigh(directions.T @ directions)
    return directions @ turned, 1 + np.maximum(values, 0)[:, None] * more


def _minimum(rows: _Rows, penalty: float, tol: float, most: int) -> tuple[np.ndarray, int]:
    """The coefficients with the least loss and ``penalty``, and the number of steps."""
    from scipy.optimize import minimize
    from threadpoolctl import threadpool_limits

    columns = rows.X.shape[1]
    shares = np.bincount(rows.codes, weights=rows.weights)
    if len(shares) == 2:
        start, shares = np.log(shares[1:] / shares[0]), shares[1:]
    else:
        start = np.log(shares) - np.log(shares).mean()
    varies = np.sqrt(shares * (1 - shares))
    changed = _Variables(rows, penalty, varies)
    first = np.zeros((columns + rows.intercept, len(shares)))
    first[columns:] = start

    def back(variables: np.ndarray) -> np.ndarray:
        return first + changed.coefficients(variables.reshape(first.shape))

    def function(variables: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients = back(variables)
        loss, gradient = rows.loss(coefficients)
        loss += penalty / 2 * np.sum(coefficients[:columns] ** 2)
        gradient[:columns] += penalty * coefficients[:columns]
        return loss, changed.gradient(gradient).ravel()

    options = {"maxiter": most, "gtol": TOLERANCE * tol, "maxls": 50, "maxcor": 20}
    options["ftol"] = 64 * np.finfo(float).eps  # as scikit-learn
    settings = {"jac": True, "method": "L-BFGS-B", "options": options}
    with threadpool_limits(limits=1, user_api="blas"):  # the blocks are side by side
        found = minimize(function, np.zeros(first.size), **settings)
    return back(found.x), found.nit


class LargeLogisticRegression(LogisticRegression):
    """scikit-learn's, but :meth:`fit` returns a ``LogisticRegression`` that it trained in
    another way if the table is large."""

    def fit(self, X: Any, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Any:
        """The trained ``LogisticRegression``."""
        model = LogisticRegression(**self.get_params())
        classes, codes = np.unique(y, return_inverse=True)
        if is_large(*X.shape) and len(classes) > 1:
            weights = self._weights(classes, y, codes, sample_weight)
            if self._trained(model, X, codes, weights):
                model.classes_, model.n_features_in_ = classes, X.shape[1]
                return model
        return model.fit(X, y, sample_weight=sample_weight)

    def _weights(self, classes: Any, y: Any, codes: Any, sample_weight: Any) -> np.ndarray:
        from sklearn.utils.class_weight import compute_class_weight

        weights = np.ones(len(y)) if sample_weight is None else np.array(sample_weight, float)
        if self.class_weight is not None:
            given = {"sample_weight": weights}  # not in all versions
            known = inspect.signature(compute_class_weight).parameters
            given = {name: value for name, value in given.items() if name in known}
            weights *= compute_class_weight(self.class_weight, classes=classes, y=y, **given)[codes]
        return weights

    def _trained(self, model: Any, X: Any, codes: np.ndarray, weights: np.ndarray) -> bool:
        """Set the coefficients of ``model``. ``False`` if there are none for such numbers."""
        from joblib import effective_n_jobs

        total = weights.sum()
        if weights.min() < 0 or not np.all(np.bincount(codes, weights=weights) > 0):
            return False
        penalty = 0.0 if self.penalty is None else 1 / (self.C * total)
        X = X.tocsr() if hasattr(X, "tocsr") else X
        with ThreadPoolExecutor(effective_n_jobs(self.n_jobs)) as pool:
            rows = _Rows(X, codes, weights / total, bool(self.fit_intercept), pool)
            if not np.isfinite(rows.moments).all():
                return False
            found, steps = _minimum(rows, penalty, self.tol, self.max_iter)
        if not np.isfinite(found).all():
            return False
        if found.shape[1] > 1:
            # The same added for each target value changes no prediction. The penalty is least,
            # and scikit-learn's result is, where they add up to zero.
            found -= found.mean(axis=1, keepdims=True)
        columns = X.shape[1]
        model.coef_ = np.ascontiguousarray(found[:columns].T)
        model.intercept_ = found[columns] if self.fit_intercept else np.zeros(found.shape[1])
        model.n_iter_ = np.array([steps], dtype=np.int32)
        return True


def _same_minimum(learner: Any) -> bool:
    """Whether ``learner`` looks for the minimum that :func:`_minimum` finds."""
    from Orange.classification import LogisticRegressionLearner

    if type(learner) is not LogisticRegressionLearner or learner.params.get("dual"):
        return False
    solver, penalty = learner.params.get("solver"), learner.params.get("penalty")
    return solver in ("lbfgs", "auto") and penalty in ("l2", None)


@contextmanager
def trained_large(learners: Iterable[Any]) -> Iterator[None]:
    """While this lasts, those of the ``learners`` that are Orange's Logistic Regression train
    large tables with :class:`LargeLogisticRegression`, without zeros if there are many."""
    names, changed = ("__wraps__", "preprocessors", "use_default_preprocessors"), []
    try:
        for learner in filter(_same_minimum, learners):
            changed.append((learner, {k: v for k, v in vars(learner).items() if k in names}))
            learner.__wraps__ = LargeLogisticRegression
            if (steps := usual_steps(learner)) is not None:
                first, usual = steps
                learner.preprocessors = (*first, SparseRows(usual))
                learner.use_default_preprocessors = False
        yield
    finally:
        for learner, before in changed:
            for name in names:
                vars(learner).pop(name, None)
            vars(learner).update(before)
