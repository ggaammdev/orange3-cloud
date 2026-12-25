"""The four methods of Orange's Outliers, for all rows of a table and on all cores.

Each :class:`Method` learns from the rows and judges them with the numbers of Orange's
learner of the same name, that is, of scikit-learn's estimators with Orange's parameters:

* **One class SVM:** scikit-learn fits it on one core, in a time that grows with the square
  of the rows. It can't be interrupted, so a process does it, which ends when the job is
  cancelled. The rows are judged some at a time, on all cores.
* **Covariance Estimator:** on all cores, see :mod:`.robust_covariance`.
* **Local Outlier Factor:** on all cores, see :mod:`.outlier_factor`. Its time grows with the
  square of the rows too, unless there are few columns.
* **Isolation Forest:** a hundred trees of 256 rows each. The rows' scores take most of the
  time, and are computed once. scikit-learn does it twice, for the threshold and to judge.

Before it learns, a method says how long it will take (:attr:`Method.seconds`). It finds out
by timing a small part of the work, because that depends on the values, not only on their
number.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from Orange.classification import (
    EllipticEnvelopeLearner,
    IsolationForestLearner,
    LocalOutlierFactorLearner,
    OneClassSVMLearner,
)
from sklearn.base import clone

from orangecontrib.cloud.protocol.jobs import OutliersParams
from orangecontrib.cloud.server.ops import outlier_factor, robust_covariance
from orangecontrib.cloud.server.ops.parallel import Report, in_processes, in_threads
from orangecontrib.cloud.server.resources import memory_budget, worker_threads
from orangecontrib.cloud.server.worker import JobContext

__all__ = ["METHODS", "Method", "MethodFailed", "Run"]

#: Which rows are outliers, and their squared Mahalanobis distances if the method has them.
Judged = tuple[np.ndarray, np.ndarray | None]

#: How many values each core works on at a time, and at most how many rows.
VALUES_AT_ONCE, ROWS_AT_ONCE = 2**21, 50_000
#: How many pairs of a row and a support vector each core works on at a time (about 0.3 s).
PAIRS_AT_ONCE = 10_000_000
#: The values of all pairs of rows with which an SVM is timed, and how much longer than by
#: the square of the rows it takes with many (measured).
TRIAL_VALUES, SVM_GROWTH = 2e8, 1.3
#: Shorter work isn't worth a process of its own.
SHORT_SECONDS = 2.0

SINGULAR = "Singular covariance matrix. {}"  # the message of Orange's widget, and why


class MethodFailed(ValueError):
    """The method can't be used for these rows; the message says why."""


class Run:
    """What the methods use of the job: its progress, and its cores."""

    def __init__(self, ctx: JobContext, status: str):
        self.ctx, self.status = ctx, status
        self.threads = worker_threads()

    def progress(self, start: float, stop: float) -> Report:
        """For the work that takes the job's progress from ``start`` to ``stop``."""

        def report(done: int, total: int) -> None:
            self.ctx.check_cancelled()
            self.ctx.progress(start + (stop - start) * done / max(total, 1), self.status)

        return report

    def by_time(self, start: float, stop: float, seconds: float) -> Report:
        """The same for work that doesn't say how far it is, but takes about ``seconds``."""
        report, started = self.progress(start, stop), time.monotonic()
        return lambda done, total: report(
            min(time.monotonic() - started, 0.95 * seconds), max(seconds, 1.0)
        )

    def fitted(self, estimator: Any, X: Any, seconds: float, report: Report) -> Any:
        """scikit-learn's ``estimator`` fitted with ``X``, which takes about ``seconds``."""

        def fit(_: int) -> Any:
            try:
                return estimator.fit(X)
            except ValueError as exc:
                return MethodFailed(str(exc))

        report(0, 1)
        short = seconds < SHORT_SECONDS
        found = fit(0) if short else in_processes(self.ctx, fit, 1, report)[0]
        if isinstance(found, MethodFailed):
            raise found
        return found


class Method:
    """A way to find outliers. It gets all rows to learn from, says how many ``seconds`` it
    needs for them, learns, and then judges these and other rows."""

    #: Orange's learner.
    learner_class: type
    #: The names of its parameters in :class:`OutliersParams`.
    parameters: tuple[str, ...]

    def __init__(self, params: OutliersParams):
        self.params = params
        given = {name: getattr(params, name) for name in self.parameters}
        self.learner = self.learner_class(**given)
        #: scikit-learn's, with Orange's parameters.
        self.estimator = self.learner_class.__wraps__(**self.learner.params)
        self.learned: Any = None
        self.seconds = 0.0

    def working_bytes(self, n_rows: int, values_bytes: int) -> float:
        """The memory that it needs besides the values, of ``values_bytes``."""
        raise NotImplementedError

    def get_ready(self, learned: Any, threads: int) -> None:
        """Get the rows to learn from, and find out how many ``seconds`` it takes."""
        self.learned = learned

    def learn(self, run: Run) -> None:
        """Learn from the rows."""
        raise NotImplementedError

    def judge(self, X: Any, run: Run) -> Judged:
        """Which of the rows ``X`` are outliers."""
        raise NotImplementedError

    def _of_rows(
        self, function: Callable[[Any], np.ndarray], X: Any, run: Run, n_rows: int | None = None
    ) -> np.ndarray:
        """What ``function`` gives for the rows of ``X``, some at a time on all cores."""
        found = np.empty(X.shape[0])
        at_once = min(ROWS_AT_ONCE, VALUES_AT_ONCE // max(1, X.shape[1]))
        at_once = max(1, at_once if n_rows is None else min(at_once, n_rows))

        def fill(start: int) -> None:
            part = slice(start, start + at_once)
            found[part] = function(X[part])

        starts = range(0, X.shape[0], at_once)
        in_threads(fill, starts, run.threads, run.progress(0.7, 0.95))
        return found


class OneClassSVM(Method):
    """One class SVM with a radial kernel."""

    learner_class = OneClassSVMLearner
    parameters = ("nu", "gamma")

    def working_bytes(self, n_rows: int, values_bytes: int) -> float:
        return 3 * values_bytes + 1024**2 * self.estimator.cache_size

    def get_ready(self, learned: Any, threads: int) -> None:
        super().get_ready(learned, threads)
        n_rows, n_columns = learned.shape
        n_timed = int((TRIAL_VALUES / max(n_columns, 10)) ** 0.5)
        if n_rows <= n_timed:
            return
        some = learned[np.linspace(0, n_rows - 1, n_timed).astype(int)]
        started = time.perf_counter()
        trial = clone(self.estimator).fit(some)
        fitted = time.perf_counter()
        trial.predict(some)
        judged = time.perf_counter()
        growth = (n_rows / n_timed) ** 2
        self.seconds = growth * (
            SVM_GROWTH * (fitted - started) + (judged - fitted) / min(threads, growth)
        )

    def learn(self, run: Run) -> None:
        report = run.by_time(0.05, 0.7, self.seconds)
        self.estimator = run.fitted(self.estimator, self.learned, self.seconds, report)

    def judge(self, X: Any, run: Run) -> Judged:
        n_vectors = max(1, len(self.estimator.support_))
        found = self._of_rows(self.estimator.predict, X, run, PAIRS_AT_ONCE // n_vectors)
        return found == -1, None


class Covariance(Method):
    """The distances from the centre, measured with the covariance of most rows."""

    learner_class = EllipticEnvelopeLearner
    parameters = ("contamination", "support_fraction", "random_state")
    search: robust_covariance.Search | None = None

    def working_bytes(self, n_rows: int, values_bytes: int) -> float:
        return robust_covariance.COPIES_AT_ONCE * values_bytes + 32 * n_rows

    def get_ready(self, learned: Any, threads: int) -> None:
        super().get_ready(learned, threads)
        fraction, (n_rows, n_columns) = self.params.support_fraction, learned.shape
        if n_rows > robust_covariance.FEW_ROWS and n_columns > 1:
            seed = self.params.random_state
            self.search = robust_covariance.Search(learned, fraction, seed, threads)
            self.seconds = self.search.seconds()
        else:
            self.seconds = robust_covariance.seconds_alone(learned, fraction)

    def learn(self, run: Run) -> None:
        X, search = self.learned, self.search
        if search is None:
            report = run.by_time(0.05, 0.7, self.seconds)
            try:
                self.estimator = run.fitted(self.estimator, X, self.seconds, report)
            except MethodFailed as exc:
                raise MethodFailed(SINGULAR.format(exc)) from exc
            return
        found = in_processes(run.ctx, search.part, search.n_parts, run.progress(0.05, 0.5))
        search.keep_best(found)
        at_once = memory_budget() // (robust_covariance.COPIES_AT_ONCE * X.nbytes)
        n_kept, report = len(search.kept.determinants), run.progress(0.5, 0.7)
        tried = in_processes(run.ctx, search.on_all_rows, n_kept, report, max(1, at_once))
        try:
            self.estimator = search.envelope(tried, self.params.contamination)
        except ValueError as exc:
            raise MethodFailed(SINGULAR.format(exc)) from exc

    def judge(self, X: Any, run: Run) -> Judged:
        distances = self._of_rows(self.estimator.mahalanobis, X, run)
        return ~(-distances - self.estimator.offset_ >= 0), distances


class LocalOutlierFactor(Method):
    """How much less dense it is around a row than around its nearest rows."""

    learner_class = LocalOutlierFactorLearner
    parameters = ("n_neighbors", "metric", "contamination")

    def __init__(self, params: OutliersParams):
        super().__init__(params)
        self.search: outlier_factor.NeighborSearch | None = None
        self.factors: outlier_factor.Factors | None = None

    def working_bytes(self, n_rows: int, values_bytes: int) -> float:
        k = min(self.params.n_neighbors, max(1, n_rows - 1))
        return 2 * values_bytes + outlier_factor.bytes_needed(n_rows, k)

    def get_ready(self, learned: Any, threads: int) -> None:
        super().get_ready(learned, threads)
        n_rows = learned.shape[0]
        if n_rows > outlier_factor.FEW_ROWS:
            k = min(self.params.n_neighbors, n_rows - 1)
            self.search = outlier_factor.NeighborSearch(learned, k, self.params.metric, threads)
            self.seconds = self.search.seconds

    def learn(self, run: Run) -> None:
        if self.search is None:
            self.estimator.set_params(algorithm="brute", n_jobs=run.threads).fit(self.learned)
        else:
            self.factors = outlier_factor.Factors(self.search, run.progress(0.05, 0.9))

    def judge(self, X: Any, run: Run) -> Judged:
        if self.factors is None:
            return self.estimator.predict(X) == -1, None
        contamination = 100.0 * self.params.contamination
        threshold = np.percentile(self.factors.negative, contamination)
        return self.factors.of(X, run.progress(0.9, 0.95)) - threshold < 0, None


class IsolationForest(Method):
    """How soon random splits separate a row from the others."""

    learner_class = IsolationForestLearner
    parameters = ("contamination", "random_state")
    #: The scores of the rows that it learned from.
    scores: np.ndarray

    def working_bytes(self, n_rows: int, values_bytes: int) -> float:
        return 2 * values_bytes + 64 * n_rows

    def learn(self, run: Run) -> None:
        run.progress(0.05, 0.7)(0, 1)
        self.estimator.set_params(contamination="auto", n_jobs=run.threads).fit(self.learned)
        self.scores = self._of_rows(self.estimator.score_samples, self.learned, run)

    def judge(self, X: Any, run: Run) -> Judged:
        threshold = np.percentile(self.scores, 100.0 * self.params.contamination)
        known = X is self.learned
        scores = self.scores if known else self._of_rows(self.estimator.score_samples, X, run)
        return scores - threshold < 0, None


#: By their names in :class:`OutliersParams`.
METHODS: dict[str, type[Method]] = {
    "svm": OneClassSVM,
    "covariance": Covariance,
    "lof": LocalOutlierFactor,
    "isolation_forest": IsolationForest,
}
