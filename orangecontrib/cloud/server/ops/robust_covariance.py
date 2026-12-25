"""The covariance of most rows, without the outliers, as scikit-learn finds it (the minimum
covariance determinant, by FastMCD), on all cores.

scikit-learn's ``fast_mcd`` splits the rows at random into subsets of about 300, and tries at
least ten starting points in each. It goes on with the ten best ones of each subset on 1,500
rows, and with the ten best of all these on all rows. With 1,000,000 rows these are more than
30,000 candidates, one after the other, in Python: more than three minutes for 12 columns.

:class:`Search` does the same with the same functions and random numbers, but the candidates
of several subsets side by side, in processes. It takes each one from its start to the 1,500
rows at once and keeps only the ten best, so it doesn't need a matrix for each candidate
either (2.7 GB for 1,000,000 rows and 100 columns). The ten best go through all rows side by
side too. The result is scikit-learn's, up to rounding.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from sklearn.covariance import EllipticEnvelope
from sklearn.covariance._robust_covariance import c_step, select_candidates

__all__ = ["COPIES_AT_ONCE", "FEW_ROWS", "Search", "seconds_alone"]

#: scikit-learn's numbers: the rows of a subset, the trials for all of them together and for
#: each one at least, the candidates that are kept, and the rows on which they compete.
SUBSET_ROWS, TRIALS, LEAST_TRIALS, KEPT, MERGED_ROWS = 300, 500, 10, 10, 1500
#: Up to :data:`TRIALS` rows aren't split, and get this many trials.
FEW_TRIALS = 30
#: Only tables with more rows than this are worth a :class:`Search`.
FEW_ROWS = MERGED_ROWS
#: How many steps a candidate takes on the 1,500 rows, about (measured), of 30 at most.
STEPS = 8
#: The steps of a candidate on all rows, about, and how many times faster several ones are
#: side by side, at most (measured).
STEPS_ON_ALL, SIDE_BY_SIDE = 14, 4
#: How many subsets are timed, and how much longer they take when all cores are busy (measured).
TIMED_SUBSETS, ALL_BUSY = 5, 1.4
#: Parts of the search for each core, so that the progress moves.
PARTS_PER_CORE = 8
#: The memory of a candidate that is tried on all rows, in copies of the values (measured).
COPIES_AT_ONCE = 4


class _Candidates(NamedTuple):
    """Places and covariances that may be those of most rows, and how good they are."""

    determinants: np.ndarray
    locations: np.ndarray
    covariances: np.ndarray

    def best(self) -> _Candidates:
        """Those with the smallest determinants."""
        order = np.argsort(self.determinants, kind="stable")[:KEPT]
        return _Candidates(*(values[order] for values in self))


def _seconds(function: Callable, *args: Any, **kwargs: Any) -> float:
    started = time.perf_counter()
    function(*args, **kwargs)
    return time.perf_counter() - started


def _n_support(n_rows: int, n_columns: int, support_fraction: float | None) -> int:
    """How many rows are at least no outliers."""
    if support_fraction is None:
        return min(int(np.ceil(0.5 * (n_rows + n_columns + 1))), n_rows)
    return int(support_fraction * n_rows)


class Search:
    """The search for the covariance of the rows ``X``, more than :data:`FEW_ROWS` of them
    with more than one column, in ``n_parts`` parts."""

    def __init__(self, X: np.ndarray, support_fraction: float | None, seed: Any, threads: int):
        n_rows, n_columns = X.shape
        self.X, self.threads = X, threads
        self.n_support = _n_support(n_rows, n_columns, support_fraction)
        n_subsets = n_rows // SUBSET_ROWS
        size = n_rows // n_subsets
        share = self.n_support / float(n_rows)
        self.subset_support = int(np.ceil(size * share))
        self.merged_support = int(np.ceil(MERGED_ROWS * share))
        self.n_trials = max(LEAST_TRIALS, TRIALS // n_subsets)
        # The random numbers in scikit-learn's order: each part gets the state of the
        # generator with which its first subset begins.
        random = np.random.RandomState(seed)
        self.subsets = random.permutation(n_rows)[: n_subsets * size].reshape(n_subsets, size)
        per_part = -(-n_subsets // (PARTS_PER_CORE * threads))
        self.starts = range(0, n_subsets, per_part)
        self.states = []
        for subset in range(n_subsets):
            if subset % per_part == 0:
                self.states.append(random.get_state())
            for _ in range(self.n_trials):
                random.permutation(size)
        self.kept: _Candidates | None = None
        self.merged = X[random.permutation(n_rows)[:MERGED_ROWS]]

    @property
    def n_parts(self) -> int:
        """How many parts the search has."""
        return len(self.starts)

    def seconds(self) -> float:
        """How long the search takes, about: the first subsets and a step are timed."""
        timed = min(TIMED_SUBSETS, len(self.subsets))
        subsets = _seconds(self._of_subsets, self.subsets[:timed], np.random.RandomState(0))
        step = _seconds(c_step, self.X, self.n_support, remaining_iterations=1) / 2
        subsets *= ALL_BUSY * len(self.subsets) / timed / min(self.threads, self.n_parts)
        return subsets + step * STEPS_ON_ALL * KEPT / min(self.threads, SIDE_BY_SIDE)

    def _of_subsets(self, subsets: np.ndarray, random: np.random.RandomState) -> _Candidates:
        found = []
        for rows in subsets:
            locations, covariances, _, _ = select_candidates(
                self.X[rows], self.subset_support, self.n_trials,
                select=KEPT, n_iter=2, random_state=random,
            )  # fmt: skip
            for start in zip(locations, covariances, strict=True):
                step = c_step(self.merged, self.merged_support, initial_estimates=start)
                found.append((step[2], step[0], step[1]))
        return _Candidates(*map(np.array, zip(*found, strict=True))).best()

    def part(self, i: int) -> _Candidates:
        """The best candidates of the subsets of part ``i``, on the 1,500 rows."""
        random = np.random.RandomState()
        random.set_state(self.states[i])
        start = self.starts[i]
        return self._of_subsets(self.subsets[start : start + self.starts.step], random)

    def keep_best(self, parts: list[_Candidates]) -> None:
        """Go on with the best candidates of all ``parts``: :attr:`kept`."""
        self.kept = _Candidates(*map(np.concatenate, zip(*parts, strict=True))).best()

    def on_all_rows(self, i: int) -> tuple:
        """The location, covariance, determinant, support and distances to which the kept
        candidate ``i`` leads on all rows."""
        start = self.kept.locations[i], self.kept.covariances[i]
        return c_step(self.X, self.n_support, initial_estimates=start)

    def envelope(self, tried: list[tuple], contamination: float) -> EllipticEnvelope:
        """scikit-learn's estimator, fitted with the best of the candidates that were
        ``tried`` on all rows."""
        best = np.argsort([step[2] for step in tried], kind="stable")[0]
        location, covariance, _, support, distances = tried[best]
        found = EllipticEnvelope(contamination=contamination)
        # What ``MinCovDet.fit`` does with the result of ``fast_mcd``.
        found.n_features_in_ = self.X.shape[1]
        found.raw_location_ = found.location_ = location
        found.raw_covariance_ = covariance
        found.raw_support_ = found.support_ = support
        found.dist_ = distances
        found.correct_covariance(self.X)
        found.reweight_covariance(self.X)
        found.offset_ = np.percentile(-found.dist_, 100.0 * contamination)
        return found


def seconds_alone(X: np.ndarray, support_fraction: float | None) -> float:
    """How long scikit-learn's own fit takes, about, for few rows or a single column."""
    n_rows, n_columns = X.shape
    if n_columns == 1:
        return 0.0
    support = _n_support(n_rows, n_columns, support_fraction)
    step = _seconds(c_step, X, support, remaining_iterations=1) / 2
    n_subsets, n_trials = (n_rows // SUBSET_ROWS, TRIALS) if n_rows > TRIALS else (1, FEW_TRIALS)
    return step * (3 * n_trials + KEPT * STEPS * n_subsets)
