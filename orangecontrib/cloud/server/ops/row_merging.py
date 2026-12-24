"""Merging a table's rows into clusters by k-means, as Orange's Heat Map does.

Orange fits scikit-learn's k-means :data:`RUNS` times from different first centres, with
a fixed seed, and takes the best result. :func:`merged_rows` does the same, run by run,
because this takes a minute for a million rows:

* A run is fitted in parts of some iterations, each from the last one's centres, so the
  job shows its progress and a cancelled one ends within seconds: scikit-learn can't be
  stopped inside a fit. Smaller tables get each run in one part.
* The worker remembers the last results, by the table and the columns, and also after
  which run they were: the next job, for a heat map with another option, uses them or
  goes on after the last finished run.

**Memory.** There are three copies of the values: the array without missing values,
scikit-learn's, which it centres, and one while it computes their variance.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.recipes.row_clusters import RowClusters
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError

__all__ = ["MergedRows", "Remembered", "feature_values", "merged_rows"]

#: What Orange's Heat Map gives its k-means, and scikit-learn's most iterations.
RUNS, SEED = 5, 42
MOST_ITERATIONS = 300
#: Values x clusters that a part of a run goes through: a few seconds' worth.
WORK_AT_ONCE = 2.5e10
LEAST_ITERATIONS = 10
#: Bytes per value while k-means runs, and per row besides (measured: 24, and 70 to 150).
VALUE_BYTES, ROW_BYTES = 24, 170

TOO_LARGE = (
    "Merging {rows:,} rows of {columns:,} columns by k-means needs about {needed:.1f} GB of "
    "memory, but the machine has {free:.1f} GB free. Choose a larger machine size in Cloud "
    "settings, or fewer columns with Select Columns."
)


class Remembered:
    """The last ``most`` results that something gave, by their keys."""

    def __init__(self, most: int):
        self.most = most
        self._results: OrderedDict[tuple, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Any:
        """The result for ``key``, or ``None``."""
        with self._lock:
            if key in self._results:
                self._results.move_to_end(key)
            return self._results.get(key)

    def put(self, key: tuple, result: Any) -> None:
        """Remember ``result``, and forget the one that wasn't used for the longest time."""
        with self._lock:
            self._results[key] = result
            self._results.move_to_end(key)
            while len(self._results) > self.most:
                self._results.popitem(last=False)

    def forget(self, key: tuple) -> None:
        """Forget the result for ``key``."""
        with self._lock:
            self._results.pop(key, None)


@dataclass(frozen=True, eq=False)
class _Runs:
    """The best of the k-means runs until now."""

    done: int
    random: Any  #: the state of the random numbers after them
    centers: np.ndarray | None = None
    labels: np.ndarray | None = None
    inertia: float = np.inf


@dataclass(frozen=True, eq=False)
class MergedRows:
    """A table's rows as clusters, without the empty ones."""

    clusters: RowClusters
    counts: np.ndarray  #: the rows of each cluster
    places: np.ndarray  #: the places of the clusters' columns in the request
    empty: int  #: how many clusters had no rows


#: Finished merges, and those whose job was cancelled between two runs.
_merged, _unfinished = Remembered(16), Remembered(2)


def feature_values(table: Any, columns: list[int]) -> np.ndarray:
    """The values of some features, in a new array, row by row; infinite ones as missing."""
    values = table.X[:, columns]
    values = values.toarray() if hasattr(values, "toarray") else values
    values = np.ascontiguousarray(values, dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def _run(ctx: JobContext, values: np.ndarray, k: int, random: Any, run: int) -> Any:
    """One k-means run: scikit-learn's model after the last part of it."""
    from sklearn.cluster import KMeans

    most = max(LEAST_ITERATIONS, min(MOST_ITERATIONS, int(WORK_AT_ONCE // (values.size * k))))
    done, centers = 0, "k-means++"
    while True:
        ctx.progress(
            0.9 * (run + done / MOST_ITERATIONS) / RUNS,
            f"Merging {len(values):,} rows by k-means, run {run + 1} of {RUNS}"
            + (f": {done} iterations" if done else ""),
        )
        part = min(most, MOST_ITERATIONS - done)
        model = KMeans(n_clusters=k, init=centers, n_init=1, max_iter=part, random_state=random)
        model.fit(values)
        ctx.check_cancelled()
        done, centers = done + part, model.cluster_centers_
        if model.n_iter_ < part or done >= MOST_ITERATIONS:
            return model


def _same_clusters(labels: np.ndarray, others: np.ndarray, k: int) -> bool:
    """Whether the rows of each cluster are in one cluster of the others, as scikit-learn
    compares its runs: it then keeps the first one."""
    pairs = np.bincount(labels.astype(np.int64) * k + others, minlength=k * k)
    return np.count_nonzero(pairs) == len(np.unique(labels))


def _next_run(ctx: JobContext, values: np.ndarray, k: int, runs: _Runs) -> _Runs:
    """The best result after one more run."""
    random = np.random.RandomState()
    random.set_state(runs.random)
    model = _run(ctx, values, k, random, runs.done)
    runs = replace(runs, done=runs.done + 1, random=random.get_state())
    better = model.inertia_ < runs.inertia and (
        runs.labels is None or not _same_clusters(model.labels_, runs.labels, k)
    )
    if not better:
        return runs
    labels = model.labels_.astype(np.min_scalar_type(k))
    return replace(runs, centers=model.cluster_centers_, labels=labels, inertia=model.inertia_)


def _check_memory(ctx: JobContext, n_rows: int, n_columns: int) -> None:
    needed = n_rows * (VALUE_BYTES * n_columns + ROW_BYTES)
    free = make_room(ctx, needed)
    if needed > free:
        message = TOO_LARGE.format(
            rows=n_rows, columns=n_columns, needed=needed / 1e9, free=free / 1e9
        )
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


def _fill_in(values: np.ndarray) -> np.ndarray:
    """Put the average of its column in place of each missing value, and return the averages.
    The sums go row by row as in Orange's imputation, for the same last bits: where rows are
    equally far from two centres, these can lead k-means to other clusters."""
    missing = np.isnan(values)
    values[missing] = 0
    averages = values.sum(axis=0) / (len(values) - missing.sum(axis=0))
    for i, average in enumerate(averages):
        values[missing[:, i], i] = average
    return averages


def _best_of_runs(ctx: JobContext, values: np.ndarray, k: int, key: tuple) -> _Runs:
    """The best of all runs, going on after those that an earlier job finished."""
    runs = _unfinished.get(key) or _Runs(0, np.random.RandomState(SEED).get_state())
    while runs.done < RUNS:
        runs = _next_run(ctx, values, k, runs)
        _unfinished.put(key, runs)
    return runs


def merged_rows(ctx: JobContext, table: Any, columns: list[int], k: int) -> MergedRows | None:
    """The rows of ``ctx``'s input ``table`` in at most ``k`` clusters by their features
    ``columns``, in the order of Orange's; ``None`` if these have no values."""
    key = ctx.inputs["data"], tuple(columns), k
    merged = _merged.get(key)
    if merged is not None:
        return merged
    _check_memory(ctx, len(table), len(columns))
    ctx.progress(0.0, f"Reading {len(table):,} rows")
    values = feature_values(table, columns)
    places = np.flatnonzero(~np.isnan(values).all(axis=0))
    if not len(places):
        return None
    if len(places) < len(columns):
        values = np.ascontiguousarray(values[:, places])
    averages = _fill_in(values)
    runs = _best_of_runs(ctx, values, k, key)
    del values
    names = [table.domain.attributes[columns[i]].name for i in places]
    clusters = RowClusters(names, averages, runs.centers)
    ctx.progress(0.9, "Counting the rows of each cluster")
    counts = np.bincount(clusters.of(table), minlength=len(clusters))
    # Each row stays with the same centre when those without rows go.
    clusters.centers = clusters.centers[counts > 0]
    merged = MergedRows(clusters, counts[counts > 0], places, int((counts == 0).sum()))
    _merged.put(key, merged)
    _unfinished.forget(key)
    return merged
