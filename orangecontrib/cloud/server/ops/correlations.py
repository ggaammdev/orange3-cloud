"""Correlations between numeric columns on all rows: the ``correlations`` job of Cloud
Correlations.

The numbers are those of Orange's Correlations: SciPy's ``pearsonr`` and ``spearmanr``
for each two columns, with their p-values, and Orange's false discovery rate. The columns
are prepared as there: those that are constant are left out, and a missing value counts as
the column's mean, or a pair is compared on the rows that have values in both columns.

**All pairs at once.** Pearson's correlations follow from the products of the columns with
each other (:mod:`.cross_products`), and Spearman's from those of the ranks, which each
column gets once. **Pair by pair** goes what they don't tell: Spearman's correlations where
values are missing (the ranks are then different for each pair) and those with one chosen
column, and pairs whose sums have lost digits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.correlations import Correlations, numeric_columns
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import CorrelationsParams, JobKind, ObjectKind
from orangecontrib.cloud.server.ops.cross_products import (
    LEAST_AT_ONCE,
    VALUES_AT_ONCE,
    ColumnValues,
    Moments,
    pair_moments,
    products,
    summary,
)
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["correlations", "find_correlations", "memory_needed"]

#: The memory at the most (measured): per pair of columns, more if they are compared on the
#: rows with both values, for each thread per row, and in copies of the values that are
#: added up at a time.
PAIR_BYTES, OWN_ROWS_BYTES, THREAD_BYTES, PART_COPIES = 130, 220, 80, 8
#: About how many rows of two columns a thread compares before it takes the next pairs, so
#: that a cancelled job ends soon.
ROWS_AT_ONCE = 2**20
#: More threads than this gain nothing for single pairs, because a part of it holds Python's
#: GIL, and more than one took longer for fewer rows than this (measured).
PAIR_THREADS, ROWS_FOR_THREADS = 8, 10_000
P_VALUES_AT_ONCE = 10_000
#: A column's sum of squares outside of this range has lost digits, or isn't a number.
LEAST_SQUARES, MOST_SQUARES = 1e-250, 1e250

TOO_LARGE = (
    "The correlations between {columns:,} columns with {rows:,} rows need about {needed:.1f} "
    "GB of memory, but the machine has {free:.1f} GB free. Choose a larger machine size in "
    "Cloud settings, fewer columns, or one feature to compare with the others."
)
CONSTANT = (
    "'{}' has the same number in each row, so it has no correlations. Choose another feature."
)
NOT_NUMERIC = "The feature isn't one of the table's numeric columns."
# The messages of Orange's widget.
NOT_ENOUGH_COLUMNS = "At least two numeric features are needed."
NOT_ENOUGH_ROWS = "At least two instances are needed."

#: Gets how much is done of how much, and may raise an error to end the work.
Report = Callable[[int, int], None]
#: Gives the :data:`Report` of the work that takes the job's progress from one share to another.
Progress = Callable[[float, float], Report]


def _refuse(message: str) -> OperationError:
    return OperationError(ErrorCode.BAD_REQUEST, message)


# --------------------------------------------------------------------------
# Memory


def memory_needed(n_rows: int, n_columns: int, params: CorrelationsParams) -> tuple[int, int]:
    """The memory for the correlations, and how much more for each thread."""
    n_pairs = n_columns - 1 if params.feature is not None else n_columns * (n_columns - 1) // 2
    needed = (PAIR_BYTES if params.impute else OWN_ROWS_BYTES) * n_pairs
    needed += 8 * PART_COPIES * max(VALUES_AT_ONCE, LEAST_AT_ONCE * n_columns)
    if params.feature is None and params.method == "spearman":
        needed += 4 * n_rows * n_columns
    return needed, THREAD_BYTES * n_rows


def _check_memory(ctx: JobContext, table: Any, n_columns: int, params: CorrelationsParams) -> int:
    """How many threads there is enough memory for. Fails with ``payload_too_large`` if
    there isn't enough for one."""
    needed, per_thread = memory_needed(len(table), n_columns, params)
    threads = worker_threads()
    free = make_room(ctx, needed + threads * per_thread)
    if needed + per_thread > free:
        message = TOO_LARGE.format(
            columns=n_columns,
            rows=len(table),
            needed=(needed + per_thread) / 1e9,
            free=free / 1e9,
        )
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    return min(threads, max(1, (free - needed) // max(per_thread, 1)))


# --------------------------------------------------------------------------
# The columns


def _with_mean(values: np.ndarray) -> np.ndarray:
    """The values, with their mean for the missing ones. It is added up row after row, as
    scikit-learn does it for Orange: in ranks it counts whether the mean is equal to one of
    the values, to the last bit. Without a finite mean, none of the values can be used."""
    missing = np.isnan(values)
    if not missing.any():
        return values
    values = np.where(missing, 0.0, values)
    with np.errstate(all="ignore"):
        mean = np.add.accumulate(values)[-1] / (len(values) - missing.sum())
    values[missing] = mean
    return values if np.isfinite(mean) else np.full(len(values), np.nan)


def _numbered(values: np.ndarray) -> np.ndarray:
    """The values' numbers in their order, from 0; the same for equal ones, -1 for a
    missing one."""
    present = np.flatnonzero(~np.isnan(values))
    order = np.argsort(values[present])
    present = present[order]
    ordered = values[present]
    new = np.empty(len(ordered), dtype=bool)
    new[:1] = False
    np.not_equal(ordered[1:], ordered[:-1], out=new[1:])
    numbers = np.full(len(values), -1, dtype=np.int32)
    numbers[present] = np.cumsum(new, dtype=np.int32)
    return numbers


def _ranks(numbers: np.ndarray) -> np.ndarray:
    """Twice the ranks of :func:`_numbered` values, less their mean: equal values have the
    average of their ranks. Whole numbers, so nothing is rounded."""
    counts = np.bincount(numbers)
    return (2.0 * np.cumsum(counts) - counts - len(numbers))[numbers]


class _Columns:
    """The columns to compare, prepared: ``columns[i]`` has the values of column ``i``, or
    for Spearman's correlation their numbers (:func:`_numbered`)."""

    def __init__(self, table: Any, variables: tuple[Any, ...], params: CorrelationsParams):
        self.table, self.variables, self.params = table, variables, params
        #: Those that are needed again and again.
        self.kept: dict[int, np.ndarray] = {}

    def __getitem__(self, i: int) -> np.ndarray:
        if i in self.kept:
            return self.kept[i]
        values = np.ascontiguousarray(self.table.get_column(self.variables[i]))
        if self.params.impute:
            values = _with_mean(values)
        return _numbered(values) if self.params.method == "spearman" else values


class _AllRanks(ColumnValues):
    """The ranks of columns without missing values, to add up their products."""

    def __init__(self, ranks: np.ndarray):
        self.ranks = ranks
        self.shape = ranks.shape

    def part(self, rows: slice, columns: slice = slice(None)) -> np.ndarray:
        """The ranks of some rows and columns."""
        return self.ranks[rows, columns]


# --------------------------------------------------------------------------
# The correlations


def _pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """The correlation of two columns, on the rows with both values, and their number."""
    from scipy.stats import pearsonr

    both = ~(np.isnan(x) | np.isnan(y))
    if not both.all():
        x, y = x[both], y[both]
    if len(x) < 2 or (x == x[0]).all() or (y == y[0]).all():
        return np.nan, len(x)
    with np.errstate(all="ignore"):
        return pearsonr(x, y)[0], len(x)


def _spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    """The rank correlation of two columns of :func:`_numbered` values, likewise."""
    both = (x >= 0) & (y >= 0)
    if not both.all():
        x, y = x[both], y[both]
    x, y = _ranks(x), _ranks(y)
    with np.errstate(invalid="ignore"):  # one of them is constant
        return x @ y / np.sqrt((x @ x) * (y @ y)), len(x)


class _Pairs:
    """Pairs of columns, and what is found out about them."""

    def __init__(self, columns: _Columns, first: np.ndarray, second: np.ndarray):
        self.columns = columns
        self.first, self.second = first, second
        self.r = np.full(len(first), np.nan)
        self.n_rows = np.full(len(first), len(columns.table), dtype=np.int32)

    def compare(self, places: np.ndarray, threads: int, report: Report) -> None:
        """Compare the pairs at ``places`` one by one."""
        function = _spearman if self.columns.params.method == "spearman" else _pearson
        n_rows = len(self.columns.table)
        threads = 1 if n_rows < ROWS_FOR_THREADS else min(threads, PAIR_THREADS)
        step = max(1, ROWS_AT_ONCE // n_rows)
        starts = range(0, len(places), step)

        def compare(start: int) -> None:
            for i in places[start : start + step]:
                pair = self.columns[self.first[i]], self.columns[self.second[i]]
                self.r[i], self.n_rows[i] = function(*pair)

        _in_threads(compare, starts, threads, report)

    def add_up(self, places: np.ndarray, found: Moments, report: Report) -> np.ndarray:
        """Pearson's correlations of the pairs at ``places``, from the products of all of
        their columns. Returns those that these don't tell."""
        table, params = self.columns.table, self.columns.params
        used = np.union1d(self.first[places], self.second[places])
        values = ColumnValues(table, tuple(self.columns.variables[i] for i in used))
        found = found.of(used)
        at = np.zeros(used[-1] + 1, dtype=np.int32)
        at[used] = np.arange(len(used))
        first, second = at[self.first[places]], at[self.second[places]]
        if params.impute or (found.counts == found.n_rows).all():
            sums = products(values, found.means, report)
            self.r[places], lost = _from_products(sums, first, second)
            return places[lost]
        sums = pair_moments(values, found, report)
        self.n_rows[places] = sums.counts[first, second]
        with np.errstate(all="ignore"):
            squares = sums.squares[first, second] * sums.squares[second, first]
            self.r[places] = sums.products[first, second] / np.sqrt(squares)
        return places[sums.lost[first, second] | sums.lost[second, first]]


def _from_products(
    sums: np.ndarray, first: np.ndarray, second: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The correlations of pairs of columns from the products of all columns (only the lower
    triangle), and whether the numbers were too small or too large for it."""
    squares = np.diagonal(sums)
    lost = ~((squares > LEAST_SQUARES) & (squares < MOST_SQUARES))
    with np.errstate(all="ignore"):
        sizes = np.sqrt(squares)
        r = sums[np.maximum(first, second), np.minimum(first, second)]
        r /= sizes[first] * sizes[second]
    return r, lost[first] | lost[second]


def _in_threads(
    function: Callable[[int], None], items: Sequence[int], threads: int, report: Report
) -> None:
    pool = ThreadPoolExecutor(threads)
    try:
        for done, _ in enumerate(pool.map(function, items)):
            report(done, len(items))
    finally:
        pool.shutdown(cancel_futures=True)


def _pearson_of(pairs: _Pairs, found: Moments, threads: int, progress: Progress) -> None:
    """Pearson's correlations. Those with one column take some of the others at a time."""
    n_pairs, one = len(pairs.r), pairs.columns.params.feature is not None
    step = LEAST_AT_ONCE if one else n_pairs
    parts = [np.arange(i, min(i + step, n_pairs)) for i in range(0, n_pairs, step)]
    lost = []
    for i, places in enumerate(parts):
        report = progress(*(0.1 + 0.7 * at / len(parts) for at in (i, i + 1)))
        lost.append(pairs.add_up(places, found, report))
    pairs.compare(np.concatenate(lost), threads, progress(0.8, 0.9))


def _spearman_of_all(pairs: _Pairs, found: Moments, threads: int, progress: Progress) -> None:
    """Spearman's correlations of all pairs. It needs half as much memory as the columns."""
    columns = pairs.columns
    n_columns = len(columns.variables)
    ranks = np.empty((found.n_rows, n_columns), dtype=np.int32, order="F")
    gaps = np.empty(n_columns, dtype=bool)

    def number(i: int) -> None:
        ranks[:, i] = columns[i]
        gaps[i] = ranks[:, i].min() < 0

    def rank(i: int) -> None:
        ranks[:, i] = _ranks(ranks[:, i])

    _in_threads(number, range(n_columns), threads, progress(0.1, 0.5))
    has_gaps = gaps[pairs.first] | gaps[pairs.second]
    columns.kept = {i: ranks[:, i] for i in range(n_columns)}
    pairs.compare(np.flatnonzero(has_gaps), threads, progress(0.5, 0.8))
    if not has_gaps.all():
        _in_threads(rank, np.flatnonzero(~gaps), threads, progress(0.8, 0.85))
        sums = products(_AllRanks(ranks), np.zeros(n_columns), progress(0.85, 0.9))
        rest = np.flatnonzero(~has_gaps)
        pairs.r[rest], _ = _from_products(sums, pairs.first[rest], pairs.second[rest])


def _pairs(
    columns: _Columns, found: Moments, one: int | None, threads: int, progress: Progress
) -> _Pairs:
    """All pairs of the columns, or those with the column ``one``, with their correlations."""
    n_columns = len(columns.variables)
    if one is None:
        first, second = (i.astype(np.int32) for i in np.tril_indices(n_columns, -1))
    else:
        second = np.delete(np.arange(n_columns), one)
        first = np.full(len(second), one)
    pairs = _Pairs(columns, first, second)
    if columns.params.method == "pearson":
        _pearson_of(pairs, found, threads, progress)
    elif one is None:
        _spearman_of_all(pairs, found, threads, progress)
    else:
        columns.kept = {one: columns[one]}
        pairs.compare(np.arange(len(second)), threads, progress(0.1, 0.9))
    pairs.r = np.clip(pairs.r, -1, 1)
    two = pairs.n_rows == 2
    pairs.r[two] = np.round(pairs.r[two])
    return pairs


# --------------------------------------------------------------------------
# What follows from them


def _all_p_values(pairs: _Pairs, threads: int, report: Report) -> np.ndarray:
    """The p-values of the pairs' correlations, some at a time: each takes a few
    microseconds on some machines."""
    p, starts = np.empty(len(pairs.r)), range(0, len(pairs.r), P_VALUES_AT_ONCE)

    def fill(start: int) -> None:
        part = slice(start, start + P_VALUES_AT_ONCE)
        p[part] = _p_values(pairs.r[part], pairs.n_rows[part], pairs.columns.params.method)

    _in_threads(fill, starts, threads, report)
    return p


def _p_values(r: np.ndarray, n_rows: np.ndarray, method: str) -> np.ndarray:
    """The p-values of correlations, as SciPy gives them for one."""
    from scipy import stats

    n = n_rows.astype(float)
    with np.errstate(all="ignore"):
        if method == "spearman":
            t = r * np.sqrt(((n - 2) / ((r + 1.0) * (1.0 - r))).clip(0))
            return 2 * stats.t.sf(np.abs(t), n - 2)
        p = 2 * stats.beta.sf(np.abs(r), n / 2 - 1, n / 2 - 1, loc=-1, scale=2)
    p[(n == 2) & ~np.isnan(r)] = 1.0
    return p


def _corrected(p: np.ndarray) -> np.ndarray:
    """Orange's false discovery rates. Pairs without a p-value weren't tested: they don't
    count, where one of them leaves Orange's widget without any rate."""
    from Orange.statistics.util import FDR

    tested = ~np.isnan(p)
    rates = np.full(len(p), np.nan)
    if tested.any():
        rates[tested] = FDR(p[tested])
    return rates


def _strongest(r: np.ndarray, limit: int) -> np.ndarray:
    """Where the strongest correlations are, in order, those without a number last. Of
    equal ones, the later comes first, as in Orange."""
    order = np.argsort(-np.abs(r[::-1]), kind="stable")[:limit]
    return len(r) - 1 - order


def _answer(pairs: _Pairs, p: np.ndarray, indices: np.ndarray, limit: int) -> dict[str, Any]:
    """The strongest of the ``pairs``, with the p-values ``p`` and columns that have these
    ``indices`` in the domain."""
    listed = _strongest(pairs.r, limit)
    first, second = pairs.first[listed], pairs.second[listed]
    names = np.array([var.name for var in pairs.columns.variables])
    place = np.argsort(np.argsort(names))
    first, second = (
        np.where(place[first] < place[second], first, second),
        np.where(place[first] < place[second], second, first),
    )
    return {
        "first": indices[first],
        "second": indices[second],
        "correlation": pairs.r[listed],
        "p_value": p[listed],
        "fdr": _corrected(p)[listed],
        "n_pairs": len(pairs.r),
        "n_undefined": int(np.isnan(pairs.r).sum()),
    }


# --------------------------------------------------------------------------
# The job


def find_correlations(
    table: Any, params: CorrelationsParams, threads: int, progress: Progress
) -> Correlations:
    """The correlations between the numeric columns of ``table``."""
    variables = numeric_columns(table.domain)
    found = summary(ColumnValues(table, variables), progress(0.0, 0.1))
    varying = np.flatnonzero(~found.constant)
    indices = np.array([table.domain.index(var) for var in variables], dtype=np.int32)
    constant = tuple(int(i) for i in indices[found.constant])
    if params.feature in constant:
        raise _refuse(CONSTANT.format(table.domain[params.feature].name))
    if params.feature is not None and params.feature not in indices:
        raise _refuse(NOT_NUMERIC)
    if len(varying) < 2:
        raise _refuse(NOT_ENOUGH_COLUMNS)
    indices = indices[varying]
    one = None if params.feature is None else indices.tolist().index(params.feature)
    columns = _Columns(table, tuple(variables[i] for i in varying), params)
    pairs = _pairs(columns, found.of(varying), one, threads, progress)
    p = _all_p_values(pairs, threads, progress(0.9, 1.0))
    return Correlations(**_answer(pairs, p, indices, params.limit), constant=constant)


@operation(JobKind.CORRELATIONS)
def correlations(ctx: JobContext) -> dict[str, Any]:
    """Find the correlations between the numeric columns of ``inputs["data"]``, with
    :class:`CorrelationsParams`. The result is the object ``correlations``, a
    :class:`Correlations`, and the values ``rows`` and ``pairs``."""
    table = ctx.table("data")
    try:
        params = CorrelationsParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise _refuse(str(exc)) from exc
    n_rows, variables = len(table), numeric_columns(table.domain)
    if len(variables) < 2:
        raise _refuse(NOT_ENOUGH_COLUMNS)
    if n_rows < 2:
        raise _refuse(NOT_ENOUGH_ROWS)
    threads = _check_memory(ctx, table, len(variables), params)
    status = f"Computing the correlations on {n_rows:,} rows"

    def progress(start: float, stop: float) -> Report:
        def report(done: int, total: int) -> None:
            ctx.check_cancelled()
            ctx.progress(start + (stop - start) * done / max(total, 1), status)

        return report

    found = find_correlations(table, params, threads, progress)
    ctx.check_cancelled()
    ctx.add_object("correlations", found, ObjectKind.OTHER, "Correlations")
    return {"rows": n_rows, "pairs": found.n_pairs}
