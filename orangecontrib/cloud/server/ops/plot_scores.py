"""Which combinations of a table's columns make informative plots: the
``score_plots`` job, for "Find Informative Mosaics", "Score Combinations" and "Suggest
Features".

Orange's widgets score the combinations one by one while the user watches the ranking
grow, and can pause it. So each job scores as many as it can in a few seconds, from the
combination ``first`` on, and the widget asks for the next ones: it shows what it has,
stops at once, and goes on where it stopped (``widgets/vizrank.py``). The combinations
come in the order of Orange's widget, so the widget knows which ones the scores are for.

**Scores** come from all rows, and a smaller one is better. Those of projections are in
:mod:`.projection_scores`. Those of mosaics and sieve diagrams are the p-values of Orange's
χ² tests, of the counts of all rows. A combination that can't be tested, for example with a
constant column, has :data:`NO_TEST`. Those of large tables are often too small for a number
(0 in Orange). Such a score is the p-value's logarithm to base 10, which is negative, so that
it comes before the others and tells these combinations apart. ``None``: the combination
isn't scored, because the plot would have more cells than ``max_cells``, or there are too
few rows for a projection's score. Or it can't be scored for another reason
(:class:`~.combinations.NotScored`): then the result says why, and the others are scored.

**Memory** for the counts. Each column takes one or two bytes per row (more for one with hundreds of
values), and the counting some 50 bytes per row, whatever the number of columns. The
first job for a mosaic with a target also orders the columns with Orange's ReliefF,
which copies them (:data:`RELIEF_BYTES` per value).

Writing a kind of plot: a subclass of :class:`.combinations.PlotScores`, listed in
:data:`PLOTS`.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Iterator
from itertools import combinations, islice
from typing import Any

import numpy as np
from pydantic import ValidationError
from scipy.special import gammaln
from scipy.stats import chi2

from orangecontrib.cloud.protocol.contingency import ChiSquare
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, PlotScoresParams
from orangecontrib.cloud.protocol.tables import CONTINGENCY_BINS
from orangecontrib.cloud.server.ops.combinations import (
    RELIEF_BYTES,
    NotScored,
    PlotScores,
    order_by_relevance,
)
from orangecontrib.cloud.server.ops.projection_scores import LinearProjectionScores, RadvizScores
from orangecontrib.cloud.server.ops.stats.columns import StatsError, variable
from orangecontrib.cloud.server.ops.stats.contingency import Coded, coded
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["NO_TEST", "PLOTS", "MosaicScores", "SieveScores", "score_plots"]

#: The score of a combination without a test: after all p-values.
NO_TEST = 2.0
#: A job scores for at least this many times as long as it took to read the columns.
READING_SHARE = 4
#: Seconds between two reports of the progress.
PROGRESS_SECONDS = 0.2
#: Bytes per row for counting, besides the columns.
COUNTING_BYTES = 50

TOO_LARGE = (
    "Scoring combinations of {columns} columns of {rows:,} rows needs about {needed:.1f} GB "
    "of memory, but the machine has {free:.1f} GB free. Choose a larger machine size in "
    "Cloud settings."
)


def log10_tail(chisq: float, dof: int) -> float:
    """The logarithm to base 10 of the p-value of a χ² test, where the p-value itself is
    too small for a number: from the continued fraction of the incomplete gamma function."""
    a, x = dof / 2, chisq / 2
    b = x + 1 - a
    d = fraction = 1 / b
    c = math.inf
    for i in range(1, 10_000):
        step = i * (a - i)
        b += 2
        d = 1 / (b + step * d)
        c = b + step / c
        fraction *= c * d
        if abs(c * d - 1) < 1e-12:
            break
    return float((a * math.log(x) - x - gammaln(a) + math.log(fraction)) / math.log(10))


def chi2_score(chisq: float, dof: int) -> float:
    """The score of a χ² test (see the module's documentation)."""
    p = float(chi2.sf(chisq, dof)) if dof > 0 else math.nan
    if math.isnan(p):
        return NO_TEST
    return p if p > 0 else log10_tail(chisq, dof)


def _shares(counts: np.ndarray) -> np.ndarray:
    """The share of the rows with each value; equal ones without rows, as Orange's
    ``Discrete.normalize``."""
    total = counts.sum()
    return counts / total if total else np.full(len(counts), 1 / max(1, len(counts)))


class CountScores(PlotScores):
    """The scores of a plot of counts: how many rows have each combination of values."""

    def __init__(self, ctx: JobContext, table: Any, params: PlotScoresParams):
        super().__init__(ctx, table, params)
        #: The rows' cells for the first 1, 2, ... columns of the last combination, which
        #: most of the time begins like the next one.
        self._cells: list[tuple[int, np.ndarray]] = []
        self._buffer = np.empty(len(table), dtype=np.intp)

    @classmethod
    def row_bytes(cls, table: Any, params: PlotScoresParams) -> int:
        variables = [variable(table, index) for index in params.columns]
        per_row = COUNTING_BYTES + sum(
            2 * np.min_scalar_type(len(var.values) if var.is_discrete else 0).itemsize
            for var in variables
        )
        if params.sort and params.color is not None:
            per_row += RELIEF_BYTES * (len(variables) + 1)
        return per_row

    def read(self, index: int) -> Coded:
        return coded(self.table, variable(self.table, index))

    def too_many_cells(self, *columns: Coded) -> bool:
        """Whether the widget would refuse to draw these columns: it does so before it
        knows the bins of numeric columns, of which there may be fewer."""
        sizes = (
            len(column.values) if column.points is None else CONTINGENCY_BINS for column in columns
        )
        return math.prod(sizes) > self.params.max_cells

    def counts(self, indices: tuple[int, ...], last: Coded | None = None) -> np.ndarray:
        """How many rows have each combination of the columns' codes. ``last`` stands for
        the last column, for example with the target's values in its codes."""
        *first, final = indices
        while self._cells and [index for index, _ in self._cells] != first[: len(self._cells)]:
            self._cells.pop()
        for index in first[len(self._cells) :]:
            column = self.columns[index]
            if self._cells:
                cells = self._cells[-1][1] * column.size
                cells += column.codes
            else:
                cells = column.codes.astype(np.intp)
            self._cells.append((index, cells))
        column = last or self.columns[final]
        if self._cells:
            cells = np.multiply(self._cells[-1][1], column.size, out=self._buffer)
            cells += column.codes
        else:
            cells = column.codes.astype(np.intp)
        shape = *(self.columns[index].size for index in first), column.size
        return np.bincount(cells, minlength=math.prod(shape)).reshape(shape)


class MosaicScores(CountScores):
    """Orange's scores of mosaics (``MosaicVizRank``): with a column that colours them
    (param ``color``), how its values are distributed in each cell compared to all rows;
    without one, how far the columns shown are from independent."""

    def __init__(self, ctx: JobContext, table: Any, params: PlotScoresParams):
        super().__init__(ctx, table, params)
        color = params.color
        self.color = None if color is None else coded(table, variable(table, color))
        if params.sort:
            self._sort_columns(ctx)
        if self.color is not None:
            n_colors = len(self.color.values)
            counts = np.bincount(self.color.codes, minlength=n_colors + 1)
            self.color_shares = _shares(counts[:n_colors])
            self.with_color = {
                index: self._with_color(column) for index, column in self.columns.items()
            }
        else:
            self.shares = {
                index: _shares(np.bincount(column.codes, minlength=column.size)[:-1])
                for index, column in self.columns.items()
            }

    def _with_color(self, column: Coded) -> Coded:
        """The column with the colour's value in its codes."""
        size, n_colors = column.size * self.color.size, self.color.size
        codes = column.codes.astype(np.min_scalar_type(size))
        codes *= codes.dtype.type(n_colors)
        codes += self.color.codes.astype(codes.dtype)
        return Coded(tuple(range(size - 1)), None, codes)

    def _sort_columns(self, ctx: JobContext) -> None:
        """Put the columns into Orange's order: the relevant ones first (ReliefF), or
        without a colour by name."""

        def in_order(weights: np.ndarray) -> list[int]:
            names = [variable(self.table, index).name for index in self.order]
            places = sorted(range(len(names)), key=lambda i: (-weights[i], names[i]))
            return [self.order[i] for i in places]

        if self.color is None or not len(self.table) or not self.color.values:
            self.order = in_order(np.zeros(len(self.order)))
            return
        self.report(ctx, 0, "Ordering the columns by relevance")
        columns = [self.columns[index] for index in self.order]
        key = ctx.inputs["data"], tuple(self.order), self.params.color
        self.order = order_by_relevance(ctx, key, lambda: in_order(_relevance(columns, self.color)))

    def _sizes(self) -> range:
        """How many columns a mosaic has."""
        return range(self.params.least, self.params.most + 1)

    def count(self) -> int:
        return sum(math.comb(len(self.order), size) for size in self._sizes())

    def combinations(self) -> Iterator[tuple[int, ...]]:
        for size in self._sizes():
            yield from combinations(range(len(self.order)), size)

    def score(self, combination: tuple[int, ...]) -> float | None:
        indices = tuple(self.order[i] for i in combination)
        columns = [self.columns[index] for index in indices]
        if self.too_many_cells(*columns, *([] if self.color is None else [self.color])):
            return None
        sizes = [len(column.values) for column in columns]
        inside = (slice(-1),) * len(sizes)  # without the rows with missing values
        if self.color is None:
            observed = self.counts(indices)[inside]
            expected = self.shares[indices[0]]
            for index in indices[1:]:
                expected = np.multiply.outer(expected, self.shares[index])
            expected = len(self.table) * expected
            dof = math.prod(size - 1 for size in sizes)
        else:
            counts = self.counts(indices, self.with_color[indices[-1]])
            counts = counts.reshape(*(size + 1 for size in sizes), self.color.size)[inside]
            expected = counts.sum(axis=-1)[..., None] * self.color_shares
            observed = counts[..., :-1]
            dof = (len(self.color.values) - 1) * math.prod(sizes)
        counted = expected > 1e-6
        expected, observed = expected[counted], observed[counted]
        terms = (expected - observed) ** 2 / expected
        # One after the other, as Orange adds them up: equal scores stay equal.
        return chi2_score(float(np.cumsum(terms)[-1]) if terms.size else 0.0, dof)


def _relevance(columns: list[Coded], color: Coded) -> np.ndarray:
    """ReliefF's weights of the columns, as Orange's ``MosaicVizRank`` asks for them."""
    from Orange.data import DiscreteVariable, Domain, Table
    from Orange.preprocess.score import ReliefF

    def values(column: Coded) -> np.ndarray:
        return np.where(column.codes == len(column.values), np.nan, column.codes)

    attributes = [DiscreteVariable(f"{i}", column.values) for i, column in enumerate(columns)]
    data = Table.from_numpy(
        Domain(attributes, DiscreteVariable("color", color.values)),
        np.column_stack([values(column) for column in columns]),
        values(color),
    )
    return ReliefF(n_iterations=100, k_nearest=10)(data)


class SieveScores(CountScores):
    """Orange's scores of pairs of columns for the Sieve Diagram (``SieveRank``)."""

    def count(self) -> int:
        return math.comb(len(self.order), 2)

    def combinations(self) -> Iterator[tuple[int, ...]]:
        return ((j, i) for i in range(len(self.order)) for j in range(i))

    def score(self, combination: tuple[int, ...]) -> float | None:
        column, row = (self.order[i] for i in combination)
        columns = self.columns[row], self.columns[column]
        if self.too_many_cells(*columns):
            return None
        if not all(column.values for column in columns):
            return NO_TEST
        numbers = ChiSquare.of(self.counts((row, column))[:-1, :-1])
        return chi2_score(numbers.chisq, numbers.dof)


#: The kinds of plots by the job's param ``plot``.
PLOTS: dict[str, type[PlotScores]] = {
    "mosaic": MosaicScores,
    "sieve": SieveScores,
    "linear_projection": LinearProjectionScores,
    "radviz": RadvizScores,
}


def _check_memory(ctx: JobContext, table: Any, params: PlotScoresParams) -> None:
    """Fail with ``payload_too_large`` if scoring needs more memory than there is."""
    needed = PLOTS[params.plot].row_bytes(table, params) * len(table)
    free = make_room(ctx, needed)
    if needed > free:
        message = TOO_LARGE.format(
            columns=len(params.columns), rows=len(table), needed=needed / 1e9, free=free / 1e9
        )
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)


@operation(JobKind.SCORE_PLOTS)
def score_plots(ctx: JobContext) -> dict[str, Any]:
    """Score combinations of the columns of ``inputs["data"]`` (see the module's
    documentation), with :class:`PlotScoresParams`. The result has the ``scores``, how
    many combinations there are (``total``), the ``columns`` in the order that the
    combinations follow, and in ``failed`` why combinations without a score have none, and
    how many."""
    table = ctx.table("data")
    try:
        params = PlotScoresParams.model_validate(ctx.params)
        _check_memory(ctx, table, params)
        plots = PLOTS[params.plot](ctx, table, params)
    except (StatsError, ValidationError) as exc:
        raise OperationError(ErrorCode.BAD_REQUEST, str(exc)) from exc
    end = time.monotonic() + max(params.seconds, READING_SHARE * plots.reading_seconds)
    scores: list[float | None] = []
    failed: Counter[str] = Counter()
    reported = 0.0
    for combination in islice(plots.combinations(), params.first, params.first + params.limit):
        ctx.check_cancelled()
        now = time.monotonic()
        if scores and now >= end:
            break
        if now - reported >= PROGRESS_SECONDS:
            reported, done = now, params.first + len(scores)
            plots.report(ctx, done, f"Scored {done:,} of {plots.total:,} combinations")
        try:
            scores.append(plots.score(combination))
        except NotScored as exc:
            scores.append(None)
            failed[str(exc)] += 1
    return {
        "scores": scores,
        "total": plots.total,
        "columns": plots.order,
        "failed": dict(failed),
    }
