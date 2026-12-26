"""Whether a learner finds more than chance: the ``permute`` job, for Cloud Permutation Plot.

``permute`` gets a pickled Orange learner (part ``learner``) and a table (input ``data``). It
shuffles the target many times and scores the learner on each such table as the ``validate``
job does: trained on all rows, and cross-validated (:class:`~.validate.Validation`). A learner
that finds something in the data scores better with the true target than with a shuffled one.

**The permutations are Orange's.** Its Permutation Plot sets the seed 0 and shuffles the target
in place, again and again. So a permutation has a number, and it is the same one in every job:
the add-on asks for those that it doesn't have yet. Number 0 is the target as it is. (A learner
that draws from numpy's global random numbers changes Orange's next permutation. Not here.)

**Memory.** The tables share all but the target. :class:`Shuffles` keeps the order of the rows
of all permutations, or of every tenth for example if they are too large, and makes the others
from these where a part needs them.

**Rows without a target value** are left out before the target is shuffled, as in Orange's Test
& Score. Its Permutation Plot stops with an error, or, if the target has two values, takes them
for rows with the first one and finds no correlations.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from pydantic import ValidationError

from orangecontrib.cloud.protocol.jobs import JobKind, PermuteParams, PermuteResult
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server.ops.evaluate import check_learners
from orangecontrib.cloud.server.ops.folds import SAME_TARGET, Folds
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR, Key, run_parts
from orangecontrib.cloud.server.ops.prepared_rows import refuse
from orangecontrib.cloud.server.ops.rule_time import only_says
from orangecontrib.cloud.server.ops.validate import Validation
from orangecontrib.cloud.server.worker import JobContext, operation

__all__ = ["Permutations", "Shuffles", "permute_operation"]

#: The orders of the rows that are kept take at most this much memory (bytes).
MOST_BYTES = 256 * 2**20


class Shuffles:
    """The orders of ``n_rows`` rows after 0, 1, 2 ... up to ``last`` shuffles, one after the
    other, as ``np.random.seed(0)`` and ``np.random.shuffle`` make them."""

    def __init__(self, n_rows: int, last: int, most_bytes: int = MOST_BYTES):
        self.last = last
        order = np.arange(n_rows)
        #: One of so many orders is kept.
        self.every = max(1, -(-(last + 1) * order.nbytes // most_bytes))
        self._kept = [(np.random.RandomState(0).get_state(), order)]

    def make(self) -> Iterator[np.ndarray]:
        """All orders. Call it once, to its end, before :meth:`order`."""
        random = np.random.RandomState(0)
        order = self._kept[0][1].copy()
        yield order
        for number in range(1, self.last + 1):
            random.shuffle(order)
            if number % self.every == 0:
                self._kept.append((random.get_state(), order.copy()))
            yield order

    def order(self, number: int) -> np.ndarray:
        """The order after ``number`` shuffles."""
        state, order = self._kept[number // self.every]
        if number % self.every:
            random, order = np.random.RandomState(), order.copy()
            random.set_state(state)
            for _ in range(number % self.every):
                random.shuffle(order)
        return order


class Permutations(Validation):
    """A learner on the table with a target that is shuffled as often as each of ``numbers``
    says."""

    def __init__(self, ctx: JobContext, data: Any, learner: Any, numbers: Sequence[int], k: int):
        names = [f"permutation {number}" if number else "the target itself" for number in numbers]
        super().__init__(ctx, data, [dumps(learner)] * len(numbers), names, k)
        self.numbers = numbers
        self._shuffles = Shuffles(len(self.known), max(numbers))
        self.correlations = self._correlations()
        self._last: tuple[int, np.ndarray] = (0, self.known)
        self._done = 0
        #: When the parts started.
        self.started = 0.0

    def _correlations(self) -> list[float]:
        """How much each shuffled target is like the true one: Spearman's correlation in
        percent, without its sign, as in Orange. All values have ranks, and the shuffled ones
        have the same, so they are ranked only once."""
        from scipy.stats import rankdata

        ranks = rankdata(self.known)
        ranks -= ranks.mean()
        if not ranks.any():
            raise refuse(SAME_TARGET)
        products = []
        for order in self._shuffles.make():
            self.ctx.check_cancelled()
            products.append(ranks @ ranks[order])
        return [float(100 * abs(products[number] / products[0])) for number in self.numbers]

    def _target(self, number: int) -> np.ndarray:
        """The target after so many shuffles, for the rows that have a target value."""
        last = self._last
        if last[0] != number:  # a part and a score need it more than once
            last = self._last = (number, self.known[self._shuffles.order(number)])
        return last[1]

    def table(self, learner_i: int) -> Any:
        """The table with the shuffled target. It shares the rest with ``data``."""
        data, target = self.data, self._target(self.numbers[learner_i])
        if self.rows is not None:
            target, some = data.Y.copy(), target
            target[self.rows] = some
        table = data[:0]
        with table.unlocked_reference():
            table.X, table.metas, table.W, table.ids = data.X, data.metas, data.W, data.ids
            table.Y = target
        return table

    def folds(self, learner_i: int) -> Folds:
        """The folds for a shuffled target: the classes have the same shares in each."""
        return self.folds_for(self._target(self.numbers[learner_i]))

    def part_done(self, key: Key) -> None:
        self._done += 1
        super().part_done(key)

    def found(self) -> dict[str, Any]:
        """The scores so far, and how long the job takes if the other parts take as long."""
        n_parts = len(self.numbers) * (self.k + 1)
        seconds = (time.monotonic() - self.started) * n_parts / self._done
        return {
            **super().found(),
            "correlations": self.correlations,
            "expected_seconds": seconds,
        }


@operation(JobKind.PERMUTE)
def permute_operation(ctx: JobContext) -> dict[str, Any]:
    """Score ``parts["learner"]`` on ``inputs["data"]`` with a shuffled target, with
    :class:`PermuteParams` (see the module's documentation). The values are a
    :class:`PermuteResult`, or what :func:`~.rule_time.only_says` says."""
    try:
        params = PermuteParams.model_validate(ctx.params)
    except ValidationError as exc:
        raise refuse(str(exc)) from exc
    data = ctx.table("data")
    learners = check_learners([ctx.parts.get("learner")])
    if data.domain.class_var is None:
        raise refuse("The data has no target variable.")
    ctx.progress(0.0, "Shuffling the target")
    numbers = params.permutations
    run = Permutations(ctx, data, learners[0], numbers, params.folds)
    rows, keys = len(run.known), run.keys()
    # The rules of a shuffled target take longer to find.
    shuffled = run.table(numbers.index(max(numbers)))
    if (only := only_says(ctx, learners, shuffled, rows, len(keys))) is not None:
        return only
    ctx.progress(0.0, f"Training on {rows:,} rows")
    run.started = time.monotonic()
    schedule = run_parts(ctx, run, keys, MIN_PART_MEMORY_FACTOR * table_memory(data))
    ctx.check_cancelled()
    ctx.progress(1.0, "Scored")
    return PermuteResult(
        rows=rows,
        rows_without_target=len(data) - rows,
        scorer=run.scorer.__name__,
        scores=run.scores,
        correlations=run.correlations,
        parts=len(keys),
        parallel=schedule.parallel,
        threads_per_part=schedule.threads_per_part,
        part_memory_bytes=[schedule.part_memory.get(i, 0) for i in range(len(numbers))],
        parts_run_again=schedule.run_again,
    ).model_dump(mode="json")
