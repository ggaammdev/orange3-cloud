"""How long CN2 Rule Induction takes, before a job trains it.

CN2 finds one rule after the other, each by comparing all rows that are left. It can't use
several cores, and the number of rules grows with the rows, often by as much, so ten times
the rows take up to a hundred times as long: seconds for 1,000 rows, hours for 100,000.
:func:`only_says` finds it out in a few seconds, by training on some of the rows:

* **How many rules** there will be: from their number in tables of 500 rows, twice as many,
  and so on (:func:`_growth`).
* **How long a rule takes:** the average in these tables, and the first ones of a larger
  table. Most rules take less, because the rows that a rule covers are gone (:data:`LEFT`).

It is a rough guess: on tables of five kinds with up to 40,000 rows, and with several
settings, between half and twice the real time.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from orangecontrib.cloud.server.ops.learners import inner_learners, learner_name, resolved
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.rules import means
from orangecontrib.cloud.server.worker import JobCancelled, JobContext

__all__ = ["expected_seconds", "is_rule_learner", "only_says"]

log = logging.getLogger(__name__)

#: The first table to try, the most rows of one that is trained to the end, and the rows of
#: the one that only gives its first rules, and how many.
SMALLEST, LARGEST, LARGE, FIRST_RULES = 500, 8000, 20_000, 3
#: The trials end after this time, and one of them after this (seconds).
TRIALS, TRIAL = 2.0, 4.0
#: The share of the rows that a rule finds on average: in order, for one class after the
#: other, and with weights, which keep all rows.
LEFT = {"ordered": 0.4, "unordered": 0.7, "weighted": 1.0}
#: CN2 is at its end when about ``exp(-TAIL)`` of the rows are left.
TAIL = 2.5
#: For :func:`_growth`: the variance of the logarithm of a trial's number of rules, by that
#: of the growth between tables.
DOUBT = (0.25 / 0.2) ** 2


def is_rule_learner(learner: Any) -> bool:
    """Whether it is CN2 Rule Induction's learner (Orange's, or the machine's stand-in)."""
    from Orange.classification.rules import _RuleLearner

    return isinstance(learner, _RuleLearner) and hasattr(learner, "covering_algorithm")


class _Enough(Exception):
    """Ends a trial."""


@dataclass
class _Trial:
    """What training on some rows showed."""

    rows: int
    seconds: float
    rules: float

    @property
    def per_rule(self) -> float:
        """Seconds."""
        return self.seconds / self.rules


def _try(
    learner: Any, data: Any, check: Callable[[], None], most_rules: float = math.inf
) -> _Trial:
    """Train on ``data``, for at most :data:`TRIAL` seconds and ``most_rules`` rules. If that
    ends it, the rest is a guess: each rule covers about the same share of the rows that are
    left, so the last rows take most of the rules (:data:`TAIL`)."""
    n_rules, covered = 0, 0.0
    started = time.perf_counter()
    ended = started

    def after_rule(share: float) -> None:
        nonlocal n_rules, covered, ended
        check()
        n_rules, covered, ended = n_rules + 1, covered + share, time.perf_counter()
        if n_rules >= most_rules or ended - started > TRIAL:
            raise _Enough

    done = 1.0
    learner.set_progress_advance_callback(after_rule)
    try:
        learner(data)
        ended = time.perf_counter()
    except _Enough:
        done = min(-math.log(max(1 - covered, 1e-6)) / TAIL, 1.0) or 1.0
    finally:
        learner.set_progress_advance_callback(None)
    return _Trial(len(data), (ended - started) / done, max(n_rules, 1) / done)


def _growth(trials: Sequence[_Trial]) -> float:
    """``g`` if the number of rules grows as the rows to the power of ``g``: 0 if a few rules
    say everything, and 1, so as much as the rows, in all tables with some noise. So it is 1
    as far as the trials don't show otherwise (:data:`DOUBT`): the numbers of small tables
    vary a lot."""
    rows, rules = (np.log([getattr(t, name) for t in trials]) for name in ("rows", "rules"))
    rows = rows - rows.mean()
    known = (rows**2).sum()
    if not known:
        return 1.0
    shown = (rows * rules).sum() / known
    return float(np.clip(1 + (shown - 1) * known / (known + DOUBT), 0, 1))


def _seconds(
    learner: Any, data: Any, n_rows: int, short: float, check: Callable[[], None]
) -> float:
    """How long ``learner`` takes for ``n_rows`` rows like those of ``data``. If it is surely
    less than ``short``, the answer is the most that it can take, after a single trial."""
    random = np.random.RandomState(0)

    def some(rows: int) -> Any:
        return data[np.sort(random.choice(len(data), min(rows, len(data)), replace=False))]

    began = time.perf_counter()
    trials = [_try(learner, some(SMALLEST), check)]
    at_most = trials[0].seconds * max(n_rows / trials[0].rows, 1) ** 2
    if at_most < short:
        return at_most
    while time.perf_counter() - began < TRIALS and 2 * trials[-1].rows <= min(LARGEST, n_rows):
        trials.append(_try(learner, some(2 * trials[-1].rows), check))
    last = trials[-1]
    n_rules = last.rules * (n_rows / last.rows) ** _growth(trials)

    large = _try(learner, some(min(LARGE, n_rows)), check, FIRST_RULES)
    weighted = means(learner.covering_algorithm, "weighted")
    in_order = means(learner.rule_ordering, "ordered")
    left = LEFT["weighted" if weighted else "ordered" if in_order else "unordered"]
    # A rule takes some time, and some for each row that is left: all of them in ``large``.
    more_rows = max(large.rows - left * last.rows, 1)
    per_row = max(large.per_rule - last.per_rule, 0) / more_rows
    per_rule = last.per_rule + per_row * left * (n_rows - last.rows)
    return n_rules * per_rule


def _inside(learner: Any, data: Any) -> list[tuple[Any, int]]:
    """The CN2 learners that training ``learner`` trains: itself, or those inside of it. With
    each, how often it is trained: Stacking also trains each of its learners once per fold."""
    learner = resolved(learner, data)
    if is_rule_learner(learner):
        return [(learner, 1)]
    times = 1 + getattr(learner, "k", 0) if hasattr(learner, "learners") else 1
    return [
        (rules, times * inner_times)
        for inner in inner_learners(learner)
        for rules, inner_times in _inside(inner, data)
    ]


def expected_seconds(
    learner: Any,
    data: Any,
    n_rows: int,
    folds: int,
    short: float,
    check: Callable[[], None],
) -> tuple[float, float]:
    """About how long the CN2 learners take that training ``learner`` trains, on ``n_rows``
    rows like those of ``data``, ``folds`` times: all of them together on one core, and the
    longest that has to run on one core. Whether it takes less than ``short`` in all doesn't
    matter. ``check()`` is called often and may raise an error to end it.

    The folds are trained side by side, and so are those of a Stacking that is trained once
    (:mod:`.stacking`)."""
    in_all = longest = 0.0
    inside = _inside(learner, data)
    for rules, times in inside:
        try:
            each = short / (len(inside) * times * folds)
            seconds = _seconds(rules, data, n_rows, each, check)
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - the training will report it
            log.info("Couldn't try %s: %s", learner_name(rules), exc)
            continue
        in_all += folds * times * seconds
        longest += seconds * (times if folds > 1 else min(times, 2))
    return in_all, longest


def only_says(
    ctx: JobContext, learners: Sequence[Any], data: Any, n_rows: int, folds: int = 1
) -> dict[str, Any] | None:
    """What a job answers instead of training ``learners`` on ``n_rows`` rows like those of
    ``data``, ``folds`` times each, if CN2 takes longer for it than the job's param
    ``most_seconds``: the values ``rows``, ``learner`` (the names of those that take that
    long) and ``expected_seconds``."""
    most_seconds = ctx.params.get("most_seconds")
    if most_seconds is None or n_rows <= SMALLEST:
        return None
    slow = [learner for learner in learners if _inside(learner, data)]
    if not slow:
        return None
    names = ", ".join(learner_name(learner) for learner in slow)
    ctx.progress(0.0, f"Trying {names} on some rows, to see how long it takes")
    short = float(most_seconds) / len(slow)
    times = [
        expected_seconds(each, data, n_rows, folds, short, ctx.check_cancelled) for each in slow
    ]
    in_all, longest, threads = sum(t[0] for t in times), max(t[1] for t in times), worker_threads()
    seconds = longest
    if in_all > threads * longest:  # the last ones start when the others are nearly done
        seconds = in_all / threads + longest * (1 - 1 / threads)
    if seconds <= float(most_seconds):
        return None
    return {"rows": len(data), "learner": names, "expected_seconds": seconds}
