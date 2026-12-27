"""What the jobs that train models need to know of Orange's learners: their names, the
learners that they train inside (Stacking, Calibrated Learner), and how many cores they get.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from orangecontrib.cloud.server.ops.sparse_rows import trained_sparse

__all__ = [
    "inner_learners",
    "learner_name",
    "limit_cores",
    "resolved",
    "train",
    "use_all_cores",
]

#: scikit-learn's value for all cores.
ALL = -1


def learner_name(learner: Any) -> str:
    """The learner's name as Orange shows it, e.g. "random forest"."""
    return str(getattr(learner, "name", None) or type(learner).__name__)


def resolved(learner: Any, data: Any) -> Any:
    """The learner that trains on ``data``: a ``Fitter`` has one for categories and one for
    numbers. ``None`` if it has none for the target of ``data``: the training says so."""
    from Orange.modelling import Fitter

    if not isinstance(learner, Fitter):
        return learner
    try:
        return learner.get_learner(data)  # cached, so the training uses it
    except TypeError:
        return None


def inner_learners(learner: Any) -> list[Any]:
    """The learners that ``learner``, a :func:`resolved` one, trains as a part of its own
    training: those of Stacking, with the one that puts them together, and the one whose
    probabilities Calibrated Learner corrects."""
    from Orange.base import Learner

    inner = [
        *(getattr(learner, "learners", None) or ()),
        getattr(learner, "aggregate", None),
        getattr(learner, "base_learner", None),
    ]
    return [each for each in inner if isinstance(each, Learner)]


def _wanted(current: Any, n_jobs: int) -> bool:
    """Whether a learner set to ``current`` cores gets ``n_jobs``: 1, ``None`` and -1 are
    defaults (one core, or all), and any other number is the most that it may have."""
    if current in (1, None, ALL):
        return True
    return n_jobs != ALL and isinstance(current, int) and current > n_jobs


def _all_inside(learner: Any, data: Any) -> Iterator[Any]:
    """The :func:`resolved` learner, and those that it trains inside, and theirs."""
    learner = resolved(learner, data)
    yield learner
    for inner in inner_learners(learner):
        yield from _all_inside(inner, data)


def limit_cores(learner: Any, data: Any, n_jobs: int) -> None:
    """Give a learner ``n_jobs`` cores, if it can use several, and the same to each of the
    learners that it trains inside, one after the other. The model doesn't depend on it."""
    from Orange.base import SklLearner

    for each in _all_inside(learner, data):
        params = getattr(each, "params", None)
        if not isinstance(each, SklLearner) or not isinstance(params, dict):
            continue
        if "n_jobs" in params and _wanted(params["n_jobs"], n_jobs):
            params["n_jobs"] = n_jobs
        # AdaBoost keeps the learner that it boosts as scikit-learn's own.
        boosted = params.get("estimator")
        if hasattr(boosted, "get_params"):
            own = boosted.get_params(deep=False)
            if "n_jobs" in own and _wanted(own["n_jobs"], n_jobs):
                boosted.set_params(n_jobs=n_jobs)


def use_all_cores(learner: Any, data: Any) -> None:
    """Let a learner that runs on one core by default (Orange's random forests have
    ``n_jobs=1``) use all cores, and those that it trains inside."""
    limit_cores(learner, data, ALL)


def train(learner: Any, data: Any) -> Any:
    """The model of ``learner`` for ``data``."""
    inside = list(_all_inside(learner, data))
    with trained_sparse(inside):
        return _trained(learner, data, inside)


def _trained(learner: Any, data: Any, inside: list[Any]) -> Any:
    from threadpoolctl import threadpool_limits

    # Scoring Sheet multiplies matrices so small that NumPy's threads only wait for each
    # other: with 8 of them, it took a fifth longer and eight times the processors' time.
    sheet = "Orange.classification.scoringsheet"
    if any(type(each).__module__ == sheet for each in inside):
        with threadpool_limits(limits=1, user_api="blas"):
            return learner(data)
    return learner(data)
