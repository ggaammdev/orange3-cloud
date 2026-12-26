"""Stacking's learners trained side by side.

Orange's Stacking cross-validates each of its learners, trains them once more on all rows,
and trains another learner to put their predictions together. It does all of this one after
the other. :func:`train_folds` does the cross-validation first, as an ``evaluate`` job does
(:mod:`.parts`): every learner on every fold is a part, and the parts run side by side as far
as cores and memory allow. Then Orange's own code runs, with learners that already know what
they predict for these folds. So the model is the one that Orange makes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from Orange.base import Learner, Model

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server.ops.evaluate import predictions_bytes
from orangecontrib.cloud.server.ops.learners import learner_name, resolved
from orangecontrib.cloud.server.ops.parts import MIN_PART_MEMORY_FACTOR, Part, Run, run_parts
from orangecontrib.cloud.server.worker import JobContext, OperationError

__all__ = ["train_folds"]


class _Known:
    """Stands for the model of a fold: it predicts what is known for the fold's rows."""

    Value, Probs, ValueProbs = Model.Value, Model.Probs, Model.ValueProbs

    def __init__(self, part: Part):
        self.part = part

    def __call__(self, data: Any, ret: int = Model.Value) -> Any:
        if ret == Model.ValueProbs:
            return self.part.predicted, self.part.probabilities
        return self.part.probabilities if ret == Model.Probs else self.part.predicted


class _KnowsFolds(Learner):
    """A learner that has been trained on some sets of rows, given by their IDs."""

    def __init__(self, learner: Any, folds: list[tuple[Any, Part]]):
        super().__init__()
        self.learner, self.folds = learner, folds

    def __call__(self, data: Any, progress_callback: Any = None) -> Any:
        """The model of a set of rows that it knows, else that of the learner."""
        for ids, part in self.folds:
            if np.array_equal(ids, data.ids):
                return _Known(part)
        return self.learner(data)


def train_folds(ctx: JobContext, learner: Any, data: Any, progress: float) -> bool:
    """Do the cross-validation of ``learner``, if it is Orange's Stacking, so that calling it
    with ``data`` only does the rest. This changes the learner: it is the job's own copy. The
    parts take the job's progress to ``progress``."""
    from Orange.ensembles.stack import StackedLearner
    from Orange.evaluation import CrossValidation

    stacked = resolved(learner, data)
    if not isinstance(stacked, StackedLearner):
        return False
    data = stacked.preprocess(data)
    names = [learner_name(inner) for inner in stacked.learners]
    run = Run(
        data=data,
        test_data=None,
        indices=CrossValidation(k=stacked.k).get_indices(data),
        learners=[dumps(inner) for inner in stacked.learners],
        names=names,
        progress=progress,
        result_bytes=predictions_bytes(data.domain.class_var, len(data), len(names)),
    )
    keys = [(fold, i) for fold in range(len(run.indices)) for i in range(len(names))]
    run_parts(ctx, run, keys, MIN_PART_MEMORY_FACTOR * table_memory(data))
    for (_, i), part in sorted(run.parts.items()):
        if part.failed is not None:  # Orange would go on with arbitrary numbers
            raise OperationError(ErrorCode.JOB_FAILED, f"{names[i]}: {part.failed}")
    ids = [data.ids[rows] for rows, _ in run.indices]
    stacked.learners = [
        _KnowsFolds(inner, [(ids[fold], run.parts[(fold, i)]) for fold in range(len(ids))])
        for i, inner in enumerate(stacked.learners)
    ]
    stacked.preprocess = lambda _data, progress_callback=None: data  # done above
    return True
