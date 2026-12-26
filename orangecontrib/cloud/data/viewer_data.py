"""Models from the machine for Orange's viewers.

Orange's viewers read the training data of a model, which a downloaded model hasn't. It has a
small table with what they show of it instead (``server/ops/viewer_data.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from Orange.base import RandomForestModel
from Orange.classification.logistic_regression import LogisticRegressionClassifier
from Orange.data import Domain, Table

__all__ = ["for_viewers"]


def _no_values(domain: Domain, n_rows: int) -> Table:
    """A table with the target and the metas of ``domain`` in which every value is missing."""
    domain = Domain([], domain.class_vars, domain.metas)
    metas = np.empty((n_rows, len(domain.metas)), dtype=object)
    metas[:] = [var.Unknown for var in domain.metas]
    y = np.full((n_rows, len(domain.class_vars)), np.nan)
    return Table.from_numpy(domain, np.empty((n_rows, 0)), y, metas)


def for_viewers(model: Any) -> Any:
    """The downloaded ``model``, ready for Orange's viewers.

    Nomogram reads ``original_data``, which Orange drops when it pickles a model. A viewer of a
    forest's trees gives the rows of a selected node, whose places it takes from the leaves'
    numbers. So for these there is a row for each leaf, in which every value is missing.
    """
    instances = getattr(model, "instances", None)
    if instances is None:
        return model
    if isinstance(model, LogisticRegressionClassifier):
        model.original_data = instances
    elif isinstance(model, RandomForestModel):
        leaves = max(tree.get_n_leaves() for tree in model.skl_model.estimators_)
        model.instances = _no_values(instances.domain, int(leaves))
    return model
