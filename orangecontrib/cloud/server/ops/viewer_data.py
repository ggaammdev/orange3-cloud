"""What Orange's viewers read from a model besides the model itself.

In Orange that is the training data, which the learner's widget puts into the model. A model that
was trained here gets a small table instead, in the same place (``Model.instances``), and only if
a viewer needs one: the training data can be gigabytes, and is on the machine already.

* CN2 Rule Viewer and Pythagorean Forest read only its columns: it has no rows.
* Nomogram draws logistic regression from four things in each column: the smallest and the
  largest value, where its axis ends, and the mean or the most frequent value, where its marker
  is at first. So the table has a few rows with the same ones (:func:`nomogram_data`).

The add-on prepares the downloaded model with them (``data/viewer_data.py``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np

__all__ = ["for_viewers", "nomogram_data"]

#: Values looked at together.
BLOCK_CELLS = 4_000_000
#: The rows of :func:`nomogram_data`, and its values, at most. With fewer than a skewed column
#: needs, the mean is off by less than this share of the axis: under a pixel.
MAX_ROWS, MAX_CELLS = 1000, 1_000_000


def for_viewers(model: Any, data: Any) -> Any:
    """The model trained on ``data``, with what Orange's viewers need."""
    from Orange.base import RandomForestModel
    from Orange.classification.logistic_regression import LogisticRegressionClassifier
    from Orange.classification.rules import _RuleClassifier

    if isinstance(model, (_RuleClassifier, RandomForestModel)):
        model.instances = data[:0]
    elif isinstance(model, LogisticRegressionClassifier):
        model.instances = nomogram_data(model, data)
    return model


def _nomogram_columns(model: Any) -> list[Any] | None:
    """The columns that Nomogram has an axis for: those of the training data that the model's
    come from, or else the model's own. ``None`` if it can't draw the model. As Orange's
    ``OWNomogram.reconstruct_domain``, whose module needs Qt."""
    from Orange.data import Variable

    original = model.original_domain
    columns: dict[Any, None] = {}
    for attr in model.domain.attributes:
        filled_in = getattr(attr.compute_value, "variable", None)
        coded = getattr(filled_in, "compute_value", None)
        var = getattr(coded, "variable", None)
        if not isinstance(var, Variable):
            if attr.name not in original:
                return None
            var = attr
        in_data = var.name in original
        columns.setdefault(original[var.name] if in_data else attr)
    return list(columns)


class _Column:
    """What Nomogram needs of a numeric column, from all rows."""

    def __init__(self) -> None:
        self.low, self.high, self.sum, self.n = math.inf, -math.inf, 0.0, 0

    def add(self, values: np.ndarray) -> None:
        """Look at some of the rows."""
        values = values[~np.isnan(values)]
        if values.size:
            self.low = min(self.low, float(values.min()))
            self.high = max(self.high, float(values.max()))
            self.sum += float(values.sum())
            self.n += values.size

    @property
    def mean(self) -> float:
        """The mean of the known values, of which there must be one."""
        return min(max(self.sum / self.n, self.low), self.high)

    def rows_needed(self) -> int:
        """How many values between the smallest and the largest, with these two, can have this
        mean."""
        if not self.n or self.low == self.high:
            return 1
        nearer = min(self.mean - self.low, self.high - self.mean)
        share = nearer / (self.high - self.low)
        return math.ceil(1 / share) if share > 1 / MAX_ROWS else MAX_ROWS

    def values(self, n: int) -> np.ndarray:
        """``n`` values with the same extremes and mean."""
        if not self.n:
            return np.full(n, np.nan)
        rest = (n * self.mean - self.low - self.high) / (n - 2)
        values = np.full(n, min(max(rest, self.low), self.high))
        values[:2] = self.low, self.high
        return values


class _Categories:
    """The same of a categorical column."""

    def __init__(self, n_values: int):
        self.counts, self.missing = np.zeros(n_values, dtype=np.int64), 0

    def add(self, values: np.ndarray) -> None:
        """Look at some of the rows."""
        known = values[~np.isnan(values)].astype(np.intp)
        self.counts += np.bincount(known, minlength=len(self.counts))
        self.missing += len(values) - len(known)

    def rows_needed(self) -> int:
        """One, with the most frequent value."""
        return 1

    def values(self, n: int) -> np.ndarray:
        """``n`` times the most frequent value, which may be that it is missing."""
        most = self.counts.argmax() if self.counts.size else 0
        known = self.counts.size and self.counts[most] >= self.missing
        return np.full(n, float(most) if known else np.nan)


def _blocks(data: Any, domain: Any) -> Iterator[np.ndarray]:
    """The attributes and the class of ``domain``, some rows of ``data`` at a time."""
    import scipy.sparse as sp

    step = max(1000, BLOCK_CELLS // len(domain.variables))
    for start in range(0, len(data), step):
        block = data[start : start + step].transform(domain)
        x = block.X.toarray() if sp.issparse(block.X) else block.X
        yield np.column_stack((x, np.asarray(block.Y, dtype=float)))


def nomogram_data(model: Any, data: Any) -> Any:
    """A small table that gives the same nomogram of a logistic regression ``model`` as
    ``data``, its training data; ``None`` if Orange can't draw it. In each numeric column, the
    smallest and the largest value and the mean are those of all rows of ``data``, and in each
    categorical one the most frequent value. The target has the values that it has there."""
    from Orange.data import Domain, Table

    columns = _nomogram_columns(model)
    if not columns:
        return None
    domain = Domain(columns, model.original_domain.class_var)
    found = [_Categories(len(v.values)) if v.is_discrete else _Column() for v in domain.variables]
    for block in _blocks(data, domain):
        for column, values in zip(found, block.T, strict=True):
            column.add(values)
    classes = np.flatnonzero(found.pop().counts)
    n = max(column.rows_needed() for column in found)
    n = max(3, len(classes), min(n, MAX_ROWS, MAX_CELLS // len(columns)))
    x = np.column_stack([column.values(n) for column in found])
    return Table.from_numpy(domain, x, np.resize(classes, n).astype(float))
