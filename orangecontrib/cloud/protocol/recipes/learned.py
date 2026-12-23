"""The formulas of columns whose values come from something large that the machine
learned from all rows: a model, or a column's distribution.

Orange puts what it learned into the new column's ``compute_value``, so that the
column can be computed from other data too, for example when a model that was trained
on it predicts. :class:`LearnedFormula` holds such a formula of Orange's, with two
differences:

* **It stays on the machine** when the table's columns or rows go to the user's
  computer (``dumps_light``). There a column's formula only has to be told from
  another one's. A model that is downloaded has it, and Cloud Download asks for it.
* **It has a key**, by which two formulas are equal. Orange's formulas with a model
  are equal only if they have the same model object. But the machine may drop a table
  and make it again, and its columns then have to match the ones that other tables
  got from it before.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from Orange.data import Instance, Table, Variable
from Orange.preprocess.transformation import Transformation

from orangecontrib.cloud.protocol.pickles import stable_digest

__all__ = ["LearnedFormula"]

NOT_HERE = (
    "What fills in the missing values of '{name}' was learned on the cloud machine and is "
    "still there, so they can't be filled in here. Use a Cloud widget for this step."
)


class LearnedFormula(Transformation):
    """Computes a column with ``formula``, one of Orange's that was fitted on all rows
    and fills in the missing values of ``variable``. ``key`` names it; without one, it
    is made from the formula's contents."""

    #: What ``dumps_light`` leaves out.
    learned_attribute = "formula"

    def __init__(
        self, variable: Variable, formula: Callable[[Table], np.ndarray], key: str | None = None
    ):
        super().__init__(variable)
        self.formula = formula
        self.key = stable_digest(formula) if key is None else key

    def __call__(self, data: Any) -> Any:
        """The column's values for ``data``, a table or a row of one."""
        if self.formula is None:
            raise ValueError(NOT_HERE.format(name=self.variable.name))
        if isinstance(data, Instance):
            return self.formula(Table.from_list(data.domain, [data]))[0]
        return self.formula(data)

    def __eq__(self, other: Any) -> bool:
        return super().__eq__(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash((type(self), self.variable, self.key))
