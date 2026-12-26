"""The formulas of columns whose values come from something that the machine learned from
all rows: a model, a column's distribution, or principal components.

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

Orange's principal components have the second problem too: they equal only themselves. A
model that is trained in another process, or downloaded and sent back, has copies of its
table's columns. Orange doesn't find these in the table, so it computes them from the columns
that the components were made from. These aren't there either, so the model gets arbitrary
numbers, and nothing says so. :class:`LearnedTogether` gives such formulas a key, and
:func:`matching_copies` replaces those of a recipe of Orange's by ones that equal their copies.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
from Orange.classification.simple_tree import ContinuousNode, PredictorNode, SimpleTreeModel
from Orange.data import Domain, Instance, Table, Variable
from Orange.data.util import SharedComputeValue
from Orange.preprocess.discretize import Discretizer
from Orange.preprocess.impute import ReplaceUnknownsModel
from Orange.preprocess.transformation import Transformation
from Orange.projection.base import TransformDomain

from orangecontrib.cloud.protocol.pickles import stable_digest

__all__ = ["LearnedFormula", "LearnedTogether", "matching_copies", "model_formula"]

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


class LearnedTogether:
    """What several columns are computed from (``compute_shared`` of their formulas), such as
    the principal components of the rows. Two are equal if they have the same ``key``, which
    is made from the contents of ``formula``."""

    def __init__(self, formula: Callable[[Table], np.ndarray]):
        self.formula = formula
        self.key = stable_digest(formula)

    def __call__(self, data: Table) -> np.ndarray:
        return self.formula(data)

    def __eq__(self, other: Any) -> bool:
        return type(self) is type(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash((type(self), self.key))


def _clear_unused(node: Any) -> None:
    """Set what the nodes of Orange's simple tree don't use to 0. Its C code leaves there
    what was in the memory, so equal trees would have different pickles, and keys."""
    contents = node.contents
    if contents.type != ContinuousNode:
        contents.split = 0
    if contents.type == PredictorNode:
        contents.split_attr = 0
    for i in range(contents.children_size):
        _clear_unused(contents.children[i])


def model_formula(formula: ReplaceUnknownsModel, key: str | None = None) -> LearnedFormula:
    """The ``formula`` of a column whose missing values a model fills in, without what the
    model doesn't need for that."""
    model = formula.model
    model.original_data = None
    if formula.variable.is_continuous:  # all its different values, which only a class needs
        model.used_vals = None
    if isinstance(model, SimpleTreeModel):
        _clear_unused(model.node)
    return LearnedFormula(formula.variable, formula, key)


def matching_copies(domain: Domain, known: Domain) -> Domain:
    """``domain``, in which each column that ``known`` hasn't equals its copies: Orange's
    formulas that equal only themselves get a key."""
    together: dict[int, LearnedTogether] = {}

    def matching(var: Variable) -> Variable:
        formula = var.compute_value
        if formula is None or var in known:
            return var
        if isinstance(formula, ReplaceUnknownsModel):
            return var.copy(compute_value=model_formula(formula))
        if isinstance(formula, Discretizer) and isinstance(formula.points, np.ndarray):
            formula.points = formula.points.tolist()  # arrays can't be compared with ``==``
        shared = getattr(formula, "compute_shared", None)
        if isinstance(formula, SharedComputeValue) and isinstance(shared, TransformDomain):
            if id(shared) not in together:
                together[id(shared)] = LearnedTogether(shared)
            formula = copy.copy(formula)
            formula.compute_shared = together[id(shared)]
            return var.copy(compute_value=formula)
        return var

    parts = domain.attributes, domain.class_vars, domain.metas
    new = [tuple(matching(var) for var in part) for part in parts]
    same = all(
        a is b for old, part in zip(parts, new, strict=True) for a, b in zip(old, part, strict=True)
    )
    return domain if same else Domain(*new)
