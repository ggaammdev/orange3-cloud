"""What new columns are computed from: a column's formula is Orange's ``compute_value``.

The machine replays a step of Orange's own widgets if the new columns' formulas are plain ones,
which hold no numbers taken from data (:data:`PLAIN_FORMULAS`). A widget on the user's computer
that learned something, learned it from the placeholder row. The add-on asks the same about the
columns of a cloud table that is Apply Domain's template: other formulas come from the machine,
which has to compute with its own ones (``recipes/template.py``).
"""

from __future__ import annotations

from typing import Any

from orangecontrib.cloud.protocol.pickles import qualified_class_name

__all__ = ["FEATURE_FUNC", "LOOKUP", "PLAIN_FORMULAS", "is_learned", "sources"]

FEATURE_FUNC = "Orange.widgets.data.owfeatureconstructor.FeatureFunc"
LOOKUP = "Orange.preprocess.transformation.Lookup"

#: Kinds of ``compute_value`` that carry no numbers learned from data: copies,
#: one-hot coding from a column's own categories, Feature Constructor's
#: expressions, and mappings of a column's own categories (Edit Domain's
#: renaming, merging and turning categories into numbers or text; checked
#: further by ``server/ops/derive.py``). Add a kind only after checking that it
#: learns nothing.
PLAIN_FORMULAS = frozenset({
    "Orange.preprocess.transformation.Identity",
    "Orange.preprocess.transformation.Indicator",
    "Orange.preprocess.transformation.Indicator1",
    FEATURE_FUNC,
    LOOKUP,
})  # fmt: skip


def sources(compute_value: Any) -> list[Any]:
    """The variables that a plain ``compute_value`` reads."""
    if qualified_class_name(compute_value) == FEATURE_FUNC:
        return [var for _, var in compute_value.args]
    return [compute_value.variable]


def is_learned(var: Any, known: Any) -> bool:
    """Whether computing the column ``var`` for a table with the domain ``known`` takes a
    formula that isn't plain: its own, or that of a column that it is computed from."""
    compute_value = var.compute_value
    if var in known or compute_value is None:
        return False
    if qualified_class_name(compute_value) not in PLAIN_FORMULAS:
        return True
    return any(is_learned(source, known) for source in sources(compute_value))
