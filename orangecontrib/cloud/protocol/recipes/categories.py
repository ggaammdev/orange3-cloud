"""Cloud Categories' recipe: Edit Domain's "as categorical" and "merge" on all rows.

Orange has no recipe for these, which need the values and counts of all rows.
:class:`ColumnCategories` makes a numeric or text column categorical with the
values found on all rows, and merges values by their counts on all rows, as
Edit Domain does on the whole table. The functions with which the widget does
this are repeated here (adapted from Orange 3.41, GPL-3.0-or-later:
``Orange/widgets/data/oweditdomain.py``).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from enum import IntEnum
from typing import Any

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.preprocess.preprocess import Preprocess
from Orange.preprocess.transformation import Lookup, MappingTransform
from Orange.version import short_version

from orangecontrib.cloud.protocol.recipes.value_counts import ValueCounts, value_counts

__all__ = [
    "MERGED_NAME",
    "ColumnCategories",
    "Merge",
    "as_categorical",
    "category_names",
    "infrequent",
    "merge_categories",
]


class Merge(IntEnum):
    """How Edit Domain's "merge" dialog chooses the values to merge."""

    NONE = 0  #: merge nothing
    SELECTED = 1  #: "Group selected values"
    FEWER_THAN = 2  #: "Group values with less than N occurrences"
    PERCENT = 3  #: "Group values with less than p % occurrences"
    ALL_BUT = 4  #: "Group all except N most frequent values"


#: Edit Domain's name for the merged value.
MERGED_NAME = "other"

#: Orange 3.41 names the categories of a numeric column in the column's
#: format (``repr_val``: "2" for a column without decimals); older versions
#: with ``str`` ("2.0").
_FORMATTED_NUMBERS = tuple(int(x) for x in re.findall(r"\d+", short_version)[:2]) >= (3, 41)


def category_names(var: Variable, values: Sequence[Any]) -> tuple[str, ...]:
    """The categories that Edit Domain's "as categorical" gives the
    distinct ``values`` of the numeric or text column ``var``."""
    if var.is_continuous and _FORMATTED_NUMBERS:
        return tuple(var.repr_val(value) for value in values)
    return tuple(str(value) for value in values)


def as_categorical(var: Variable, values: Sequence[Any]) -> DiscreteVariable:
    """Edit Domain's "as categorical" of the numeric or text column ``var``,
    whose rows have the distinct ``values`` (sorted)."""
    if not (var.is_string or var.is_continuous) or var.is_time:
        raise ValueError(f"'{var.name}' isn't a numeric or text column.")
    names = category_names(var, values)
    if var.is_string:
        transform = MappingTransform(var, {name: float(i) for i, name in enumerate(names)})
    else:
        mapping = {value: i for i, value in enumerate(values)}
        transform = MappingTransform(var, mapping, dtype=np.float64, unknown=np.nan)
    new = DiscreteVariable(var.name, values=names, compute_value=transform)
    new.attributes = dict(var.attributes)
    new.sparse = var.sparse
    return new


def infrequent(counts: ValueCounts, merge: Merge, amount: float) -> list[int]:
    """Indices of the values that Edit Domain's "merge" dialog merges in the
    mode ``merge`` (other than SELECTED), with the counts of all rows: as its
    ``Counter``, only values that some row has, the most frequent first and
    those with equal counts in the order they first appear."""
    numbers = [int(n) for n in counts.counts]
    common = sorted(counts.first_seen.tolist(), key=numbers.__getitem__, reverse=True)
    if merge == Merge.ALL_BUT:
        return common[int(amount) :]
    if merge == Merge.FEWER_THAN:
        return [i for i in common if numbers[i] < amount]
    if merge == Merge.PERCENT:
        total = sum(numbers[i] for i in common)
        return [i for i in common if numbers[i] / total * 100 < amount]
    raise ValueError(f"Can't choose values to merge in mode {merge!r}.")


def merge_categories(var: DiscreteVariable, merged: Collection[str], name: str) -> Variable:
    """The categorical column ``var`` with its values ``merged`` renamed to
    ``name``, as Edit Domain maps categories; ``var`` itself if nothing changes."""
    mapping = [(value, name if value in merged else value) for value in var.values]
    if all(old == new for old, new in mapping):
        return var
    values = list(dict.fromkeys(new for _, new in mapping))
    codes = {value: i for i, value in enumerate(values)}
    lookup = np.array([codes[new] for _, new in mapping], dtype=float)
    new_var = DiscreteVariable(var.name, values=values, compute_value=Lookup(var, lookup))
    new_var.attributes.update(var.attributes)
    return new_var


def _replaced(domain: Domain, old: Variable, new: Variable) -> Domain:
    """``domain`` with ``new`` in the place of ``old``."""

    def part(variables: Sequence[Variable]) -> list[Variable]:
        return [new if var is old else var for var in variables]

    return Domain(part(domain.attributes), part(domain.class_vars), part(domain.metas))


class ColumnCategories(Preprocess):
    """Cloud Categories' settings as a recipe: a numeric or text column made
    categorical with the values that all rows have (Edit Domain's "as
    categorical"), and the categories merged by their counts on all rows
    (Edit Domain's "merge"), as Edit Domain does it on the whole table."""

    def __init__(
        self,
        column: str,
        merge: int = Merge.NONE,
        amount: float = 0,
        selected: Sequence[str] = (),
        name: str = MERGED_NAME,
    ):
        self.column = column
        self.merge = Merge(merge)
        #: N or p of the merge mode (``Merge``).
        self.amount = amount
        #: The values to merge in the mode SELECTED.
        self.selected = tuple(selected)
        #: The name of the merged value.
        self.name = name or MERGED_NAME

    def variable(self, var: Variable, counts: ValueCounts) -> Variable:
        """``var`` as the recipe changes it, from the ``counts`` of its values
        on all rows; ``var`` itself when nothing changes."""
        if not var.is_discrete:
            var = as_categorical(var, counts.values)
        if self.merge == Merge.NONE:
            return var
        if self.merge == Merge.SELECTED:
            merged = [value for value in var.values if value in self.selected]
        else:
            merged = [var.values[i] for i in infrequent(counts, self.merge, self.amount)]
        return merge_categories(var, merged, self.name)

    def __call__(self, data: Table) -> Table:
        """``data`` with the column changed as Edit Domain changes it."""
        var = data.domain[self.column]
        new = self.variable(var, value_counts(data, var))
        return data.transform(_replaced(data.domain, var, new))
