"""Cloud Split's recipe, and Orange's Split's columns where Orange's can't be used.

:class:`SplitColumn` splits a text or categorical column by a delimiter into a
column per value found on all rows, as Orange's Split does (adapted from Orange
3.41, GPL-3.0-or-later: ``Orange/widgets/data/owsplit.py``).

The new columns hold Orange's own formulas, so a model trained on them on the
machine works on local data, and the other way round. The classes of these
formulas are in Orange's widget module, which needs Qt, and which older versions
of Orange don't have. So pickles name them
(:data:`~orangecontrib.cloud.protocol.pickles.BY_NAME_CLASSES`), and where they
can't be imported, on the machine and in an older Orange, the classes defined here
take their place. They give the same values, but look at each row once instead of
once for each new column.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from enum import IntEnum
from functools import partial
from typing import Any

import numpy as np
import scipy.sparse as sp
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, Variable
from Orange.data.util import SharedComputeValue, get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.pickles import SUBSTITUTES, class_by_name

__all__ = [
    "MAX_NEW_COLUMNS",
    "CountStrings",
    "DiscreteEncoding",
    "OneHotStrings",
    "OutputType",
    "SplitColumn",
    "SplitColumnCounts",
    "SplitColumnOneHot",
    "split_values",
]

_SPLIT = "Orange.widgets.data.owsplit"

#: More new columns than this are refused: Orange's widgets on the user's
#: computer, which gets the names and formulas of all columns, become very slow.
MAX_NEW_COLUMNS = 5_000
TOO_MANY_COLUMNS = (
    "'{column}' has more than {limit:,} different values when it's split by '{delimiter}', "
    "and each would be a new column. Choose another column or delimiter."
)


class OutputType(IntEnum):
    """The values of the new columns, in the order of Split's options."""

    CATEGORICAL = 0  #: "Categorical (No, Yes)"
    NUMERICAL = 1  #: "Numerical (0, 1)"
    COUNTS = 2  #: "Counts"


def split_values(texts: Iterable[str], delimiter: str, limit: int | None = None) -> list[str]:
    """The different parts of ``texts`` between the delimiters, sorted, without
    spaces around them (Split's ``get_substrings``). It stops once there are
    more than ``limit``."""
    found: set[str] = set()
    for text in set(texts):
        found.update(part.strip() for part in text.split(delimiter))
        if limit is not None and len(found) > limit + 1:  # one may be empty
            break
    return sorted(found - {""})


# --------------------------------------------------------------------------
# Stand-ins for the classes of Orange's widget module


class _WithoutCaches:
    """Pickled without the attributes that Orange's class doesn't have."""

    def __getstate__(self) -> dict[str, Any]:
        return {name: value for name, value in vars(self).items() if not name.startswith("_")}


class _SplitColumnBase(_WithoutCaches):
    """The part of the work that all new columns of a text column share: the
    rows that have each value."""

    _hash: int | None = None

    def __init__(self, data: Table, attr: Variable, delimiter: str):
        self.attr = attr
        self.delimiter = delimiter
        self.new_values = tuple(split_values(data.get_column(attr), delimiter))

    def __call__(self, data: Table) -> dict[str, list[int]]:
        """The rows of ``data`` that have each value, once for each time."""
        rows = defaultdict(list)
        for row, text in enumerate(data.get_column(self.attr)):
            for part in text.split(self.delimiter):
                rows[part.strip()].append(row)
        return dict(rows)

    def __eq__(self, other: object) -> bool:
        return (
            type(self) is type(other)
            and self.attr == other.attr
            and self.delimiter == other.delimiter
            and self.new_values == other.new_values
        )

    def __hash__(self) -> int:
        # Every new column asks for it, for each few thousand rows.
        if self._hash is None:
            self._hash = hash((self.attr, self.delimiter, self.new_values))
        return self._hash


class SplitColumnOneHot(_SplitColumnBase):
    """Stand-in for Split's class of the same name."""

    orange_class = f"{_SPLIT}.SplitColumnOneHot"
    InheritEq = True


class SplitColumnCounts(_SplitColumnBase):
    """Stand-in for Split's class of the same name."""

    orange_class = f"{_SPLIT}.SplitColumnCounts"
    InheritEq = True


class _StringEncodingBase(SharedComputeValue):
    """One new column of a text column: the value ``new_feature``."""

    def __init__(self, fn: _SplitColumnBase, new_feature: str):
        super().__init__(fn)
        self.new_feature = new_feature

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other) and self.new_feature == other.new_feature

    def __hash__(self) -> int:
        return super().__hash__() ^ hash(self.new_feature)


class OneHotStrings(_StringEncodingBase):
    """Stand-in for Split's class of the same name: whether a row has the value."""

    orange_class = f"{_SPLIT}.OneHotStrings"
    InheritEq = True

    def compute(self, data: Table, shared_data: dict[str, list[int]]) -> np.ndarray:
        """1 for the rows that have the value, 0 for the other ones."""
        column = np.zeros(len(data))
        column[shared_data.get(self.new_feature, [])] = 1
        return column


class CountStrings(_StringEncodingBase):
    """Stand-in for Split's class of the same name: how often a row has the value."""

    orange_class = f"{_SPLIT}.CountStrings"
    InheritEq = True

    def compute(self, data: Table, shared_data: dict[str, list[int]]) -> np.ndarray:
        """How many times each row has the value."""
        rows = np.array(shared_data.get(self.new_feature, []), dtype=int)
        return np.bincount(rows, minlength=len(data)).astype(float)


class DiscreteEncoding(_WithoutCaches):
    """Stand-in for Split's class of the same name: one new column of a
    categorical column. As there, spaces around the parts of the categories
    count, so ``b`` isn't found in ``a; b`` split by ``;``."""

    orange_class = f"{_SPLIT}.DiscreteEncoding"
    _by_code: np.ndarray | None = None

    def __init__(self, variable: DiscreteVariable, delimiter: str, onehot: bool, value: str):
        self.variable = variable
        self.delimiter = delimiter
        self.onehot = onehot
        self.value = value

    def __call__(self, data: Table) -> np.ndarray:
        """The new column's values; missing stays missing."""
        if self._by_code is None:
            counts = [text.split(self.delimiter).count(self.value) for text in self.variable.values]
            by_code = np.array([*counts, np.nan])
            self._by_code = np.minimum(by_code, 1) if self.onehot else by_code
        column = data.get_column(self.variable).astype(float)
        return self._by_code[np.where(np.isnan(column), -1, column).astype(int)]

    def __eq__(self, other: object) -> bool:
        return (
            type(self) is type(other)
            and self.variable == other.variable
            and self.value == other.value
            and self.delimiter == other.delimiter
            and self.onehot == other.onehot
        )

    def __hash__(self) -> int:
        return hash((self.variable, self.value, self.delimiter, self.onehot))


for _class in (
    SplitColumnOneHot,
    SplitColumnCounts,
    OneHotStrings,
    CountStrings,
    DiscreteEncoding,
):
    SUBSTITUTES[_class.orange_class] = _class


# --------------------------------------------------------------------------
# The recipe


def _orange_class(name: str) -> Any:
    return class_by_name(f"{_SPLIT}.{name}")


class SplitColumn(Preprocess):
    """The table with a new feature for each value in ``column``, a text or
    categorical column (its name) that has several, separated by ``delimiter``."""

    def __init__(self, column: str, delimiter: str, output: int = OutputType.CATEGORICAL):
        self.column = column
        self.delimiter = delimiter
        self.output = OutputType(output)
        #: Why the result is large, for the machine's message when it doesn't fit.
        self.size_reason = ""

    def _texts(self, data: Table) -> Iterable[str]:
        var = data.domain[self.column]
        return var.values if var.is_discrete else data.get_column(var)

    def result_bytes(self, data: Table) -> int:
        """The memory of the features with a column for each value. Too many
        values are refused."""
        n_new = len(split_values(self._texts(data), self.delimiter, MAX_NEW_COLUMNS))
        if n_new > MAX_NEW_COLUMNS:
            raise RecipeError(
                TOO_MANY_COLUMNS.format(
                    column=self.column, limit=MAX_NEW_COLUMNS, delimiter=self.delimiter
                )
            )
        self.size_reason = f"Splitting '{self.column}' gives {n_new:,} new columns."
        # Orange stores sparse features in full when a third of them or more are new.
        filled = min(len(data.domain.attributes), 2 * n_new) if sp.issparse(data.X) else 0
        return array_bytes(data) + 8 * (n_new + filled + 1) * len(data)

    def _formulas(self, data: Table) -> dict[str, Any]:
        """The new columns' formulas by their values (Split's ``_get_compute_value``)."""
        var, counts = data.domain[self.column], self.output == OutputType.COUNTS
        if var.is_discrete:
            values = split_values(var.values, self.delimiter)
            formula = partial(_orange_class("DiscreteEncoding"), var, self.delimiter, not counts)
        else:
            kinds = ("Counts", "CountStrings") if counts else ("OneHot", "OneHotStrings")
            shared = _orange_class(f"SplitColumn{kinds[0]}")(data, var, self.delimiter)
            values, formula = shared.new_values, partial(_orange_class(kinds[1]), shared)
        return {value: formula(value) for value in values}

    def __call__(self, data: Table) -> Table:
        """``data`` with the new columns."""
        domain, formulas = data.domain, self._formulas(data)
        names = get_unique_names(domain, list(formulas), equal_numbers=False)
        kind: Any = ContinuousVariable
        if self.output == OutputType.CATEGORICAL:
            kind = partial(DiscreteVariable, values=("No", "Yes"))
        new = tuple(
            kind(name, compute_value=formula)
            for name, formula in zip(names, formulas.values(), strict=True)
        )
        return data.transform(Domain(domain.attributes + new, domain.class_vars, domain.metas))
