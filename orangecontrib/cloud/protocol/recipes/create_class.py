"""Cloud Create Class's recipe: Create Class's rules, kept as it keeps them on all rows.

:class:`CreateClass` makes Create Class's class column. The functions with
which the widget does this are repeated here (adapted from Orange 3.41,
GPL-3.0-or-later: ``Orange/widgets/data/owcreateclass.py``). Create Class's
own classes (``ValueFromStringSubstring``, ``ValueFromDiscreteSubstring``)
come from Orange where its widget module can be imported, and from the
machine's stand-ins otherwise
(:func:`~orangecontrib.cloud.protocol.pickles.class_by_name`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import count
from typing import Any

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.pickles import class_by_name
from orangecontrib.cloud.protocol.recipes.value_counts import ValueCounts, value_counts

__all__ = ["CreateClass", "Rule", "class_labels"]

_CREATE_CLASS = "Orange.widgets.data.owcreateclass"

#: A rule of Create Class: the class's name (empty: C1, C2, ...) and the
#: substring (empty: every row that no rule above matched).
Rule = tuple[str, str]


def class_labels(rules: Sequence[Rule]) -> list[str]:
    """Create Class's class names for ``rules``: the given names, and C1,
    C2, ... for empty ones, after the largest C<n> given."""
    numbers = [int(m.group(1)) for label, _ in rules if (m := re.match(r"C(\d+)", label))]
    following = count(max(numbers, default=0) + 1)
    return [label or f"C{next(following)}" for label, _ in rules]


def _unique_in_order(names: Sequence[str]) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """The distinct names in the order they appear, and each name's index
    among them (Create Class's ``unique_in_order_mapping``)."""
    unique = list(dict.fromkeys(names))
    return tuple(str(name) for name in unique), tuple(unique.index(name) for name in names)


class CreateClass(Preprocess):
    """Create Class's settings as a recipe: a class column from substrings
    of a text or categorical column's values. Create Class keeps its rules
    until the rows it sees are all matched; this keeps them as Create Class
    does when it sees all rows."""

    def __init__(
        self,
        column: str,
        class_name: str,
        rules: Sequence[Rule],
        *,
        case_sensitive: bool = False,
        match_beginning: bool = False,
        regular_expressions: bool = False,
    ):
        self.column = column
        self.class_name = class_name
        self.rules: tuple[Rule, ...] = tuple((str(name), str(text)) for name, text in rules)
        self.case_sensitive = case_sensitive
        self.match_beginning = match_beginning
        self.regular_expressions = regular_expressions

    def _matches(self, strings: np.ndarray, pattern: str) -> np.ndarray:
        """Which ``strings`` match ``pattern``, as Create Class counts them."""
        if self.regular_expressions:
            compiled = re.compile(pattern, 0 if self.case_sensitive else re.IGNORECASE)
            return np.array([bool(compiled.search(s)) for s in strings], dtype=bool)
        if not self.case_sensitive:
            pattern = pattern.lower()
        found = np.char.find(strings, pattern.strip())
        return found == 0 if self.match_beginning else found != -1

    def match_counts(self, values: Sequence[Any], weights: Sequence[int]) -> list[tuple[int, int]]:
        """Create Class's counts for each rule, until no rows are left: the
        rows it matches that no rule above matched, and all rows it matches.
        ``values`` are the column's distinct texts or its categories, and
        ``weights`` their numbers of rows."""
        strings = np.array([str(value) for value in values], dtype=str)
        if not (self.case_sensitive or self.regular_expressions):
            strings = np.char.lower(strings)
        weights = np.asarray(weights, dtype=int)
        remaining = weights.copy()
        counts = []
        for _, pattern in self.rules:
            found = self._matches(strings, pattern)
            counts.append((int(remaining[found].sum()), int(weights[found].sum())))
            remaining[found] = 0
            if not remaining.any():
                break
        return counts

    def variable(self, var: Variable, counts: ValueCounts) -> DiscreteVariable:
        """The class column made from ``var``, from the ``counts`` of its
        values on all rows, as Create Class makes it."""
        if not (var.is_string or var.is_discrete):
            raise ValueError(f"'{var.name}' isn't a text or categorical column.")
        kept = len(self.match_counts(counts.values, counts.counts))
        patterns = tuple(pattern for _, pattern in self.rules[:kept])
        names, map_values = _unique_in_order(class_labels(self.rules)[:kept])
        kind = "ValueFromStringSubstring" if var.is_string else "ValueFromDiscreteSubstring"
        compute_value = class_by_name(f"{_CREATE_CLASS}.{kind}")(
            var,
            patterns,
            self.case_sensitive,
            self.match_beginning and not self.regular_expressions,
            map_values,
            self.regular_expressions,
        )
        return DiscreteVariable(self.class_name, names, compute_value=compute_value)

    def __call__(self, data: Table) -> Table:
        """``data`` with the new class column; the old class columns become metas."""
        domain = data.domain
        var = domain[self.column]
        new_class = self.variable(var, value_counts(data, var))
        new = Domain(domain.attributes, new_class, domain.metas + domain.class_vars)
        return data.transform(new)
