"""Cloud Merge Data's recipe: the columns of two cloud tables side by side.

:class:`MergeData` gives the table that Orange's Merge Data gives (adapted from
Orange 3.41, GPL-3.0-or-later: ``Orange/widgets/data/owmergedata.py``, whose
module needs Qt). Orange looks the rows up in Python dicts of their values. This
numbers the values of both tables together instead (:func:`.unique.row_groups`):
rows with the same number match, and a row with a missing value has a number of
its own. Which rows match, and so how many the result has, is known before
anything of the result is made, and so is the memory that it needs.

One thing differs on purpose. With several conditions, Orange puts the values of
a row into one array, which can turn the numbers of one table into text and not
those of the other one. Then rows that match in every condition aren't found (a
categorical column with a text column, and a numeric pair), nor are 0 and -0 the
same number. Here each condition compares values of its own kind.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence
from enum import IntEnum
from itertools import chain
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from Orange.data import Domain, Table, Variable
from Orange.data.util import get_unique_names_duplicates

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe
from orangecontrib.cloud.protocol.recipes.unique import row_groups

__all__ = ["PROBLEMS", "MergeData", "Merging", "RowKey"]

#: Memory in bytes per row of both tables while their rows are matched.
MATCHING_BYTES = 110
#: Cells of the result made at a time, so that the working copies stay small.
PART_CELLS = 5_000_000


class Merging(IntEnum):
    """Which rows the result has, in the order of Orange's options."""

    LEFT = 0  #: "Append columns from Extra data": those of the data
    INNER = 1  #: "Find matching pairs of rows"
    OUTER = 2  #: "Concatenate tables": those of both, matching ones once


class RowKey(IntEnum):
    """What a condition can compare instead of a column."""

    INDEX = 0  #: the row's position in its table
    INSTANCE = 1  #: the row's ID, which tables made from one loaded table share


#: A condition: what to compare in the data and in the extra data, each a
#: column's name or a :class:`RowKey`.
Pair = tuple[Any, Any]

#: Orange's messages about values that several rows have, by their names there.
#: A :class:`RecipeError` or the result's ``messages`` have them.
PROBLEMS = {
    "nonunique_left": (
        "Some combinations of values in Data appear in multiple rows."
        "\nEvery combination may appear at most once."
    ),
    "nonunique_right": (
        "Some combinations of values in Extra Data appear in multiple rows."
        "\nEvery combination may appear at most once."
    ),
    "nonunique_left_matched": (
        "Some combinations of values in Data appear in multiple rows."
        "\nEvery matched combination may appear at most once."
    ),
    "nonunique_right_matched": (
        "Some combinations of values in Extra Data appear in multiple rows."
        "\nEvery matched combination may appear at most once."
    ),
    "unused_left": "Some (unused) combinations of values in Data appear in multiple rows.",
    "unused_right": "Some (unused) combinations of values in Extra Data appear in multiple rows.",
}


class _Rows(NamedTuple):
    """The rows of the result."""

    left: np.ndarray  #: rows of the data
    right: np.ndarray  #: the row of the extra data next to each; -1: none
    below: np.ndarray  #: rows of the extra data below them


class _Plan(NamedTuple):
    """The result, before it is made."""

    data: Table  #: the table that it is for
    rows: _Rows
    extra: Domain  #: the columns that come from the extra data
    domain: Domain  #: the result's columns


# --------------------------------------------------------------------------
# Matching the rows


def _codes(column: np.ndarray, var: Variable, codes: dict[str, int]) -> np.ndarray:
    """A number for each value of a text or categorical column from ``codes``
    (text -> number), which gets the new ones; missing stays missing."""
    if var.is_discrete:
        by_value = np.array([codes.setdefault(v, len(codes)) for v in var.values] + [np.nan])
        return by_value[np.where(np.isnan(column), -1, column).astype(int)]
    numbers = (codes.setdefault(v, len(codes)) if v and v == v else np.nan for v in column)
    return np.fromiter(numbers, dtype=float, count=len(column))


def _values(data: Table, extra: Table, pair: Pair) -> np.ndarray:
    """What the condition ``pair`` compares, as numbers: for the rows of
    ``data``, then for those of ``extra``. Equal ones match, missing ones don't."""
    if pair[0] is RowKey.INDEX:
        return np.concatenate([np.arange(len(data)), np.arange(len(extra))])
    if pair[0] is RowKey.INSTANCE:
        return np.concatenate([data.ids, extra.ids])
    variables = [table.domain[name] for table, name in zip((data, extra), pair, strict=True)]
    columns = [table.get_column(v) for table, v in zip((data, extra), variables, strict=True)]
    if not variables[0].is_continuous:
        codes: dict[str, int] = {}
        columns = [_codes(c, var, codes) for c, var in zip(columns, variables, strict=True)]
    return np.concatenate(columns)


def _problems(merging: Merging, in_left: np.ndarray, in_right: np.ndarray) -> list[str]:
    """The names of the :data:`PROBLEMS`, for the number of rows in each group of
    rows with the same values in the data and in the extra data."""
    problems = []
    for side, here, there in (("left", in_left, in_right), ("right", in_right, in_left)):
        several = here > 1
        if not several.any() or (side == "left" and merging == Merging.LEFT):
            continue
        if merging == Merging.OUTER:
            problems.append(f"nonunique_{side}")
        elif (there[several] > 0).any():
            problems.append(f"nonunique_{side}_matched")
        else:
            problems.append(f"unused_{side}")
    return problems


def _same_values(left: np.ndarray, right: np.ndarray, var: Variable) -> bool:
    """Whether the matching rows have the same values of ``var`` in both tables."""
    if not var.is_primitive():
        return bool(np.all(left == right))
    left, right = left.astype(float), right.astype(float)
    known, known_right = np.isfinite(left), np.isfinite(right)
    return np.array_equal(known, known_right) and np.array_equal(left[known], right[known])


# --------------------------------------------------------------------------
# Making the result


def _merged_domain(left: Domain, right: Domain) -> tuple[Domain, list[str]]:
    """The columns of both, those with the same name renamed, and these names."""
    parts = [
        left.attributes + right.attributes,
        left.class_vars + right.class_vars,
        left.metas + right.metas,
    ]
    names = [var.name for var in chain(*parts)]
    new_names, renamed = get_unique_names_duplicates(names, return_duplicated=True)
    new_name = iter(new_names)
    parts = [
        [
            var if var.name == name else var.copy(name=name)
            for var, name in zip(part, new_name, strict=False)
        ]
        for part in parts
    ]
    return Domain(*parts), renamed


def _columns(array: Any) -> Any:
    """A table's array with its rows and columns, also that of a single target."""
    return array.reshape(-1, 1) if array.ndim == 1 else array


class _Beside(NamedTuple):
    """Columns of the extra data."""

    array: Any
    places: list[int]  #: the columns' indices in the array
    missing: np.ndarray  #: their values next to a row that no row matches


def _joined(left: Any, right: _Beside, rows: _Rows, below: Any) -> Any:
    """The columns of ``left`` and ``right`` side by side, and the rows ``below``."""
    if any(sp.issparse(array) for array in (left, right.array, below)):
        beside = sp.csr_matrix(right.array[:, right.places])
        # The row -1 is the one with the missing values.
        beside = sp.vstack([beside, sp.csr_matrix(right.missing[np.newaxis])], "csr")
        matched = sp.hstack([sp.csr_matrix(left)[rows.left], beside[rows.right]], "csr")
        return sp.vstack([matched, sp.csr_matrix(below)], "csr") if len(rows.below) else matched
    n_rows, width = len(rows.left), left.shape[1]
    # A table without text can have its metas as numbers: they don't take the other's text.
    kind = np.result_type(left.dtype, right.array.dtype) if right.places else left.dtype
    joined = np.empty((n_rows + len(rows.below), width + len(right.places)), dtype=kind)
    step = max(1, PART_CELLS // max(1, joined.shape[1]))
    for start in range(0, n_rows, step):
        part = slice(start, min(start + step, n_rows))
        joined[part, :width] = left[rows.left[part]]
        found = rows.right[part]
        beside = right.array[np.ix_(found, right.places)]
        beside[found < 0] = right.missing
        joined[part, width:] = beside
    if len(rows.below):
        joined[n_rows:] = below
    return joined


def _sparse_bytes(left: Any, right: Any, rows: _Rows, n_right: int) -> int:
    """The memory of :func:`_joined` for sparse arrays, about: the values with their
    places, and the missing ones where rows have no match, in up to four copies."""

    def per_row(array: Any) -> float:
        return (array.nnz if sp.issparse(array) else array.size) / max(1, array.shape[0])

    cells = len(rows.left) * per_row(left) + len(rows.below) * left.shape[1]
    cells += (len(rows.left) + len(rows.below)) * per_row(right)
    cells += np.count_nonzero(rows.right < 0) * n_right
    return int(4 * 12 * cells)


class MergeData(TablesRecipe):
    """The rows of the data with the columns of ``extra`` next to them, where all
    conditions in ``pairs`` hold, as Orange's Merge Data gives them."""

    widget = "Cloud Merge Data"

    def __init__(self, extra: OtherTable, merging: int, pairs: Iterable[Pair]):
        super().__init__("Data", [extra])
        self.merging = Merging(merging)
        self.pairs = tuple(tuple(pair) for pair in pairs)
        #: Names of :data:`PROBLEMS`, and "renamed: " with the columns' names.
        self.messages: tuple[str, ...] = ()
        #: How large the result is, for the machine's message when it doesn't fit.
        self.size_reason = ""
        self._plan: _Plan | None = None

    def with_pairs(self, pairs: Iterable[Pair]) -> MergeData:
        """The same recipe with other conditions."""
        recipe = copy.copy(self)
        recipe.pairs = tuple(tuple(pair) for pair in pairs)
        return recipe

    # ------------------------------------------------------------------
    # Which rows and columns the result has

    def _matched(self, data: Table, extra: Table) -> _Rows:
        """The rows of the result; ``RecipeError`` if several rows match one."""
        nothing = np.empty(0, dtype=np.int64)
        if not len(data) or not len(extra):
            return _Rows(nothing, nothing, nothing)
        n_left, n_rows = len(data), len(data) + len(extra)
        groups = row_groups((_values(data, extra, pair) for pair in self.pairs), n_rows)
        left, right = groups[:n_left], groups[n_left:]
        in_left, in_right = (np.bincount(g, minlength=groups.max() + 1) for g in (left, right))
        problems = _problems(self.merging, in_left, in_right)
        if any(problem.startswith("nonunique") for problem in problems):
            raise RecipeError("\n".join(PROBLEMS[problem] for problem in problems))
        self.messages = tuple(problems)
        row_of = np.full(len(in_left), -1, dtype=np.int64)
        row_of[right] = np.arange(len(extra))
        beside = row_of[left]
        if self.merging == Merging.INNER:
            found = np.flatnonzero(beside >= 0)
            return _Rows(found, beside[found], nothing)
        below = np.flatnonzero(in_left[right] == 0) if self.merging == Merging.OUTER else nothing
        return _Rows(np.arange(n_left), beside, below)

    def _extra_columns(self, data: Table, extra: Table, rows: _Rows) -> Domain:
        """The columns of ``extra`` that the result gets: not those that were
        compared, nor those that the data has too, with the same values."""
        domain = extra.domain
        if len(rows.below):
            return domain
        compared: Sequence[Variable] = ()
        if self.merging != Merging.OUTER:
            compared = [domain[right] for _, right in self.pairs if isinstance(right, str)]
        found = rows.right >= 0
        left, right = rows.left[found], rows.right[found]

        def needed(var: Variable) -> bool:
            if var in compared:
                return False
            return var not in data.domain or not _same_values(
                data.get_column(var)[left], extra.get_column(var)[right], var
            )

        parts = (domain.attributes, domain.class_vars, domain.metas)
        return Domain(*[[var for var in part if needed(var)] for part in parts])

    def _planned(self, data: Table) -> _Plan:
        """The result for ``data``, once: matching the rows takes most of the time."""
        if self._plan is None or self._plan.data is not data:
            self.messages = ()
            (extra,) = self.tables
            rows = self._matched(data, extra)
            columns = self._extra_columns(data, extra, rows)
            domain, renamed = _merged_domain(data.domain, columns)
            if renamed:
                self.messages += (f"renamed: {', '.join(renamed)}",)
            self._plan = _Plan(data, rows, columns, domain)
        return self._plan

    # ------------------------------------------------------------------
    # Memory

    def prepare_bytes(self, data: Table) -> int:
        """The memory that matching the rows needs."""
        return MATCHING_BYTES * (len(data) + sum(len(table) for table in self.tables))

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, whose size is known once the rows are
        matched, and of what is made on the way."""
        _, rows, extra, domain = self._planned(data)
        n_rows, n_columns = len(rows.left) + len(rows.below), len(domain.variables + domain.metas)
        self.size_reason = f"The merged table has {n_rows:,} rows and {n_columns:,} columns."
        sparse, X = 0, self.tables[0].X
        if sp.issparse(data.X) or sp.issparse(X):
            sparse = _sparse_bytes(data.X, X, rows, len(extra.attributes))
            n_columns -= len(domain.attributes)
        # With the rows' IDs and a target's second copy; then a part's copy or, once
        # that is gone, a mask of the infinite values.
        cells = n_rows * (n_columns + 1 + (len(domain.class_vars) == 1))
        cells += max(min(n_rows * n_columns, PART_CELLS), n_rows * n_columns / 8)
        # Rows of the extra data are taken and then get the result's columns, where
        # numbers in meta columns become Python's, of 24 bytes each.
        numbers = sum(var.is_primitive() for var in domain.metas)
        cells += len(rows.below) * (len(extra.variables + extra.metas) + n_columns + 3 * numbers)
        return int(cells * 8) + sparse

    # ------------------------------------------------------------------

    def _below(self, rows: _Rows, columns: Domain, domain: Domain, left: Domain) -> Table | None:
        """The rows of the extra data that match none, with the result's columns:
        their own by their old names, and those of the data that they have too,
        unless these got a new name."""
        if not len(rows.below):
            return None
        parts = []
        for part in ("attributes", "class_vars", "metas"):
            of_data = getattr(domain, part)[: len(getattr(left, part))]
            parts.append(of_data + getattr(columns, part))
        return self.tables[0][rows.below].transform(Domain(*parts))

    def __call__(self, data: Table) -> Table:
        """``data`` merged with the extra table."""
        _, rows, columns, domain = self._planned(data)
        self._plan = None
        (extra,) = self.tables
        below = self._below(rows, columns, domain, data.domain)
        arrays = []
        for name, part in (("X", "attributes"), ("Y", "class_vars"), ("metas", "metas")):
            variables = getattr(columns, part)
            places = [getattr(extra.domain, part).index(var) for var in variables]
            kind = object if name == "metas" else float
            missing = np.array([var.Unknown for var in variables], dtype=kind)
            beside = _Beside(_columns(getattr(extra, name)), places, missing)
            last = None if below is None else _columns(getattr(below, name))
            arrays.append(_joined(_columns(getattr(data, name)), beside, rows, last))
        ids = np.concatenate([data.ids[rows.left], extra.ids[rows.below]])
        result = Table.from_numpy(domain, *arrays, attributes=dict(data.attributes), ids=ids)
        result.name = data.name
        return result
