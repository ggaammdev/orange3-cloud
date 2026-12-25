"""Cloud Venn Diagram's recipes: what the tables have in the selected regions.

An *item* is what the tables are compared by, and each table is a set of items:

* rows (:class:`VennRows`): the rows' IDs, their values, or the texts in a column
  (:class:`Matching`). :func:`match_rows` numbers the items of all tables together,
  for the counts in the diagram (the ``overlaps`` job) and for the outputs, so that a
  selected region has exactly the items that were counted;
* columns (:class:`VennColumns`): the features' names, for tables with the same rows.

A region of the diagram is a number with a bit for each table: region 5 has the items
of the first and the third table that the others don't have.

The results are those of Orange's Venn Diagram (adapted from Orange 3.41,
GPL-3.0-or-later: ``Orange/widgets/visualize/owvenndiagram.py``, whose module needs Qt
and looks every row up in Python lists, sets and dicts). A column that several tables
have comes once if its values are the same wherever they share an item, and otherwise
once for each table, with the table's number in its name. What differs on purpose is in
"Cloud Venn Diagram" in ``docs/dev.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from enum import Enum, IntEnum
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from Orange.data import Domain, Table, Variable
from Orange.data.util import get_unique_names_duplicates

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.recipes.new_rows import FIRST_ID, new_row_ids
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe
from orangecontrib.cloud.protocol.recipes.selection import as_text, with_columns

__all__ = [
    "MAX_TABLES",
    "OTHER_ROWS",
    "RENAMED",
    "Matched",
    "Matching",
    "Output",
    "RowsBy",
    "VennColumns",
    "VennRows",
    "column_regions",
    "match_rows",
    "matching_bytes",
    "tables_in",
]

MAX_TABLES = 5
#: Orange's error for tables whose columns can't be compared.
OTHER_ROWS = "Data sets do not contain the same instances."
#: In ``messages``, before the names of the columns that got other names.
RENAMED = "renamed: "

#: The parts of a table, in the order in which Orange names their columns.
PARTS = ("attributes", "metas", "class_vars")

#: Memory in bytes per row of all tables: while the items are numbered, and besides that,
#: for each table and once, while it is found out which rows and columns the result has.
MATCHING_BYTES = {"identity": 85, "equality": 110, "column": 100}
PLACE_BYTES, PLANNING_BYTES = 8, 20
#: Per row of the result, while its rows get their IDs from their values.
CONTENT_BYTES = 60


class RowsBy(str, Enum):
    """When a row of one table is the same as a row of another one."""

    IDENTITY = "identity"  #: they come from the same row of the same loaded table
    EQUALITY = "equality"  #: they have the same values in all columns
    COLUMN = "column"  #: they have the same text in a column


class Matching(NamedTuple):
    """How rows are matched."""

    by: RowsBy
    column: str | None = None  #: the name of the text column, for :attr:`RowsBy.COLUMN`


class Output(IntEnum):
    """The outputs of Orange's widget."""

    SELECTED = 0  #: what is in the selected regions
    ANNOTATED = 1  #: everything, and what is selected


class Matched(NamedTuple):
    """The items of some tables, numbered from 0."""

    items: list[np.ndarray]  #: for each table, the item of each row
    #: For each item, the region that it is in. 0 for what is no item: that of the rows
    #: without a text in the column.
    regions: np.ndarray
    #: For each item, its ID or text. By equality, items are only numbered.
    keys: np.ndarray | None

    def counts(self) -> np.ndarray:
        """The number of items in each region (of 0: none)."""
        counts = np.bincount(self.regions, minlength=2 ** len(self.items))
        counts[0] = 0
        return counts

    def rows(self) -> list[int]:
        """The rows of each table that have an item."""
        return [int(np.count_nonzero(self.regions[items])) for items in self.items]


def tables_in(regions: Iterable[int]) -> list[int]:
    """The places of the tables that any of the ``regions`` lies in."""
    united = 0
    for region in regions:
        united |= region
    return [i for i in range(MAX_TABLES) if united >> i & 1]


def column_regions(domains: Sequence[Domain]) -> dict[str, int]:
    """The region of each feature's name, for tables with ``domains``."""
    regions: dict[str, int] = {}
    for i, domain in enumerate(domains):
        for var in domain.attributes:
            regions[var.name] = regions.get(var.name, 0) | 1 << i
    return regions


# --------------------------------------------------------------------------
# Matching the rows


def matching_bytes(n_rows: int, matching: Matching) -> int:
    """The memory that :func:`match_rows` needs for tables with ``n_rows`` rows together."""
    return MATCHING_BYTES[RowsBy(matching.by).value] * n_rows


def _numbered_texts(column: np.ndarray, check: Callable[[], None]) -> tuple[np.ndarray, np.ndarray]:
    """The number of each text of a column, and the different texts. "" is a missing one."""
    numbers, found = pd.factorize(column, use_na_sentinel=False)
    check()
    texts = np.array([as_text(value) for value in found], dtype=object)
    check()
    if any(text is not value for text, value in zip(texts, found, strict=True)):
        # Missing ones of several kinds, or what a formula gave: numbers that aren't text.
        again, texts = pd.factorize(texts)
        numbers = again[numbers]
    return numbers, texts


def _codes_for(var: Variable, values: Sequence[str]) -> np.ndarray | None:
    """Where the values of the categorical ``var`` are in ``values``; ``None`` if they have
    the same places there, because one list begins with the other."""
    both = min(len(values), len(var.values))
    if tuple(values[:both]) == tuple(var.values[:both]):
        return None
    places = {value: i for i, value in enumerate(values)}
    return np.array([places[value] for value in var.values], dtype=float)


def _recoded(column: np.ndarray, codes: np.ndarray | None) -> np.ndarray:
    """A categorical column with other ``codes`` for its values (:func:`_codes_for`)."""
    if codes is None:
        return column
    column = column.astype(float)
    known = ~np.isnan(column)
    column[known] = codes[column[known].astype(int)]
    return column


def _all_values(variables: Iterable[Variable]) -> tuple[str, ...]:
    """The values that categorical ``variables`` have: the first one's, then further ones."""
    return tuple(dict.fromkeys(value for var in variables for value in var.values))


def _equal_rows(tables: Sequence[Table], check: Callable[[], None]) -> np.ndarray:
    """A number for each row of all tables, the same for rows with equal values: in the
    order in which they appear. A missing value equals another one."""
    first = tables[0].domain
    variables = [(*table.domain.variables, *table.domain.metas) for table in tables]
    if any(list(own) != list(variables[0]) for own in variables[1:]):
        raise RecipeError("Rows can be matched by equality only if the tables have equal columns.")
    readers = [_Reader(table) for table in tables]
    groups = np.zeros(sum(map(len, tables)), dtype=np.int64)
    for place, var in enumerate((*first.variables, *first.metas)):
        check()
        same = [own[place] for own in variables]
        columns = [reader.numbers(v) for reader, v in zip(readers, same, strict=True)]
        if var.is_discrete:
            values = _all_values(same)
            codes = (_codes_for(v, values) for v in same)
            columns = [_recoded(c, code) for c, code in zip(columns, codes, strict=True)]
        column = np.concatenate(columns)
        if var.is_string:
            numbers = _numbered_texts(column, check)[0]
        else:
            numbers = pd.factorize(column, use_na_sentinel=True)[0] + 1  # 0: missing
        # Fewer than n_rows**2 pairs, and numbered anew after each column.
        groups = pd.factorize(groups * (int(numbers.max(initial=0)) + 1) + numbers)[0]
    return groups


def _texts(table: Table, name: str | None) -> np.ndarray:
    if name not in table.domain or not table.domain[name].is_string:
        raise RecipeError(f"The tables have no text column '{name}' to match their rows by.")
    return table.get_column(name)


def match_rows(
    tables: Sequence[Table], matching: Matching, check: Callable[[], None] = lambda: None
) -> Matched:
    """The items that the rows of the ``tables`` are. ``check`` is called every moment, and
    may raise an exception to stop."""
    keys, missing = None, None
    if matching.by == RowsBy.IDENTITY:
        numbers, keys = pd.factorize(np.concatenate([table.ids for table in tables]))
    elif matching.by == RowsBy.EQUALITY:
        numbers = _equal_rows(tables, check)
    else:
        column = np.concatenate([_texts(table, matching.column) for table in tables])
        numbers, keys = _numbered_texts(column, check)
        missing = np.flatnonzero(keys == "")
    items = np.split(numbers, np.cumsum([len(table) for table in tables])[:-1])
    regions = np.zeros(int(numbers.max(initial=-1)) + 1, dtype=np.uint8)
    for i, own in enumerate(items):
        regions[own] |= 1 << i
    if missing is not None:
        regions[missing] = 0
    return Matched(items, regions, keys)


# --------------------------------------------------------------------------
# The columns of the result


class _Reader:
    """Reads columns of a table."""

    def __init__(self, table: Table):
        self.table = table
        self._by_column: Any = None  # sparse features, for reading one after the other

    def raw(self, var: Variable) -> np.ndarray:
        """The column as it is stored: numbers of a table's metas can be Python objects."""
        domain = self.table.domain
        index = domain.index(var)
        if index < 0:
            return self.table.metas[:, -1 - index]
        if index >= len(domain.attributes):
            Y = self.table.Y
            return Y if Y.ndim == 1 else Y[:, index - len(domain.attributes)]
        if not sp.issparse(self.table.X):
            return self.table.X[:, index]
        if self._by_column is None:
            self._by_column = self.table.X.tocsc()
        return self._by_column[:, [index]].toarray().ravel()

    def numbers(self, var: Variable) -> np.ndarray:
        """The column, as floats unless it is a text column."""
        column = self.raw(var)
        return column.astype(float) if var.is_primitive() and column.dtype == object else column


class _Source(NamedTuple):
    """A column of one of the tables."""

    variable: Variable
    table: int


class _Column(NamedTuple):
    """A column of the result."""

    part: str
    variable: Variable
    sources: tuple[_Source, ...]


class _Plan(NamedTuple):
    """The result, before it is made."""

    data: Table  #: the table that it is for
    n_rows: int
    #: For each table that gives rows, its row in each row of the result; -1: none.
    places: dict[int, np.ndarray]
    columns: list[_Column]
    ids: np.ndarray | None  #: the rows' IDs; ``None``: they are new rows
    selected: np.ndarray | None = None  #: for a column that says which rows are selected


def _same_values(left: np.ndarray, right: np.ndarray, var: Variable) -> bool:
    """Whether two parts of columns have the same values, with missing ones in the same
    places."""
    same = left == right
    if same.all():
        return True
    left, right = left[~same], right[~same]
    if var.is_primitive():
        return bool(np.isnan(left).all() and np.isnan(right).all())
    return not any(as_text(value) for value in (*left, *right))


class _Join(TablesRecipe):
    """Rows of the tables next to each other: what both recipes share."""

    widget = "Cloud Venn Diagram"
    new_columns = True

    def __init__(self, others: Iterable[OtherTable], output: int, regions: Iterable[int]):
        super().__init__("Data", others)
        self.output = Output(output)
        #: The selected ones.
        self.regions = tuple(sorted(regions))
        #: :data:`RENAMED` with the names of the columns that got other ones.
        self.messages: tuple[str, ...] = ()
        #: How large the result is, for the machine's message when it doesn't fit.
        self.size_reason = ""
        self._plan: _Plan | None = None

    def _planned(self, tables: Sequence[Table]) -> _Plan:
        """The result for the ``tables``. Override."""
        raise NotImplementedError

    def _plan_for(self, data: Table) -> _Plan:
        """The result for ``data``, once: finding it out takes most of the time."""
        if self._plan is None or self._plan.data is not data:
            self.messages = ()
            self._plan = self._planned((data, *self.tables))
        return self._plan

    # ------------------------------------------------------------------
    # The columns

    def _sources(
        self, tables: Sequence[Table], used: Iterable[int], keep: Callable[[Variable], bool]
    ) -> list[tuple[str, list[_Source]]]:
        """The different columns of the ``used`` tables, each with its part and all tables
        that have it, in the order in which they come. ``keep``: which features to take."""
        found = []
        for part in PARTS:
            columns: dict[Variable, list[_Source]] = {}
            for i in used:
                for var in getattr(tables[i].domain, part):
                    if part != "attributes" or keep(var):
                        columns.setdefault(var, []).append(_Source(var, i))
            found += [(part, sources) for sources in columns.values()]
        return found

    def _merged(
        self, readers: Sequence[_Reader], sources: Sequence[_Source], places: dict[int, np.ndarray]
    ) -> Variable | None:
        """One column for all ``sources``, or ``None`` if their values differ in a row that
        several of them have."""
        first = sources[0].variable
        if len(sources) == 1:
            return first
        if first.is_discrete:
            # Numbers mean the same values only if one list of them begins with the other.
            longest = max((source.variable for source in sources), key=lambda v: len(v.values))
            if any(_codes_for(s.variable, longest.values) is not None for s in sources):
                return None
        values, seen = None, None
        for var, i in sources:
            rows = places[i]
            here = rows >= 0
            column = readers[i].numbers(var)[rows[here]]
            if values is None:
                values = np.full(len(rows), "" if var.is_string else np.nan, dtype=column.dtype)
                seen = np.zeros(len(rows), dtype=bool)
            both = seen[here]
            if not _same_values(values[here][both], column[both], var):
                return None
            values[here] = column
            seen |= here
        if first.is_discrete and np.nanmax(values, initial=-1) >= len(first.values):
            return longest
        return first

    def _named(self, columns: Iterable[_Column]) -> list[_Column]:
        """The columns with different names. Notes the ones that change."""
        columns = list(columns)
        names = get_unique_names_duplicates([column.variable.name for column in columns])
        renamed = {}
        for i, (column, name) in enumerate(zip(columns, names, strict=True)):
            before = column.sources[0].variable.name
            if name != before:
                renamed[before] = True
            if name != column.variable.name:
                columns[i] = column._replace(variable=column.variable.copy(name=name))
        if renamed:
            self.messages = (RENAMED + ", ".join(renamed),)
        return columns

    def _side_by_side(
        self,
        tables: Sequence[Table],
        places: dict[int, np.ndarray],
        keep: Callable[[Variable], bool] = lambda _: True,
        equal: bool = False,
    ) -> list[_Column]:
        """The columns of the tables that give rows. ``equal``: the values are the same."""
        readers = [_Reader(table) for table in tables]
        columns = []
        for part, sources in self._sources(tables, places, keep):
            variable = _united(sources) if equal else self._merged(readers, sources, places)
            if variable is not None:
                columns.append(_Column(part, variable.copy(), tuple(sources)))
                continue
            for source in sources:
                name = f"{source.variable.name} ({source.table + 1})"
                columns.append(_Column(part, source.variable.copy(name=name), (source,)))
        return self._named(columns)

    # ------------------------------------------------------------------
    # Memory

    def prepare_bytes(self, data: Table) -> int:
        """The memory for finding out which rows and columns the result has."""
        tables = (data, *self.tables)
        n_rows = sum(map(len, tables))
        planning = (PLANNING_BYTES + PLACE_BYTES * len(tables)) * n_rows
        return self._matching_bytes(n_rows) + planning + _sparse_bytes(tables)

    def _matching_bytes(self, n_rows: int) -> int:
        """That for matching the rows. Override."""
        raise NotImplementedError

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, whose size is known once it is planned, and of what
        is made on the way."""
        plan = self._plan_for(data)
        tables = (data, *self.tables)
        parts = [column.part for column in plan.columns]
        # With the rows' IDs, and a target's second copy.
        cells = len(parts) + 1 + (plan.selected is not None) + (parts.count("class_vars") <= 1)
        # Numbers from meta columns stored as numbers become Python's, of 24 bytes each.
        boxed = {i for i, table in enumerate(tables) if table.metas.dtype != object}
        cells += 3 * sum(
            c.part == "metas"
            and c.variable.is_primitive()
            and any(s.table in boxed for s in c.sources)
            for c in plan.columns
        )
        self.size_reason = f"The result has {plan.n_rows:,} rows and {len(plan.columns):,} columns."
        # A mask of the infinite values or what a column needs on its way, and the places.
        per_row = 8 * cells + max(parts.count("attributes"), 20) + 8 * len(plan.places)
        return plan.n_rows * per_row + _sparse_bytes(tables)

    # ------------------------------------------------------------------
    # Making the result

    def __call__(self, data: Table) -> Table:
        """The table with what is selected, or with everything."""
        plan = self._plan_for(data)
        self._plan = None
        tables = (data, *self.tables)
        readers = [_Reader(table) for table in tables]
        parts: dict[str, list[Variable]] = {part: [] for part in PARTS}
        for column in plan.columns:
            if column.part == "attributes":
                column.variable.sparse = False  # they come from several tables, as numbers
            parts[column.part].append(column.variable)
        domain = Domain(parts["attributes"], parts["class_vars"], parts["metas"])
        if plan.selected is not None:
            domain = with_columns(domain, [("Selected", ("No", "Yes"))])
        arrays = {
            part: np.empty(
                (plan.n_rows, len(getattr(domain, part))),
                dtype=object if part == "metas" else float,
            )
            for part in PARTS
        }
        filled = dict.fromkeys(PARTS, 0)
        for column in plan.columns:
            _fill(arrays[column.part][:, filled[column.part]], column, readers, plan.places)
            filled[column.part] += 1
        if plan.selected is not None:
            part = "metas" if len(domain.metas) > filled["metas"] else "class_vars"
            # Two Python numbers for all rows, and not one for each.
            codes = np.array([0.0, 1.0], dtype=arrays[part].dtype)
            arrays[part][:, -1] = codes[plan.selected.astype(int)]
        ids = plan.ids
        if ids is None:
            ids = self._new_ids(data, plan, arrays)
        result = Table.from_numpy(
            domain,
            arrays["attributes"],
            arrays["class_vars"],
            arrays["metas"],
            attributes=dict(data.attributes),
            ids=ids,
        )
        result.name = data.name
        return result

    def _new_ids(self, data: Table, plan: _Plan, arrays: dict[str, np.ndarray]) -> np.ndarray:
        """IDs for the rows of a result that aren't rows of the tables any more."""
        return new_row_ids(self, data, plan.n_rows)


def _sparse_bytes(tables: Iterable[Table]) -> int:
    """The memory for reading the sparse features among the ``tables`` column by column."""
    return sum(12 * table.X.nnz for table in tables if sp.issparse(table.X))


def _united(sources: Sequence[_Source]) -> Variable:
    """The first of the ``sources``, a categorical one with the values of all of them."""
    first = sources[0].variable
    if not first.is_discrete:
        return first
    values = _all_values(source.variable for source in sources)
    if len(values) == len(first.values):
        return first
    united = first.copy()
    for value in values[len(first.values) :]:
        united.add_value(value)
    return united


def _fill(
    target: np.ndarray, column: _Column, readers: Sequence[_Reader], places: dict[int, np.ndarray]
) -> None:
    """Put the values of a ``column`` of the result into ``target``."""
    var = column.variable
    target[:] = "" if var.is_string else np.nan
    left = np.ones(len(target), dtype=bool)  # without a value yet
    for own, i in column.sources:
        here = left & (places[i] >= 0)
        values = readers[i].raw(own)[places[i][here]]
        if var.is_discrete:
            values = _recoded(values, _codes_for(own, var.values))
        target[here] = values
        left &= ~here


def _content_ids(plan: _Plan, arrays: dict[str, np.ndarray]) -> np.ndarray:
    """IDs made from the rows' values, as in Orange's widget: rows with equal values have
    the same one in every table that a Venn diagram makes."""
    hashed = np.zeros(plan.n_rows, dtype=np.uint64)
    places = dict.fromkeys(PARTS, 0)
    for part, var, _ in plan.columns:
        column = arrays[part][:, places[part]]
        places[part] += 1
        if var.is_string:
            texts = np.array([as_text(value) for value in column], dtype=object)
            numbers = pd.util.hash_array(texts, categorize=False)  # takes less memory
        elif var.is_discrete:
            names = pd.util.hash_array(np.array([*var.values, ""], dtype=object))
            column = column.astype(float)
            numbers = names[np.where(np.isnan(column), -1, column).astype(int)]
        else:
            column = column.astype(float) + 0.0  # -0 is 0
            numbers = pd.util.hash_array(np.where(np.isnan(column), np.nan, column))
        hashed = hashed * np.uint64(1_000_003) + numbers
    return (hashed % np.uint64(FIRST_ID)).astype(np.int64) + FIRST_ID


class VennRows(_Join):
    """A row for each item in the selected regions, or for each item and the column
    "Selected", with the columns of all tables that the regions lie in.

    Of several rows of a table with the same item, the first one counts, and of those
    with the same ID the last one. With ``duplicates`` (Orange's "Output duplicates"),
    the selected items have all their rows, table after table."""

    def __init__(
        self,
        others: Iterable[OtherTable],
        output: int,
        regions: Iterable[int],
        matching: Matching,
        duplicates: bool = False,
    ):
        super().__init__(others, output, regions)
        self.by = RowsBy(matching.by).value
        self.column = matching.column
        self.duplicates = duplicates

    @property
    def matching(self) -> Matching:
        """How the rows are matched."""
        return Matching(RowsBy(self.by), self.column)

    def _matching_bytes(self, n_rows: int) -> int:
        return matching_bytes(n_rows, self.matching)

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, and of what is made on the way."""
        needed = super().result_bytes(data)
        if self.by == RowsBy.EQUALITY:
            needed += CONTENT_BYTES * self._plan_for(data).n_rows
        return needed

    def _planned(self, tables: Sequence[Table]) -> _Plan:
        matched = match_rows(tables, self.matching)
        selected = np.isin(matched.regions, self.regions)
        if self.output == Output.SELECTED:
            items, used = np.flatnonzero(selected), tables_in(self.regions)
        else:
            items, used = np.arange(len(selected)), list(range(len(tables)))
        if matched.keys is not None:  # as Orange: by the ID or the text
            items = items[_order(matched.keys[items])]
        if self.duplicates and self.output == Output.SELECTED:
            return self._all_rows(tables, matched, items, used)
        places = {}
        for i in used:
            own = matched.items[i]
            rows = np.arange(len(own))
            if self.by != RowsBy.IDENTITY:
                rows = rows[::-1]  # the last one that is put there stays
            row_of = np.full(len(selected), -1, dtype=np.int64)
            row_of[own[rows]] = rows
            places[i] = row_of[items]
        columns = self._side_by_side(tables, places, equal=self.by == RowsBy.EQUALITY)
        ids = matched.keys[items] if self.by == RowsBy.IDENTITY else None
        marked = selected[items] if self.output == Output.ANNOTATED else None
        return _Plan(tables[0], len(items), places, columns, ids, marked)

    def _all_rows(
        self, tables: Sequence[Table], matched: Matched, items: np.ndarray, used: list[int]
    ) -> _Plan:
        """All rows with the selected ``items``. Their columns are in the order of the names."""
        rank = np.full(len(matched.regions), -1, dtype=np.int64)
        rank[items] = np.arange(len(items))
        ranks = {i: rank[matched.items[i]] for i in used}
        rows = {i: np.flatnonzero(ranks[i] >= 0) for i in used}
        order = np.argsort(np.concatenate([ranks[i][rows[i]] for i in used]), kind="stable")
        table = np.repeat(used, [len(rows[i]) for i in used])[order]
        row = np.concatenate([rows[i] for i in used])[order]
        places = {i: np.where(table == i, row, -1) for i in used}
        found = self._sources(tables, used, lambda _: True)
        columns = [
            _Column(part, _united(sources).copy(), tuple(sources))
            for name in PARTS
            for part, sources in sorted(
                (f for f in found if f[0] == name), key=lambda f: f[1][0].variable.name
            )
        ]
        ids = np.concatenate([tables[i].ids[rows[i]] for i in used])[order]
        return _Plan(tables[0], len(order), places, self._named(columns), ids)

    def _new_ids(self, data: Table, plan: _Plan, arrays: dict[str, np.ndarray]) -> np.ndarray:
        if self.by == RowsBy.EQUALITY:
            return _content_ids(plan, arrays)
        return super()._new_ids(data, plan, arrays)


def _order(keys: np.ndarray) -> np.ndarray:
    """The places of the ``keys``, sorted."""
    if keys.dtype != object:
        return np.argsort(keys, kind="stable")
    listed = keys.tolist()
    return np.array(sorted(range(len(listed)), key=listed.__getitem__), dtype=np.int64)


class VennColumns(_Join):
    """The features in the selected regions, or all of them, with a label "Selected", and
    the targets and metas of the tables that the regions lie in. All tables have the same
    rows; the result has them in the order of the first of these tables."""

    def _matching_bytes(self, n_rows: int) -> int:
        return matching_bytes(n_rows, Matching(RowsBy.IDENTITY))

    def _planned(self, tables: Sequence[Table]) -> _Plan:
        regions = column_regions([table.domain for table in tables])
        names = {name for name, region in regions.items() if region in self.regions}
        used, keep = list(range(len(tables))), None
        if self.output == Output.SELECTED:
            used, keep = tables_in(self.regions), names
        base = tables[used[0]].ids
        # Those that give no columns have to have the same rows too.
        all_places = {i: _places_of(base, table.ids) for i, table in enumerate(tables)}
        places = {i: all_places[i] for i in used}
        columns = self._side_by_side(tables, places, lambda v: keep is None or v.name in keep)
        if self.output == Output.ANNOTATED and names:
            for part, var, sources in columns:
                if part == "attributes":
                    var.attributes["Selected"] = sources[0].variable.name in names
        return _Plan(tables[0], len(base), places, columns, None)


def _places_of(base: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Where the rows with the IDs ``base`` are among those with ``ids``."""
    if np.array_equal(base, ids):
        return np.arange(len(base))
    order = np.argsort(ids, kind="stable")
    if not np.array_equal(np.unique(base), np.unique(ids)):
        raise RecipeError(OTHER_ROWS)
    return order[np.searchsorted(ids[order], base, side="right") - 1]
