"""Cloud Pivot Table's recipes: aggregated values for each pair of a value of one
column (the rows of the pivot table) and a value of another one (its columns).

They give the tables that Orange's Pivot Table gives (adapted from Orange 3.41,
GPL-3.0-or-later: the class ``Pivot`` in ``Orange/widgets/data/owpivot.py``, whose
module needs Qt). Orange picks the rows of each pair and calls a Python function for
them. This sorts the rows by their pair once (:class:`.groups.Groups`) and calls the
functions that Orange uses for all pairs at once, so the numbers are the same to the
last digit.

* :class:`PivotTable` has the pivot table with its totals, as the widget shows it;
* :class:`WithoutTotals`, the step after it, gives the output "Pivot Table";
* :class:`GroupedData` gives the output "Grouped Data", which has a row for each pair
  and the aggregations of all columns.

Two things differ on purpose, for the majority of a categorical column: Orange cuts
off names longer than 32 characters, and mixes values up that are called like the
number of another one ("1.0").
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cached_property, partial
from typing import NamedTuple

import bottleneck as bn
import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, TimeVariable, Variable
from Orange.data.util import get_unique_names, get_unique_names_duplicates
from Orange.preprocess.preprocess import Preprocess
from Orange.statistics.util import nansum, nanunique

from orangecontrib.cloud.protocol.recipes.groups import Groups
from orangecontrib.cloud.protocol.recipes.new_rows import new_row_ids

__all__ = [
    "COLUMN_VALUES",
    "FUNCTIONS",
    "MAX_CELLS",
    "MAX_COLUMN_VALUES",
    "Function",
    "GroupedData",
    "PivotTable",
    "WithoutTotals",
    "possible",
]

#: Most different values in the column whose values are the pivot table's columns.
MAX_COLUMN_VALUES = 99
#: Most cells without the totals. The widget's table takes 2 s to show so many.
MAX_CELLS = 100_000
#: In the attributes of :class:`PivotTable`'s result: which values its columns are, as
#: indices (their names may have been changed, and unused values have no column).
COLUMN_VALUES = "column values"

#: Memory in bytes per row of the table (measured on 1M rows, rounded up): while the
#: values are found, what of it stays, while a column is aggregated, and what finding
#: the most frequent of many different numbers adds to that.
FINDING_BYTES, KEPT_BYTES, WORKING_BYTES, MODE_BYTES = 40, 18, 62, 55
#: Per cell of the pivot table, whose texts are Python objects while it is made, and
#: how many numbers each pair needs besides those in the grouped data.
CELL_BYTES, PAIR_NUMBERS = 200, 12


# --------------------------------------------------------------------------
# The aggregations

MISSING, ZERO = np.array([np.nan]), np.array([0.0])


class _Column(NamedTuple):
    """The values to aggregate; for a table without them, only its rows count."""

    values: np.ndarray | None
    known: np.ndarray | None  #: which aren't missing

    @classmethod
    def of(cls, data: Table, var: Variable | None) -> _Column:
        """A column of ``data``, or no values."""
        if var is None:
            return cls(None, None)
        values = data.get_column(var)
        if var.is_string:  # as Orange counts them
            return cls(values, np.array([str(v) not in ("", "nan") for v in values], dtype=bool))
        return cls(values, ~np.isnan(values))


class _Values:
    """The values of a column, by group."""

    def __init__(self, groups: Groups, column: _Column):
        self.groups = groups
        self.values, self._known = column

    @cached_property
    def known(self) -> Groups:
        """The groups without the rows in which the value is missing."""
        return self.groups if self._known.all() else self.groups.where(self._known)

    def compute(self, function: Callable[..., np.ndarray]) -> np.ndarray:
        """``function(matrix, axis=1)`` of the values that aren't missing."""
        return self.known.compute(self.values, partial(function, axis=1), MISSING)

    def most_frequent(self, groups: Groups) -> np.ndarray:
        """The most frequent value of each of the ``groups``."""
        result = np.repeat(MISSING, len(groups))
        found, rows = groups.rows_at(groups.most_frequent(self.values))
        result[found] = self.values[rows]
        return result


def _sum(v: _Values) -> np.ndarray:
    # With the missing values, as Orange: the last digits depend on their places.
    return v.groups.compute(v.values, partial(nansum, axis=1), ZERO)


class Function(NamedTuple):
    """One of Pivot Table's aggregations."""

    compute: Callable[[_Values], np.ndarray]
    #: The kinds of columns that can have it; ``None``: it needs no column.
    kinds: tuple[type[Variable], ...] | None
    #: What it gives; a time only for a column of times, else a number.
    result: type[Variable] = ContinuousVariable

    def gives_times(self, var: Variable | None) -> bool:
        """Whether its results for the column ``var`` are times."""
        return self.result is TimeVariable and var is not None and var.is_time


NUMBERS = (ContinuousVariable,)  # times are numbers too

#: The aggregations by their names, in the order of Orange's class.
FUNCTIONS = {
    "Count": Function(lambda v: v.groups.sizes, None),
    "Count defined": Function(lambda v: v.known.sizes, (Variable,)),
    "Sum": Function(_sum, NUMBERS),
    "Mean": Function(lambda v: v.compute(bn.nanmean), NUMBERS, TimeVariable),
    "Min": Function(lambda v: v.compute(np.min), NUMBERS, TimeVariable),
    "Max": Function(lambda v: v.compute(np.max), NUMBERS, TimeVariable),
    # A missing value counts as one more value, as in Orange.
    "Mode": Function(lambda v: v.most_frequent(v.groups), NUMBERS, TimeVariable),
    "Median": Function(lambda v: v.compute(np.median), NUMBERS, TimeVariable),
    "Var": Function(lambda v: v.compute(bn.nanvar), NUMBERS),
    "Majority": Function(lambda v: v.most_frequent(v.known), (DiscreteVariable,), DiscreteVariable),
}


def possible(function: str, var: Variable | None) -> bool:
    """Whether ``var`` can have the aggregation, or the rows alone without one."""
    kinds = FUNCTIONS[function].kinds
    return kinds is None or isinstance(var, kinds)


# --------------------------------------------------------------------------
# The pairs


class _Pairs:
    """The values that make the rows and the columns, and which of them each row of
    the table has. A row in which one of the two is missing doesn't count."""

    def __init__(self, data: Table, rows: str, columns: str | None):
        self.data = data
        self.rows, self._row = _found(data, rows)
        if columns is None:  # the same values
            self.columns, self._column = self.rows, self._row
        else:
            self.columns, self._column = _found(data, columns)
        self._out = (self._row < 0) | (self._column < 0)

    def groups(self, by_row: bool, by_column: bool) -> Groups:
        """The table's rows by their pair, by one of the two or, for the total, all."""
        n_groups, numbers = 1, np.zeros(len(self.data), dtype=np.int64)
        if by_row:
            n_groups, numbers = len(self.rows), numbers + self._row
        if by_column:
            n_groups = n_groups * len(self.columns)
            numbers = numbers * len(self.columns) + self._column
        numbers[self._out] = -1
        return Groups.of(numbers, n_groups)


def _found(data: Table, name: str) -> tuple[np.ndarray, np.ndarray]:
    """The values in a column, sorted, and each row's place among them; -1: missing."""
    column = data.get_column(name)
    values = nanunique(column)
    places = np.searchsorted(values, column)
    places[np.isnan(column)] = -1
    return values, places


class _PivotRecipe(Preprocess):
    """What the recipes of a pivot table share: ``rows`` and ``columns`` are the names
    of the columns with the values that make them (no ``columns``: the same as rows),
    ``functions`` the names of the aggregations."""

    #: For the machine's progress messages.
    progress_text = "Aggregating all rows: part {column} of {columns}"

    def __init__(self, rows: str, columns: str | None, functions: Iterable[str]):
        self.rows = rows
        self.columns = None if columns == rows else columns
        chosen = set(functions)
        self.functions = tuple(name for name in FUNCTIONS if name in chosen)
        self._found: _Pairs | None = None

    def _pairs(self, data: Table) -> _Pairs:
        """The values that make the rows and columns; found once for the same table."""
        if self._found is None or self._found.data is not data:
            self._found = _Pairs(data, self.rows, self.columns)
        return self._found

    def prepare_bytes(self, data: Table) -> int:
        """The memory that finding the values needs."""
        return FINDING_BYTES * len(data)

    def _aggregating_bytes(self, data: Table) -> int:
        """The memory that aggregating one column at a time needs."""
        mode = MODE_BYTES * ("Mode" in self.functions)
        return (KEPT_BYTES + WORKING_BYTES + mode) * len(data)


# --------------------------------------------------------------------------
# The pivot table


def _texts(var: Variable, function: str, numbers: np.ndarray) -> np.ndarray:
    """An aggregation's results as Orange shows them next to results of other kinds:
    the names of categories, times, and Python's texts for numbers."""
    known = ~np.isnan(numbers)
    texts = np.full(numbers.shape, None, dtype=object)
    found = numbers[known]
    if FUNCTIONS[function].result is DiscreteVariable:
        texts[known] = np.array(var.values, dtype=object)[found.astype(int)]
    elif FUNCTIONS[function].gives_times(var):
        texts[known] = [var.repr_val(value) for value in found]
    else:
        texts[known] = found.astype(str)
    return texts


def _category_column(name: str, texts: np.ndarray) -> tuple[Variable, np.ndarray]:
    """A column of texts as a categorical one."""
    values = sorted({text for text in texts if text is not None})
    codes = {text: float(i) for i, text in enumerate(values)}
    return DiscreteVariable(name, values), np.array([codes.get(text, np.nan) for text in texts])


def _columns(
    var: Variable | None, numbers: Mapping[str, np.ndarray], names: Sequence[str]
) -> list[tuple[Variable, np.ndarray]]:
    """The columns ``names`` of the pivot table, made from the results of each
    function, whose rows alternate. As in Orange, they are numbers, or times if all
    results are; for categories, and times next to numbers, they are categorical."""
    times = [FUNCTIONS[function].gives_times(var) for function in numbers]
    is_time = var is not None and var.is_time
    if is_time and all(times):
        new = partial(TimeVariable, have_date=var.have_date, have_time=var.have_time)
    elif var is None or (var.is_continuous and not any(times)):
        new = partial(ContinuousVariable, number_of_decimals=1)
    else:
        new = None
        numbers = {function: _texts(var, function, m) for function, m in numbers.items()}
    if not numbers:
        rows = np.empty((0, len(names)))
    else:
        rows = np.stack(list(numbers.values()), axis=1).reshape(-1, len(names))
    if new is None:
        return [_category_column(name, texts) for name, texts in zip(names, rows.T, strict=True)]
    return [(new(name), column) for name, column in zip(names, rows.T, strict=True)]


class PivotTable(_PivotRecipe):
    """The pivot table with its totals: for each value that makes a row, and last for
    all of them, a row for each of the ``functions`` that ``value`` (the name of a
    column, or ``None``) can have. The columns are the value (missing: all), the
    function ("Aggregate"), the values that make the columns and "Total".

    A table with too many values has no rows, and the reason is in ``messages``."""

    def __init__(self, rows: str, columns: str | None, value: str | None, functions: Iterable[str]):
        super().__init__(rows, columns, functions)
        self.value = value
        self.messages: tuple[str, ...] = ()

    def _aggregated(self, domain: Domain) -> tuple[Variable | None, list[str]]:
        var = None if self.value is None else domain[self.value]
        return var, [name for name in self.functions if possible(name, var)]

    def _too_many(self, pairs: _Pairs) -> str:
        """Why the table would be too large to show; empty if it isn't."""
        name = self.rows if self.columns is None else self.columns
        n_columns, n_rows = len(pairs.columns), len(pairs.rows)
        if n_columns > MAX_COLUMN_VALUES:
            return (
                f"'{name}' has {n_columns:,} different values, and a pivot table can have "
                f"at most {MAX_COLUMN_VALUES} columns."
            )
        _, functions = self._aggregated(pairs.data.domain)
        n_cells = n_rows * n_columns * max(1, len(functions))
        if n_cells > MAX_CELLS:
            return (
                f"'{self.rows}' has {n_rows:,} different values, so the pivot table would "
                f"have {n_cells:,} cells. At most {MAX_CELLS:,} can be shown. Cloud Group By "
                "has no such limit."
            )
        return ""

    def result_bytes(self, data: Table) -> int:
        """The memory of aggregating the values, and of the result, which is small."""
        pairs = self._pairs(data)
        if self._too_many(pairs):
            return 0
        n_cells = (len(pairs.rows) + 1) * (len(pairs.columns) + 1) * max(1, len(self.functions))
        return self._aggregating_bytes(data) + CELL_BYTES * n_cells

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        """The pivot table of ``data``; ``progress(i, n)`` is called before each of its
        ``n`` parts (e.g. to cancel)."""
        pairs, self._found = self._pairs(data), None
        too_many = self._too_many(pairs)
        if too_many or not len(pairs.rows) or not len(pairs.columns):
            self.messages = (too_many,) if too_many else ()
            return Table.from_numpy(Domain([data.domain[self.rows].copy()]), np.empty((0, 1)))
        var, functions = self._aggregated(data.domain)
        column = _Column.of(data, var)
        parts = []
        for i, (by_row, by_column) in enumerate(((1, 1), (1, 0), (0, 1), (0, 0))):
            if progress is not None:
                progress(i, 4)
            values = _Values(pairs.groups(by_row, by_column), column)
            shape = len(pairs.rows) if by_row else 1, len(pairs.columns) if by_column else 1
            parts.append([FUNCTIONS[name].compute(values).reshape(shape) for name in functions])
        numbers = {}
        for name, a, b, c, d in zip(functions, *parts, strict=True):
            matrix = np.block([[a, b], [c, d]]).astype(float)
            numbers[name] = np.where(np.isinf(matrix), np.nan, matrix)  # as Orange's tables
        return self._table(pairs, var, numbers)

    def _table(self, pairs: _Pairs, var: Variable | None, numbers: dict[str, np.ndarray]) -> Table:
        """The results, a matrix for each function, as a table."""
        domain, chosen = pairs.data.domain, pairs.columns.astype(int)
        rows, column_values = domain[self.rows], domain[self.columns or self.rows].values
        names = [rows.name, "Aggregate", *(column_values[i] for i in chosen)]
        rows_name, functions_name, *names = get_unique_names_duplicates(names)
        names.append(get_unique_names([rows_name, functions_name, *names], "Total"))
        columns = [
            (
                rows if rows_name == rows.name else rows.copy(name=rows_name),
                np.repeat(np.append(pairs.rows, np.nan), len(numbers)),
            ),
            (
                DiscreteVariable(functions_name, values=list(numbers)),
                np.tile(np.arange(len(numbers), dtype=float), len(pairs.rows) + 1),
            ),
            *_columns(var, numbers, names),
        ]
        variables, arrays = zip(*columns, strict=True)
        X = np.column_stack(arrays)
        attributes = {COLUMN_VALUES: chosen.tolist()}
        ids = new_row_ids(self, pairs.data, len(X))
        return Table.from_numpy(Domain(variables), X, attributes=attributes, ids=ids)


class WithoutTotals(Preprocess):
    """The pivot table of :class:`PivotTable`, which has ``functions`` rows for each
    value, without its totals, and without the texts that only they have."""

    def __init__(self, functions: int):
        self.functions = functions

    def __call__(self, data: Table) -> Table:
        """``data`` without its last rows and its last column."""
        kept = max(0, len(data) - self.functions)
        X = data.X[:kept, :-1].copy()
        variables = list(data.domain.attributes[:-1])
        for i, var in enumerate(variables[2:], start=2):
            if var.is_discrete:
                used = nanunique(X[:, i])
                known = ~np.isnan(X[:, i])
                X[known, i] = np.searchsorted(used, X[known, i])
                variables[i] = DiscreteVariable(
                    var.name, values=[var.values[int(code)] for code in used]
                )
        return Table.from_numpy(Domain(variables), X, ids=data.ids[:kept])


# --------------------------------------------------------------------------
# The grouped data


class GroupedData(_PivotRecipe):
    """A row for each pair of values, also those that no row has, with the
    ``functions`` of all the columns ``values`` that can have them."""

    progress_text = "Aggregating column {column} of {columns}"

    def __init__(
        self,
        rows: str,
        columns: str | None,
        values: Iterable[str],
        functions: Iterable[str],
    ):
        super().__init__(rows, columns, functions)
        self.values = tuple(values)
        self.size_reason = ""

    def _aggregations(self, domain: Domain) -> list[tuple[str | None, list[str]]]:
        """The functions of the rows alone, and of each column, in Orange's order."""
        alone = [name for name in self.functions if possible(name, None)]
        columns = [
            (column, [f for f in self.functions if f not in alone and possible(f, domain[column])])
            for column in self.values
        ]
        return [(None, alone), *columns]

    def domain(self, domain: Domain) -> Domain:
        """The result's domain for data with ``domain``."""
        new = [
            _aggregated_variable(None if column is None else domain[column], function)
            for column, functions in self._aggregations(domain)
            for function in functions
        ]
        names, first = [var.name for var in new], []
        for column in (self.rows, self.columns):
            if column is not None:
                var = domain[column]
                name = get_unique_names(names, var.name)
                names.append(name)
                first.append(var if name == var.name else var.copy(name=name))
        return Domain(first + new)

    def _n_rows(self, pairs: _Pairs) -> int:
        return len(pairs.rows) * (1 if self.columns is None else len(pairs.columns))

    def result_bytes(self, data: Table) -> int:
        """The memory of the result and of aggregating a column."""
        n_rows = self._n_rows(self._pairs(data))
        n_columns = len(self.domain(data.domain).attributes)
        self.size_reason = f"The result has {n_rows:,} rows and {n_columns:,} columns."
        return self._aggregating_bytes(data) + 8 * (n_columns + PAIR_NUMBERS) * n_rows

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        """The grouped data of ``data``; ``progress(i, n)`` is called before each of the
        ``n`` columns (e.g. to cancel)."""
        pairs, self._found = self._pairs(data), None
        domain = self.domain(data.domain)
        X = np.empty((self._n_rows(pairs), len(domain.attributes)))
        filled = iter(X.T)
        if self.columns is None:
            next(filled)[:] = pairs.rows
        else:
            next(filled)[:] = np.repeat(pairs.rows, len(pairs.columns))
            next(filled)[:] = np.tile(pairs.columns, len(pairs.rows))
        groups = pairs.groups(True, self.columns is not None)
        aggregations = self._aggregations(data.domain)
        for i, (column, functions) in enumerate(aggregations):
            if progress is not None:
                progress(i, len(aggregations))
            if functions:
                var = None if column is None else data.domain[column]
                values = _Values(groups, _Column.of(data, var))
                for function in functions:
                    next(filled)[:] = FUNCTIONS[function].compute(values)
        return Table.from_numpy(domain, X, ids=new_row_ids(self, data, len(X)))


def _aggregated_variable(var: Variable | None, function: str) -> Variable:
    """The new column for a function of a column, or of the rows alone."""
    if var is None:
        return ContinuousVariable(f"({function.lower()})")
    name = f"{var.name} ({function.lower()})"
    if FUNCTIONS[function].result is DiscreteVariable:
        return DiscreteVariable(name, values=var.values)
    if FUNCTIONS[function].gives_times(var):
        return TimeVariable(name, have_date=var.have_date, have_time=var.have_time)
    return ContinuousVariable(name)
