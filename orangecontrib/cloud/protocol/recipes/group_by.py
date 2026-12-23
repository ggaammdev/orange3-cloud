"""Cloud Group By's recipe: a row for each group of rows, with aggregated values.

:class:`GroupBy` gives the table that Orange's Group by gives (adapted from Orange
3.41, GPL-3.0-or-later: ``Orange/widgets/data/owgroupby.py``, whose module needs
Qt, and ``Orange/data/aggregate.py``). Orange computes most aggregations with a
Python function for each group. This computes them for all groups at once
(:class:`.groups.Groups`), with the functions of pandas that Orange uses, so the
values are the same to the last digit.

A few things differ on purpose:

* Orange cuts off the decimals of the values in a column that shows none (such as
  one of whole numbers whose missing values were replaced by their mean), so its
  aggregations are wrong. Here they are computed from the values.
* When all times of a result are of the day on which it is computed, Orange gives
  them without their date. A result here can't depend on the day: the machine may
  have to compute it again.
* An aggregated column has no formula. In Orange, "x - Median" keeps the one of
  ``x``, with which a model would compute ``x`` in its place.
* A new column whose name one of the group columns has already gets a number, where
  Orange stops with an error, as it does for features in a sparse table.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cached_property, partial
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
    Variable,
    table_to_frame,
)
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.recipes.groups import Groups

__all__ = ["AGGREGATIONS", "Aggregation", "GroupBy", "default_aggregations"]

EPOCH, SECOND = pd.Timestamp("1970-01-01"), pd.Timedelta("1s")

#: Memory in bytes per row of the table (measured on 1M rows, rounded up): while the
#: groups are found, with what each group column adds, and what of it stays.
GROUPING_BYTES, KEY_BYTES, GROUPS_BYTES, KEPT_KEY_BYTES = 65, 40, 25, 8
#: Per row and per group, while a column is aggregated.
ROW_BYTES, GROUP_BYTES = 65, 95
#: What finding the most frequent values, making texts of numbers and times, and
#: Orange's conversion of times add to it; the texts only per row.
MODE_BYTES, TEXTS_BYTES, TIME_BYTES = 45, 80, 45
#: A number of a meta column, and a text without its characters, as Python objects.
NUMBER_BYTES, TEXT_BYTES = 24, 60
#: The most characters of a number and of a time as texts, with a space.
NUMBER_LENGTH, TIME_LENGTH = 25, 27


# --------------------------------------------------------------------------
# A column's values, by group


def _as_series(data: Table, var: Variable) -> pd.Series:
    """The column with the type that Orange computes with (``table_to_frame``)."""
    column = data.get_column(var)
    if var.is_string:
        return pd.Series(column, dtype=object)
    if var.is_time:
        # Without the missing times, on which some versions of pandas fail.
        defined = np.flatnonzero(np.isfinite(column))
        times = data.transform(Domain([var])).to_dense()[defined]
        try:
            series = table_to_frame(times)[var.name]
        except (ValueError, OverflowError) as exc:
            raise RecipeError(f"The times in '{var.name}' can't be aggregated: {exc}") from exc
        return series.set_axis(defined).reindex(np.arange(len(data)))
    if var.is_discrete:
        codes = np.where(np.isnan(column), -1, column).astype(int)
        return pd.Series(pd.Categorical.from_codes(codes, categories=var.values, ordered=True))
    if var.number_of_decimals == 0 and np.isfinite(column).all():
        whole = column.astype(int)
        if np.array_equal(whole, column):
            return pd.Series(whole)
    return pd.Series(column)


class _Grouping(NamedTuple):
    """The groups of a table's rows."""

    data: Table
    keys: pd.DataFrame  #: the group columns
    numbers: pd.Series  #: the group of each row, missing for a row in none
    groups: Groups


class _Values:
    """The values of one column, by group."""

    def __init__(self, grouping: _Grouping, var: Variable):
        self.series = _as_series(grouping.data, var)
        self.numbers, self.groups = grouping.numbers, grouping.groups

    @cached_property
    def grouped(self) -> Any:
        """pandas' groups, for its own functions. They get the rows in the table's
        order, as from Orange: the last digits of a mean depend on it."""
        return self.series.groupby(self.numbers)

    @cached_property
    def defined(self) -> Groups:
        """The groups without the rows in which the value is missing."""
        return self.groups.where(self.series.notna().to_numpy())

    def at(self, groups: Groups, places: np.ndarray) -> pd.Series:
        """The value in one row of each of the ``groups``, by its place in the
        group; missing for a group without rows."""
        found = np.flatnonzero(groups.sizes)
        rows = groups.rows[groups.starts[found] + places[found]]
        values = self.series.iloc[rows].set_axis(found)
        return values if len(found) == len(groups) else values.reindex(np.arange(len(groups)))


# --------------------------------------------------------------------------
# The aggregations


#: The result for a group without values.
MISSING = np.array([np.nan])


def _frame(matrix: np.ndarray) -> pd.DataFrame:
    """A column for each row of the matrix: pandas then reads each of them as it
    reads the values of one group."""
    return pd.DataFrame(matrix.T, copy=False)


def _quantile(values: _Values, q: float) -> np.ndarray:
    array = values.series.to_numpy()
    missing = np.array(["NaT"], dtype=array.dtype) if array.dtype.kind == "M" else MISSING
    return values.defined.compute(array, lambda m: _frame(m).quantile(q).to_numpy(), missing)


def _std(values: _Values) -> np.ndarray:
    array = values.series.to_numpy()
    if array.dtype.kind == "M":
        return values.groups.compute(
            array, lambda m: (_frame(m).std() / SECOND).to_numpy(), MISSING
        )
    # As numbers with decimals: for whole ones, pandas gives other last digits here.
    return values.groups.compute(array.astype(float), lambda m: _frame(m).std().to_numpy(), MISSING)


def _var(values: _Values) -> np.ndarray:
    series = values.series
    if series.dtype.kind == "M":
        series = (series - EPOCH) / SECOND
    array = series.to_numpy(dtype=float)
    return values.groups.compute(array, lambda m: _frame(m).var().to_numpy(), MISSING)


def _span(values: _Values) -> pd.Series:
    span = values.grouped.max() - values.grouped.min()
    return span / SECOND if span.dtype.kind == "m" else span


def _mode(values: _Values) -> pd.Series:
    """The most frequent value of each group, the smallest one of several."""
    groups, series = values.defined, values.series
    array = series.cat.codes.to_numpy() if series.dtype == "category" else series.to_numpy()
    array, numbers = array[groups.rows], groups.numbers
    by_value = np.lexsort((array, numbers))
    array = array[by_value]
    # Runs of rows of a group with the same value, the longest of each group first.
    first = np.ones(len(array), dtype=bool)
    first[1:] = (array[1:] != array[:-1]) | (numbers[1:] != numbers[:-1])
    runs = np.flatnonzero(first)
    lengths = np.diff(np.append(runs, len(array)))
    by_length = np.lexsort((-lengths, numbers[runs]))
    _, longest = np.unique(numbers[runs][by_length], return_index=True)
    places = np.zeros(len(groups), dtype=np.int64)
    found = np.flatnonzero(groups.sizes)
    places[found] = by_value[runs[by_length[longest]]] - groups.starts[found]
    return values.at(groups, places)


def _text(value: Any) -> str:
    """A text as Orange stores it: ``""`` for a missing one."""
    return "" if value is None or value != value else str(value)


def _texts(series: pd.Series) -> np.ndarray:
    """What ``str`` gives for each value; ``""`` for a missing one."""
    if series.dtype == "category":
        texts, codes = [str(value) for value in series.cat.categories], series.cat.codes
    elif series.dtype == object:
        return np.array([_text(value) for value in series], dtype=object)
    else:
        codes, uniques = pd.factorize(series.to_numpy().view(np.int64))
        uniques = pd.Series(uniques.view(series.dtype))
        texts = [_text(value) for value in uniques]
    return np.array([*texts, ""], dtype=object)[codes]


def _joined_bytes(data: Table, var: Variable, n_groups: int) -> int:
    """The memory of the texts that :func:`_concatenate` gives, at most: a value
    that is in the column many times is many times in the texts."""
    column = data.get_column(var)
    if var.is_string:
        texts = [value for value in column if isinstance(value, str)]
        characters = sum(map(len, texts)) + len(texts)
        width = 1 if all(map(str.isascii, texts)) else 4
    elif var.is_discrete:
        counts = np.bincount(column[~np.isnan(column)].astype(int), minlength=len(var.values))
        characters = int(counts @ np.array([len(value) + 1 for value in var.values], dtype=int))
        width = 1 if all(map(str.isascii, var.values)) else 4
    else:
        characters = (TIME_LENGTH if var.is_time else NUMBER_LENGTH) * len(column)
        width = 1
    return TEXT_BYTES * n_groups + width * characters


def _concatenate(values: _Values) -> np.ndarray:
    texts = _texts(values.series)
    groups = values.groups.where(texts != "")
    parts = texts[groups.rows].tolist()
    ends = groups.starts + groups.sizes
    places = zip(groups.starts.tolist(), ends.tolist(), strict=True)
    return np.array([" ".join(parts[start:end]) for start, end in places], dtype=object)


def _first(values: _Values) -> pd.Series:
    return values.at(values.defined, np.zeros(len(values.defined), dtype=np.int64))


def _last(values: _Values) -> pd.Series:
    return values.at(values.defined, values.defined.sizes - 1)


def _random(values: _Values) -> pd.Series:
    """The value that Orange's ``sample(1, random_state=0)`` takes, also a missing
    one: the same one each time, and the same row in all groups of a size."""
    sizes, which = np.unique(values.groups.sizes, return_inverse=True)
    places = [np.random.RandomState(0).choice(size, 1, replace=False)[0] for size in sizes]
    return values.at(values.groups, np.array(places, dtype=np.int64)[which])


NUMBERS = frozenset({ContinuousVariable, TimeVariable})
PRIMITIVE = NUMBERS | {DiscreteVariable}
ANY = PRIMITIVE | {StringVariable}


class Aggregation(NamedTuple):
    """One of Group by's aggregations."""

    function: Callable[[_Values], Any]
    types: frozenset[type[Variable]]  #: the columns that can have it
    #: The kind of the new column, True for a copy of the original one, or False
    #: for a new one of the same kind.
    result: type[Variable] | bool


#: The aggregations by their names, in the order of Orange's widget.
AGGREGATIONS = {
    "Mean": Aggregation(lambda v: v.grouped.mean(), NUMBERS, False),
    "Median": Aggregation(lambda v: v.grouped.median(), NUMBERS, True),
    "Q1": Aggregation(partial(_quantile, q=0.25), NUMBERS, True),
    "Q3": Aggregation(partial(_quantile, q=0.75), NUMBERS, True),
    "Min. value": Aggregation(lambda v: v.grouped.min(), NUMBERS, True),
    "Max. value": Aggregation(lambda v: v.grouped.max(), NUMBERS, True),
    "Mode": Aggregation(_mode, PRIMITIVE, True),
    "Standard deviation": Aggregation(_std, NUMBERS, ContinuousVariable),
    "Variance": Aggregation(_var, NUMBERS, ContinuousVariable),
    "Sum": Aggregation(lambda v: v.grouped.sum(), frozenset({ContinuousVariable}), True),
    "Concatenate": Aggregation(_concatenate, ANY, StringVariable),
    "Span": Aggregation(_span, NUMBERS, ContinuousVariable),
    "First value": Aggregation(_first, ANY, True),
    "Last value": Aggregation(_last, ANY, True),
    "Random value": Aggregation(_random, ANY, True),
    "Count defined": Aggregation(lambda v: v.defined.sizes, ANY, ContinuousVariable),
    "Count": Aggregation(lambda v: v.groups.sizes, ANY, ContinuousVariable),
    "Proportion defined": Aggregation(
        lambda v: v.defined.sizes / v.groups.sizes, ANY, ContinuousVariable
    ),
}


def default_aggregations(var: Variable) -> list[str]:
    """What the widget starts with for a column: the first aggregation that it can have."""
    return [next(name for name, a in AGGREGATIONS.items() if type(var) in a.types)]


# --------------------------------------------------------------------------
# The result


def _new_variable(var: Variable, name: str, result: type[Variable] | bool) -> Variable:
    if result is True:
        new = var.copy(compute_value=None, name=name)
        new.sparse = False
        return new
    return (type(var) if result is False else result)(name)


def _as_column(values: Any, var: Variable) -> np.ndarray:
    """An aggregation's results as Orange stores them. As in Orange, a time column
    shows times only if there are any besides midnight, and infinity is missing."""
    if var.is_string:
        return np.array([_text(value) for value in values], dtype=object)
    values = pd.Series(values)
    if var.is_time:
        defined = values.dropna()
        var.have_date, var.have_time = 1, int((defined.dt.floor("D") != defined).any())
        values = (values - EPOCH) / SECOND
    elif var.is_discrete:
        values = values.cat.codes.where(values.notna())
    column = values.to_numpy(dtype=float, copy=True)
    column[np.isinf(column)] = np.nan
    return column


class GroupBy(Preprocess):
    """A row for each group of rows with the same values in the columns ``by``, with
    the ``aggregations`` of other columns: names of :data:`AGGREGATIONS` by the
    columns' names. Rows with a missing value in ``by`` are in no group."""

    #: For the machine's progress messages, one for each column.
    progress_text = "Aggregating column {column} of {columns}"

    def __init__(self, by: Sequence[str], aggregations: Mapping[str, Iterable[str]]):
        self.by = tuple(by)
        self.aggregations = {
            column: tuple(name for name in AGGREGATIONS if name in set(names))
            for column, names in aggregations.items()
        }
        #: How large the result is, for the machine's message when it doesn't fit.
        self.size_reason = ""
        self._found: _Grouping | None = None

    def _grouping(self, data: Table) -> _Grouping:
        """The groups, in the order of their values; found once for the same table."""
        if self._found is not None and self._found.data is data:
            return self._found
        keys = pd.DataFrame({name: _as_series(data, data.domain[name]) for name in self.by})
        numbers = keys.groupby(list(self.by), observed=True).ngroup()
        of_rows = numbers.fillna(-1).to_numpy(dtype=np.int64)
        groups = Groups.of(of_rows, int(of_rows.max(initial=-1)) + 1)
        self._found = _Grouping(data, keys, numbers, groups)
        return self._found

    def prepare_bytes(self, data: Table) -> int:
        """The memory that finding the groups needs."""
        return (GROUPING_BYTES + KEY_BYTES * len(self.by)) * len(data)

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, whose rows are known once the groups are found,
        and of computing its columns one after the other."""
        n_rows, n_groups = len(data), len(self._grouping(data).groups)
        texts = working = 0
        for column, names in self.aggregations.items():
            var = data.domain[column]
            extra = MODE_BYTES * ("Mode" in names) + TIME_BYTES * var.is_time
            needed = (ROW_BYTES + extra) * n_rows + (GROUP_BYTES + extra) * n_groups
            if "Concatenate" in names:
                needed += TEXTS_BYTES * var.is_continuous * n_rows
                texts += _joined_bytes(data, var, n_groups)
            working = max(working, needed)
        n_columns = sum(map(len, self.aggregations.values())) + len(self.by)
        self.size_reason = f"The result has {n_groups:,} rows and {n_columns:,} columns"
        self.size_reason += f", with {texts / 1e9:.1f} GB of texts." if texts >= 1e8 else "."
        kept = (GROUPS_BYTES + KEPT_KEY_BYTES * len(self.by)) * n_rows
        result = (8 * (n_columns + 1) + n_columns + NUMBER_BYTES * len(self.by)) * n_groups
        return kept + working + result + texts

    def _new_variables(self, domain: Domain) -> list[Variable]:
        new = []
        for column, names in self.aggregations.items():
            for name in names:
                new_name = get_unique_names(list(self.by), f"{column} - {name}")
                new.append(_new_variable(domain[column], new_name, AGGREGATIONS[name].result))
        return new

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        """The groups of ``data``; ``progress(i, n)`` is called before each of the
        ``n`` columns (e.g. to cancel)."""
        grouping = self._grouping(data)
        self._found = None
        _, keys, _, groups = grouping
        new = self._new_variables(data.domain)
        texts = [var for var in new if var.is_string]
        numbers = [var for var in new if not var.is_string]
        by = [data.domain[name].copy() for name in self.by]
        X = np.empty((len(groups), len(numbers)))
        metas = np.empty((len(groups), len(texts) + len(by)), dtype=object)
        # Each aggregation fills the next column of its part of the table.
        variables, features, others = iter(new), iter(X.T), iter(metas.T)
        for i, (column, names) in enumerate(self.aggregations.items()):
            if progress is not None:
                progress(i, len(self.aggregations))
            values = _Values(grouping, data.domain[column]) if names else None
            for name in names:
                var = next(variables)
                result = AGGREGATIONS[name].function(values)
                next(others if var.is_string else features)[:] = _as_column(result, var)
        first = groups.rows[groups.starts]
        for var in by:
            next(others)[:] = _as_column(keys[var.name].iloc[first], var)
        domain = Domain(numbers, None, texts + by)
        # The IDs of the groups' first rows, so that the result has the same ones
        # when it is computed again.
        result = Table.from_numpy(domain, X, None, metas, ids=data.ids[first])
        result.name = data.name
        return result
