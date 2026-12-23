"""The recipes of Cloud Melt and Cloud Transpose: the same values in a table of
another shape.

:class:`Melt` makes a row of each value ("wide to long"), as Orange's Melt does
(adapted from Orange 3.41, GPL-3.0-or-later: ``Orange/widgets/data/owmelt.py``,
whose module needs Qt). It goes through the table a part at a time, so it needs
little memory besides the result's.

:class:`Transpose` turns rows into columns with Orange's own ``Table.transpose``,
which keeps the old columns in the table's ``attributes`` (``"old_domain"``), so
that a transposed table can be turned back.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from itertools import count
from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    Value,
    Variable,
)
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.recipes.new_rows import new_row_ids

__all__ = [
    "DUPLICATE_NAMES",
    "MAX_TRANSPOSED_ROWS",
    "Melt",
    "Transpose",
    "different_names",
    "is_defined",
]


def is_defined(column: np.ndarray) -> np.ndarray:
    """Which values of a column aren't missing, for Melt: infinity is, as in Orange."""
    return column != "" if column.dtype == object else np.isfinite(column)


# --------------------------------------------------------------------------
# Melt

#: The name of the first column when the rows are numbered.
ROW_NAME = "row"
#: Values melted at a time.
CELLS_AT_ONCE = 500_000
#: Memory in bytes (measured, rounded up): per row of the result, per value melted
#: at a time, and per text that names a row (as a category of the first column).
ROW_BYTES, CELL_BYTES, TEXT_ID_BYTES = 34, 60, 120


class _Cells(NamedTuple):
    """Values of the table: the row and the melted column of each."""

    rows: np.ndarray
    items: np.ndarray
    values: np.ndarray
    kept: np.ndarray  #: whether each goes into the result


class Melt(Preprocess):
    """A row for each value in the features: what names its row, the column that it is
    from ("item"), and the value, as the target.

    ``identifier`` is a text or categorical column with a different value in each
    row; without one, the rows are numbered. Rows without an identifier and missing
    values are left out, with ``exclude_zeros`` also zeros in numeric columns, and
    with ``only_numeric`` the categorical columns.
    """

    progress_text = "Melting: {column:,} of {columns:,} rows"
    new_columns = True

    def __init__(
        self,
        identifier: str | None = None,
        *,
        item_name: str = "item",
        value_name: str = "value",
        only_numeric: bool = True,
        exclude_zeros: bool = False,
    ):
        self.identifier = identifier
        self.item_name = item_name
        self.value_name = value_name
        self.only_numeric = only_numeric
        self.exclude_zeros = exclude_zeros
        #: Why the result is large, for the machine's message when it doesn't fit.
        self.size_reason = ""

    def columns(self, domain: Domain) -> list[int]:
        """Where the features to melt are."""
        return [
            i
            for i, var in enumerate(domain.attributes)
            if var.name != self.identifier and (var.is_continuous or not self.only_numeric)
        ]

    def _identifiers(self, data: Table) -> tuple[Variable, np.ndarray]:
        """The first column of the result, and its value for each row of ``data``."""
        if self.identifier is None:
            return ContinuousVariable(ROW_NAME), np.arange(len(data), dtype=float)
        var = data.domain[self.identifier]
        column = data.get_column(var)
        if not var.is_string:
            return var, column
        defined = is_defined(column)
        numbers = np.where(defined, np.cumsum(defined) - 1.0, np.nan)
        return DiscreteVariable(var.name, values=tuple(column[defined])), numbers

    def _parts(self, data: Table) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The row, column among the melted ones, and value of all their values, in
        the order of the result, a part at a time."""
        columns = self.columns(data.domain)
        if sp.issparse(data.X):
            items = np.full(len(data.domain.attributes), -1)
            items[columns] = np.arange(len(columns))
            cells = data.X.tocoo()
            melted = items[cells.col] >= 0
            yield cells.row[melted], items[cells.col[melted]], cells.data[melted]
            return
        rows_at_once = max(1, CELLS_AT_ONCE // max(1, len(columns)))
        for start in range(0, len(data), rows_at_once):
            values = data.X[start : start + rows_at_once, columns]
            rows = np.arange(start, start + len(values))
            yield (
                np.repeat(rows, len(columns)),
                np.tile(np.arange(len(columns)), len(values)),
                values.ravel(),
            )

    def _cells(self, data: Table, has_identifier: np.ndarray) -> Iterator[_Cells]:
        """:meth:`_parts`, with what goes into the result."""
        attributes = data.domain.attributes
        categorical = np.array([attributes[i].is_discrete for i in self.columns(data.domain)])
        for rows, items, values in self._parts(data):
            kept = is_defined(values) & has_identifier[rows]
            if self.exclude_zeros:  # of a categorical column, 0 is the first value
                kept &= (values != 0) | categorical[items]
            yield _Cells(rows, items, values, kept)

    def _n_rows(self, data: Table, has_identifier: np.ndarray) -> int:
        cells = self._cells(data, has_identifier)
        return sum(int(np.count_nonzero(part.kept)) for part in cells)

    def result_bytes(self, data: Table) -> int:
        """The memory of the result, whose rows are counted first, and of a part."""
        has_identifier, n_texts = np.ones(len(data), dtype=bool), 0
        if self.identifier is not None:
            column = data.get_column(self.identifier)
            has_identifier = is_defined(column)
            n_texts = np.count_nonzero(has_identifier) if column.dtype == object else 0
        n_rows, n_columns = self._n_rows(data, has_identifier), len(self.columns(data.domain))
        self.size_reason = (
            f"Melting {n_columns:,} column{'s' if n_columns != 1 else ''} of {len(data):,} rows "
            f"gives {n_rows:,} rows, one for each value."
        )
        n_cells = data.X.nnz if sp.issparse(data.X) else min(CELLS_AT_ONCE, data.X.size)
        return ROW_BYTES * n_rows + CELL_BYTES * n_cells + TEXT_ID_BYTES * n_texts

    def _domain(self, data: Table, id_var: Variable) -> Domain:
        names = [data.domain.attributes[i].name for i in self.columns(data.domain)]
        item, value = get_unique_names([id_var.name], [self.item_name, self.value_name])
        return Domain([id_var, DiscreteVariable(item, values=names)], ContinuousVariable(value))

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        """The values of ``data`` row by row; ``progress(i, n)`` is called now and
        then with the number of rows made (e.g. to cancel)."""
        id_var, identifiers = self._identifiers(data)
        has_identifier = np.isfinite(identifiers)
        n_rows = self._n_rows(data, has_identifier)
        X, Y, end = np.empty((n_rows, 2)), np.empty(n_rows), 0
        for part in self._cells(data, has_identifier):
            if progress is not None:
                progress(end, max(1, n_rows))
            start, end = end, end + int(np.count_nonzero(part.kept))
            X[start:end, 0] = identifiers[part.rows[part.kept]]
            X[start:end, 1] = part.items[part.kept]
            Y[start:end] = part.values[part.kept]
        ids = new_row_ids(self, data, n_rows)
        result = Table.from_numpy(self._domain(data, id_var), X, Y, ids=ids)
        result.name = data.name
        return result


# --------------------------------------------------------------------------
# Transpose

#: Orange's warning when several rows have the same name.
DUPLICATE_NAMES = (
    "Values are not unique.\nTo avoid multiple features with the same name, values \n"
    "of '{}' have been augmented with indices."
)
#: The most rows that can become columns: Cloud Data Table and Cloud Feature Statistics
#: need 7 and 8 s on the user's computer to show so many.
MAX_TRANSPOSED_ROWS = 20_000
TOO_MANY_ROWS = (
    "The table has {rows:,} rows, and each would become a column. The limit is {limit:,}. "
    "Choose fewer rows first, with Cloud Data Sampler or Select Rows{or_higher}."
)
#: Memory in bytes (measured, rounded up) per new column, and per value of the
#: target and the meta columns, which each new column has as a label.
COLUMN_BYTES, LABEL_BYTES = 600, 100

_NUMBERED = re.compile(r"(.*) \((\d+)\)", re.DOTALL)


def different_names(names: Sequence[str]) -> list[str]:
    """``names``, with a number after each that is there several times: the same as
    Orange's ``get_unique_names_duplicates``, which looks through all names for each
    one that repeats (a minute for 10,000)."""
    highest = {name: 0 for name, times in Counter(names).items() if name and times > 1}
    for name in names:  # "x (3)" is there, so "x" goes on from 4
        match = _NUMBERED.fullmatch(name)
        if match and match[1] in highest:
            highest[match[1]] = max(highest[match[1]], int(match[2]))
    numbers = {name: count(number + 1) for name, number in highest.items()}
    return [f"{name} ({next(numbers[name])})" if name in numbers else name for name in names]


class Transpose(Preprocess):
    """The rows as columns. The new columns are named after the values in the column
    ``names_from``, or ``prefix`` and a number, and have the values in the target and
    the meta columns as labels (``Variable.attributes``). The features' names go into
    the meta column ``column_name``, and their labels into further ones.

    With ``remove_redundant``, the column ``names_from`` doesn't become a row. A table
    with more than ``max_rows`` rows is refused.
    """

    progress_text = "Transposing"
    new_columns = True

    def __init__(
        self,
        names_from: str | None = None,
        *,
        prefix: str = "Feature",
        column_name: str = "Column name",
        remove_redundant: bool = False,
        max_rows: int = MAX_TRANSPOSED_ROWS,
    ):
        self.names_from = names_from
        self.prefix = prefix
        self.column_name = column_name
        self.remove_redundant = remove_redundant
        self.max_rows = max_rows
        #: Whether names got numbers (:data:`DUPLICATE_NAMES`), for the widget.
        self.messages: list[str] = []

    def result_bytes(self, data: Table) -> int:
        """The memory of the new columns, and of the values if a row is left out; else
        they are the same array, read the other way. Too many rows are refused."""
        n_rows, limit = len(data), min(self.max_rows, MAX_TRANSPOSED_ROWS)
        if n_rows > limit:
            higher = ", or set a higher limit" if n_rows <= MAX_TRANSPOSED_ROWS else ""
            raise RecipeError(TOO_MANY_ROWS.format(rows=n_rows, limit=limit, or_higher=higher))
        n_labels = len(data.domain.class_vars) + len(data.domain.metas)
        copied = array_bytes(data) if self.remove_redundant else 0
        return copied + (COLUMN_BYTES + LABEL_BYTES * n_labels) * n_rows

    def _named(self, data: Table) -> tuple[Table, str]:
        """``data`` with the new columns' names, all different, in a text column in
        place of ``names_from``, and that column's name."""
        domain, var = data.domain, data.domain[self.names_from]
        found = [str(Value(var, value)) for value in data.get_column(var)]
        names = different_names(found)
        self.messages = [DUPLICATE_NAMES.format(var.name)] if names != found else []
        metas = list(domain.metas)
        if var in metas:  # it keeps its name, which column_name may be too
            place, name = metas.index(var), var.name
            metas[place] = StringVariable(name)
        else:
            columns = domain.variables + domain.metas
            name = get_unique_names([*(v.name for v in columns), self.column_name], "names")
            place = len(metas)
            metas.append(StringVariable(name))
        redundant = var if self.remove_redundant else None
        attributes = [v for v in domain.attributes if v is not redundant]
        class_vars = [v for v in domain.class_vars if v is not var]
        table = data.transform(Domain(attributes, class_vars, metas))
        values = table.metas.copy()  # they may be the array of ``data`` itself
        values[:, place] = names
        with table.unlocked_reference(table.metas):
            table.metas = values
        return table, name

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        """``data`` with its rows as columns. ``progress(done, 1)`` is called now and
        then with the share that is done (e.g. to cancel)."""

        def report(done: float, *_: Any) -> None:
            if progress is not None:
                progress(done, 1)

        self.messages = []
        table, names_from = (data, "") if self.names_from is None else self._named(data)
        try:
            result = Table.transpose(
                table, names_from, self.column_name, self.prefix, progress_callback=report
            )
        except ValueError as exc:  # e.g. a label that isn't a value of the old target
            raise RecipeError(str(exc)) from exc
        result.attributes["old_domain"] = data.domain
        result.ids = new_row_ids(self, data, len(result))
        return result
