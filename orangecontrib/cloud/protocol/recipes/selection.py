"""What a viewer's selection gives: the selected rows ("Selected Data"), and
all rows with a column that marks them ("Data"), as Orange's widgets do.

A selection is a list of *marks* ``(group, rows)``, applied in order to all
rows of the table that the viewer showed: each mark puts its rows into a group
(1, 2, ...; a later mark wins), and group 0 takes them out of the selection.
``rows`` is a filter:

* one of Orange's own (``Orange.data.filter.Values``) for what a plot shows as
  a region: a bar, a box, or a rectangle (:func:`within`);
* :class:`RowsAt` for rows picked by their position, in the table's order or
  sorted by a column, as ranges, so that a million rows are one range;
* :class:`RowsAtOrder` for rows picked by their position in an order that a job left on the
  machine, such as the rows of a distance map sorted by clustering;
* :class:`Crossing` for rows whose lines in a line plot cross the lines that the
  user drew over them;
* ``InClusters`` (:mod:`.row_clusters`) for the rows in clusters of a heat map.

:class:`SelectedRows` keeps the rows of the marks and :class:`AnnotatedRows`
keeps every row and adds columns made from marks (:class:`MarkColumn`), as
Orange's ``Orange/widgets/utils/annotated_data.py`` does (adapted from Orange
3.41, GPL-3.0-or-later; its module needs Qt). As there, the new columns have no
``compute_value``: other data transformed to the result's domain gets missing
values in them. ``domain()`` of both gives the result's domain without the
data, so a viewer sends its outputs without waiting for the machine.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.data.filter import Filter, FilterContinuous, Values
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.memory import array_bytes, feature_bytes

__all__ = [
    "CHANGES",
    "AnnotatedRows",
    "Crossing",
    "Mark",
    "MarkColumn",
    "RowsAt",
    "RowsAtOrder",
    "RowsFilter",
    "RowsInOrder",
    "SelectedRows",
    "Stroke",
    "as_slice",
    "as_text",
    "filled",
    "meta_bytes",
    "row_groups",
    "row_order",
    "with_columns",
    "within",
]

#: A group (0: not selected) and the rows to put into it.
Mark = tuple[int, Filter]
#: What picking more rows does to the selected ones, both as an array of booleans:
#: the modifier keys choose it, as in Orange's Bar Plot and Line Plot.
CHANGES: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "replace": lambda selected, picked: picked,
    "add": lambda selected, picked: selected | picked,
    "remove": lambda selected, picked: selected & ~picked,
    "toggle": lambda selected, picked: selected ^ picked,
}
#: A line that the user drew over a line plot: the name of what it does
#: (:data:`CHANGES`), and x and y of its ends.
Stroke = tuple[str, float, float, float, float]

NO_ORDER = (
    "The order in which these rows were selected is no longer on the cloud machine. Select "
    "them again."
)
OTHER_ROWS = "The rows were selected among {:,}, but the table has {:,}."


def as_text(value: Any) -> str:
    """The text of a value in a text column, which can hold any object (Feature
    Constructor puts there what its expression gives); "" for a missing one."""
    if isinstance(value, str):
        return value
    return "" if value is None or value != value else str(value)


def row_order(data: Table, column: str, descending: bool = False) -> np.ndarray:
    """Row indices of ``data`` sorted by ``column``, as Cloud Data Table shows
    them: missing values last, categorical columns in the order of their
    values, equal values in the table's order."""
    var = data.domain[column]
    values = data.get_column(var)
    if var.is_primitive():
        values = values.astype(float)
        # argsort puts NaN last, also for the negated values.
        return np.argsort(-values if descending else values, kind="stable")
    # By the places of the different texts: an array of NumPy's strings would need the
    # memory of the longest one for every row.
    codes, texts = pd.factorize(np.array([as_text(value) for value in values], dtype=object))
    places = np.empty(len(texts), dtype=float)
    places[sorted(range(len(texts)), key=texts.__getitem__)] = np.arange(len(texts))
    places[texts == ""] = np.nan
    order = places[codes]
    return np.argsort(-order if descending else order, kind="stable")


class RowsFilter(Filter):
    """A filter that finds the rows by itself, and may give them in an order of its own."""

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``. Override."""
        raise NotImplementedError

    def __call__(self, data: Table) -> Table:
        """The rows of ``data``, in the order of :meth:`indices`."""
        return data[self.indices(data)]


class RowsAt(RowsFilter):
    """The rows at some positions of a table: ``ranges`` of positions
    ``(start, stop)`` from 0 (``stop`` not included), in the table's order or,
    with ``sort`` (a column's name), in the order of :func:`row_order`."""

    def __init__(
        self, ranges: Iterable[Sequence[int]], sort: str | None = None, descending: bool = False
    ):
        super().__init__()
        self.ranges = tuple((int(start), int(stop)) for start, stop in ranges)
        self.sort = sort
        self.descending = descending

    @property
    def n_rows(self) -> int:
        """The number of positions."""
        return sum(stop - start for start, stop in self.ranges)

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``."""
        parts = [np.arange(start, min(stop, len(data))) for start, stop in self.ranges]
        positions = np.concatenate(parts) if parts else np.empty(0, dtype=int)
        if self.sort is None:
            return positions
        return row_order(data, self.sort, self.descending)[positions]


class RowsAtOrder(RowsAt):
    """The rows at ``ranges`` of positions in ``order``: the ID of an array with the rows'
    indices, which a job left on the machine. The machine puts the array in its place."""

    def __init__(self, ranges: Iterable[Sequence[int]], order: Any):
        super().__init__(ranges)
        self.order = order

    def with_objects(self, objects: Mapping[str, Any]) -> RowsAtOrder:
        """The same filter with the array in the place of its ID, if it's still there: the
        table with the rows may be, and then nothing needs the array."""
        if not isinstance(self.order, str) or self.order not in objects:
            return self
        return type(self)(self.ranges, objects[self.order])

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``."""
        if isinstance(self.order, str):
            raise RecipeError(NO_ORDER)
        if len(self.order) != len(data):
            raise RecipeError(OTHER_ROWS.format(len(self.order), len(data)))
        return self.order[super().indices(data)]


def _marks_with(marks: Iterable[Mark], objects: Mapping[str, Any]) -> tuple[Mark, ...]:
    """The ``marks`` with the machine's ``objects`` in the filters that name one."""
    return tuple(
        (group, rows.with_objects(objects) if hasattr(rows, "with_objects") else rows)
        for group, rows in marks
    )


class Crossing(RowsFilter):
    """The rows whose lines cross ``strokes``, applied in order, as Orange's Line Plot
    finds them. The line of a row goes through its values of ``columns`` (their
    names), the first one at x = 1 and each other one 1 further. It has a gap where
    a value is missing."""

    def __init__(self, columns: Iterable[str], strokes: Iterable[Stroke]):
        super().__init__()
        self.columns = tuple(columns)
        self.strokes = tuple((change, *(float(end) for end in ends)) for change, *ends in strokes)

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``."""
        selected = np.zeros(len(data), dtype=bool)
        for change, *ends in self.strokes:
            selected = CHANGES[change](selected, self._crossed(data, *ends))
        return np.flatnonzero(selected)

    def _crossed(self, data: Table, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        """Whether a stroke crosses each row's line."""
        crossed = np.zeros(len(data), dtype=bool)
        # The columns between which the stroke is.
        first = max(1, int(np.ceil(min(x0, x1))) - 1)
        last = min(len(self.columns), int(np.floor(max(x0, x1))) + 1)
        left = None
        for x in range(first, last + 1):
            right = data.get_column(self.columns[x - 1])
            if left is not None:
                # The ends of a row's segment are on different sides of the stroke, and
                # the stroke's ends on different sides of the segment.
                sides = (
                    (y - y0) * (x1 - x0) > (y1 - y0) * (at - x0)
                    for at, y in ((x - 1, left), (x, right))
                )
                ends = (
                    (right - at_y) * (x - 1 - at) > (left - at_y) * (x - at)
                    for at, at_y in ((x0, y0), (x1, y1))
                )
                crossed |= np.not_equal(*sides) & np.not_equal(*ends)
            left = right
        return crossed


def within(bounds: Iterable[tuple[Variable, float, float]]) -> Values:
    """The rows whose values are in all ``bounds`` ``(column, low, high)``, ends
    included. Rows with a missing value in one of the columns aren't."""
    between = FilterContinuous.Between
    return Values([FilterContinuous(var, between, low, high) for var, low, high in bounds])


def row_groups(data: Table, marks: Iterable[Mark]) -> np.ndarray:
    """The group of each row of ``data`` after the ``marks``; 0 for none."""
    groups = np.zeros(len(data), dtype=np.int32)
    for group, rows in marks:
        if isinstance(rows, RowsFilter):
            groups[rows.indices(data)] = group
        else:
            groups[data._values_filter_to_indicator(rows)] = group
    return groups


class MarkColumn(NamedTuple):
    """A categorical column made from marks."""

    marks: tuple[Mark, ...]
    name: str  #: changed if the table has such a column, as Orange does
    values: tuple[str, ...]
    #: The index in ``values`` for the rows of group 0, 1, ...; ``None``: missing.
    codes: tuple[int | None, ...]


def with_columns(domain: Domain, columns: Iterable[tuple[str, Sequence[str]]]) -> Domain:
    """``domain`` with new categorical columns ``(name, values)``, each placed
    as Orange's ``domain_with_annotation_column`` does: as the target if there
    is none, else as a meta column."""
    for name, values in columns:
        var = DiscreteVariable(get_unique_names(domain, name), tuple(values))
        if domain.class_vars:
            domain = Domain(domain.attributes, domain.class_vars, (*domain.metas, var))
        else:
            domain = Domain(domain.attributes, (var,), domain.metas)
    return domain


def filled(data: Table, domain: Domain, columns: Sequence[np.ndarray]) -> Table:
    """``data`` transformed to ``domain`` (from :func:`with_columns`), with the
    values of its new columns."""
    table = data.transform(domain)
    new_class = len(domain.class_vars) > len(data.domain.class_vars)
    if new_class:
        first, *columns = columns
        with table.unlocked(table.Y):
            table.Y[...] = first.reshape(table.Y.shape)
    if columns:
        with table.unlocked(table.metas):
            for i, column in enumerate(columns, start=table.metas.shape[1] - len(columns)):
                table.metas[:, i] = column
    return table


def meta_bytes(domain: Domain, n_new: int) -> int:
    """The memory per row for the metas of a table with ``domain`` and new numeric ones."""
    n_metas = len(domain.metas) + n_new
    numbers = sum(var.is_primitive() for var in domain.metas) + n_new
    # Numbers next to text become Python's.
    return 8 * n_metas + (24 * numbers if numbers < n_metas else 0)


def _features_share(data: Table) -> float:
    """What the features of ``data`` need next to new columns, as a share of its arrays."""
    return feature_bytes(data) / max(1, array_bytes(data))


def as_slice(rows: np.ndarray) -> Any:
    """``rows`` as a slice if they are consecutive, so that their table shares
    the memory of the table they come from."""
    if len(rows) and np.array_equal(rows, np.arange(rows[0], rows[0] + len(rows))):
        return slice(int(rows[0]), int(rows[0]) + len(rows))
    return rows


class SelectedRows(Preprocess):
    """The rows in a group of the ``marks`` ("Selected Data"), in the table's
    order or in ``order``, a column's name and whether it is descending (see
    :func:`row_order`). With ``name``, a new column of that name has the group
    of each row: ``values[0]`` for group 1, and so on."""

    def __init__(
        self,
        marks: Iterable[Mark],
        *,
        name: str | None = None,
        values: Sequence[str] = (),
        order: tuple[str, bool] | None = None,
    ):
        self.marks = tuple(marks)
        self.name = name
        self.values = tuple(values)
        self.order = order

    def with_objects(self, objects: Mapping[str, Any]) -> SelectedRows:
        """The same recipe with the machine's ``objects`` in the marks that name one."""
        recipe = copy.copy(self)
        recipe.marks = _marks_with(self.marks, objects)
        return recipe

    def domain(self, domain: Domain) -> Domain:
        """The result's domain for data with ``domain``."""
        return domain if self.name is None else with_columns(domain, [(self.name, self.values)])

    def result_share(self, data: Table) -> float:
        """The size of the result, as a share of the data's; at most for rows
        picked by position."""
        if all(isinstance(rows, RowsAt) for _, rows in self.marks):
            n_rows = min(len(data), sum(rows.n_rows for _, rows in self.marks))
        else:
            n_rows = np.count_nonzero(row_groups(data, self.marks))
        size = 1.0 if self.name is None else 1.0 + _features_share(data)
        return size * n_rows / max(1, len(data))

    def __call__(self, data: Table) -> Table:
        """The selected rows of ``data``."""
        groups = row_groups(data, self.marks)
        if self.order is None:
            rows = np.flatnonzero(groups)
        else:
            rows = row_order(data, *self.order)
            rows = rows[groups[rows] > 0]
        kept = data[as_slice(rows)]
        if self.name is None:
            return kept
        return filled(kept, self.domain(data.domain), [groups[rows] - 1.0])


class RowsInOrder(Preprocess):
    """The rows that a filter finds, in the order in which it gives them. ``n_rows``: how
    many there are."""

    def __init__(self, rows: RowsFilter, n_rows: int):
        self.rows = rows
        self.n_rows = n_rows

    def domain(self, domain: Domain) -> Domain:
        """The result's domain for data with ``domain``."""
        return domain

    def result_share(self, data: Table) -> float:
        """The size of the result, as a share of the data's."""
        return min(1.0, self.n_rows / max(1, len(data)))

    def __call__(self, data: Table) -> Table:
        """The rows of ``data``."""
        return self.rows(data)


class AnnotatedRows(Preprocess):
    """All rows, with new columns made from marks ("Data")."""

    def __init__(self, columns: Iterable[MarkColumn]):
        self.columns = tuple(columns)

    def with_objects(self, objects: Mapping[str, Any]) -> AnnotatedRows:
        """The same recipe with the machine's ``objects`` in the marks that name one."""
        return type(self)(
            column._replace(marks=_marks_with(column.marks, objects)) for column in self.columns
        )

    def domain(self, domain: Domain) -> Domain:
        """The result's domain for data with ``domain``."""
        return with_columns(domain, [(column.name, column.values) for column in self.columns])

    def result_share(self, data: Table) -> float:
        """The size of the result's new arrays as a share of the data's: the
        features are shared unless they are sparse, the target or the meta columns are not."""
        domain = data.domain
        n_columns = len(domain.variables) + len(domain.metas)
        share = min(1.0, (len(domain.metas) + len(self.columns)) / max(1, n_columns))
        return share + _features_share(data)

    def __call__(self, data: Table) -> Table:
        """``data`` with the new columns."""
        columns = []
        for column in self.columns:
            codes = np.array([np.nan if c is None else c for c in column.codes], dtype=float)
            columns.append(codes[row_groups(data, column.marks)])
        return filled(data, self.domain(data.domain), columns)
