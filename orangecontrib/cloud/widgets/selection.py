"""What the Cloud viewers share about selections: the outputs "Selected Data"
and "Data", and how clicks, drags and modifier keys change a selection.

What the user selects goes on as cloud tables. Nothing is computed here: the
outputs are recipes (:mod:`~orangecontrib.cloud.protocol.recipes.selection`)
that name the selected rows as *marks*, ``(group, rows)``, and the machine runs
them on all rows when a widget needs the table.

Writing a viewer with a selection: subclass :class:`OWCloudSelectionViewer`,
save the selection in a setting of plain values, and make the two outputs of
the last result::

    class OWCloudSomething(OWCloudSelectionViewer):
        selection = ContextSetting((), schema_only=True)  # a tuple, not a list

        def __init__(self):
            super().__init__()
            ...
            self.add_send_button()

        def clear_view(self):
            super().clear_view()
            self.selection = ()

        def selected_table(self):  # None if nothing is selected
            marks = [(1, Values(conditions))]
            return selected_rows(self.data, marks) if self.selection else None

        def annotated_table(self):
            return annotated_rows(self.data, [annotation(marks)])

A change of the selection redraws it and calls ``self.commit.deferred()``.
:func:`clicked` changes a selection of things that are clicked one by one
(boxes), :class:`BarSelection` one of bars in a row, :func:`group_change` one
of points or rectangles in groups, :func:`set_change` one of rows without groups,
and :class:`RowSelection` one of rows in a table shown page by page. The classes
and functions follow Orange's widgets (``tests/test_orange_copies.py`` names them).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QLabel
from Orange.data import Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.annotated_data import (
    ANNOTATED_DATA_SIGNAL_NAME,
    domain_with_annotation_column,
    group_values,
)
from Orange.widgets.widget import Output

from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table, recorded
from orangecontrib.cloud.protocol.pickles import digest
from orangecontrib.cloud.protocol.recipes.selection import (
    AnnotatedRows,
    Mark,
    MarkColumn,
    RowsAt,
    SelectedRows,
)
from orangecontrib.cloud.widgets.viewer import OWCloudViewer

__all__ = [
    "ALT",
    "CTRL",
    "SHIFT",
    "BarSelection",
    "Layer",
    "OWCloudSelectionViewer",
    "Order",
    "Range",
    "RowSelection",
    "SelectionOutputs",
    "annotated_rows",
    "annotation",
    "clicked",
    "clipped",
    "compressed",
    "count_text",
    "difference",
    "group_change",
    "group_names",
    "n_positions",
    "selected_rows",
    "set_change",
    "to_ranges",
]

CTRL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier

#: Consecutive positions: the first one and the one after the last.
Range = tuple[int, int]
#: The order rows are shown in: a column's name and whether it is descending;
#: ``None``: the table's own.
Order = tuple[str, bool] | None


# --------------------------------------------------------------------------
# The outputs


def selected_rows(
    data: RemoteTable,
    marks: Iterable[Mark],
    *,
    groups: tuple[str, Sequence[str]] | None = None,
    order: Order = None,
    n_rows: int | None = None,
) -> RemoteTable:
    """The rows of the cloud table ``data`` that ``marks`` select. ``groups``
    is the name of a new column with each row's group, and the groups' names;
    ``n_rows`` the number of rows, if known."""
    name, values = groups or (None, ())
    recipe = SelectedRows(marks, name=name, values=values, order=order)
    return recorded(data, recipe, recipe.domain(data.domain), n_rows)


def annotated_rows(data: RemoteTable, columns: Iterable[MarkColumn]) -> RemoteTable:
    """All rows of the cloud table ``data``, with new columns made from marks."""
    recipe = AnnotatedRows(columns)
    return recorded(data, recipe, recipe.domain(data.domain), data.ref.n_rows)


def group_names(n_groups: int) -> list[str]:
    """Orange's names for the groups of a selection: G1, G2, ..."""
    return list(group_values(np.array([n_groups]), False, None)[0])


def annotation(marks: Iterable[Mark], n_groups: int = 1) -> MarkColumn:
    """Orange's column "Selected": No and Yes, or for more groups than one,
    their names and "Unselected"."""
    _, var = domain_with_annotation_column(Domain([]))
    values, codes = var.values, (0, 1)
    if n_groups > 1:
        values, unselected = group_values(np.array([n_groups]), True, None)
        codes = (int(unselected), *range(n_groups))
    return MarkColumn(tuple(marks), var.name, tuple(values), codes)


class SelectionOutputs:
    """The outputs of a widget with a selection: a mixin for a Cloud widget,
    which gives the two tables."""

    class Outputs:
        selected_data = Output("Selected Data", Table, default=True)
        annotated_data = Output(ANNOTATED_DATA_SIGNAL_NAME, Table)

    auto_commit = Setting(True)

    #: What each output sent last, as :meth:`_send` compares it.
    _sent: dict[str, tuple | None] | None = None

    def add_send_button(self) -> None:
        """Add Orange's "Send Selection" button and "Send Automatically"."""
        gui.auto_send(self.buttonsArea, self, "auto_commit")

    def selected_table(self) -> Table | None:
        """The table for "Selected Data", ``None`` for nothing. Override."""

    def annotated_table(self) -> Table | None:
        """The table for "Data", ``None`` for nothing. Override."""

    @gui.deferred
    def commit(self) -> None:
        """Send the outputs."""
        self.send_outputs()

    def output_tables(self) -> list[tuple[Output, Table | None]]:
        """The outputs and their tables. Override for other outputs than these two."""
        return [
            (self.Outputs.selected_data, self.selected_table()),
            (self.Outputs.annotated_data, self.annotated_table()),
        ]

    def send_outputs(self) -> None:
        """Send the tables that changed. Override to send more."""
        for output, table in self.output_tables():
            self._send(output, table)

    def _send(self, output: Output, table: Table | None) -> None:
        """Send ``table``, unless ``output`` has sent the same cloud table with
        the same steps: the widgets after it would compute everything again."""
        key = None
        if is_cloud_table(table):
            key = (table.ref.machine_id, table.ref.table_id, digest(table.ref.steps))
        if self._sent is None:
            self._sent = {}
        if output.name not in self._sent or self._sent[output.name] != key:
            self._sent[output.name] = key
            output.send(table)


class OWCloudSelectionViewer(SelectionOutputs, OWCloudViewer, openclass=True):
    """Base class of the viewers with a selection (see the module's
    documentation). The outputs are of the last result: ``None`` until new
    data's arrives, and then that one's at once."""

    #: Whether to send the next result's outputs without waiting for "Send".
    _send_next = True
    #: Says how many rows are selected, in a viewer that says it.
    selection_label: QLabel | None = None

    def clear_view(self) -> None:
        super().clear_view()
        self._send_next = True
        self._none_selected()

    def drop_results(self) -> None:
        super().drop_results()
        self._none_selected()

    def show_nothing(self) -> None:
        super().show_nothing()
        self._none_selected()

    def _none_selected(self) -> None:
        """Say that no rows are selected, until the next result."""
        if self.selection_label is not None:
            self.selection_label.setText(count_text(0))

    def send_results(self) -> None:
        if self._send_next:
            self.commit.now()
        else:
            self.commit.deferred()

    def send_outputs(self) -> None:
        # While the machine computes, what is drawn isn't what the choices say.
        self._send_next = not self.up_to_date
        if self.up_to_date or self.result is None:
            super().send_outputs()


# --------------------------------------------------------------------------
# Ranges of positions


def to_ranges(positions: Iterable[int]) -> list[Range]:
    """Sorted, different positions as ranges."""
    positions = np.fromiter(positions, dtype=int)
    if not positions.size:
        return []
    ends = np.flatnonzero(np.diff(positions) != 1)
    starts = positions[np.concatenate([[0], ends + 1])]
    stops = positions[np.concatenate([ends, [len(positions) - 1]])] + 1
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def _union(ranges: Iterable[Range], others: Iterable[Range]) -> list[Range]:
    """The positions in either, as sorted ranges."""
    merged: list[Range] = []
    for start, stop in sorted([*ranges, *others]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], stop))
        else:
            merged.append((start, stop))
    return merged


def clipped(ranges: Iterable[Range], start: int, stop: int) -> list[Range]:
    """The positions of ``ranges`` from ``start`` to before ``stop``."""
    cut = ((max(first, start), min(last, stop)) for first, last in ranges)
    return [(first, last) for first, last in cut if first < last]


def n_positions(ranges: Iterable[Range]) -> int:
    """The number of positions in ``ranges``."""
    return sum(stop - start for start, stop in ranges)


def count_text(n_rows: int | None) -> str:
    """ "1,234 rows selected"; empty while the number isn't known."""
    if n_rows is None:
        return ""
    if n_rows == 0:
        return "No rows selected"
    return "1 row selected" if n_rows == 1 else f"{n_rows:,} rows selected"


def difference(ranges: Iterable[Range], removed: Sequence[Range]) -> list[Range]:
    """``ranges`` without the positions in ``removed``; both sorted."""
    left: list[Range] = []
    for start, stop in ranges:
        for low, high in removed:
            if high <= start or low >= stop:
                continue
            if low > start:
                left.append((start, low))
            start = max(start, high)
        if start < stop:
            left.append((start, stop))
    return left


# --------------------------------------------------------------------------
# Changing a selection


def clicked(
    selection: tuple[Hashable, ...], item: Hashable | None, modifiers: Qt.KeyboardModifier
) -> tuple[Hashable, ...]:
    """``selection`` after a click on ``item`` (``None``: beside all items), as
    Qt's graphics scenes, and so Orange's Box Plot, change it: a click selects
    only the item, and Ctrl (Cmd on a Mac) adds or removes it."""
    if modifiers & CTRL:
        if item in selection:
            return tuple(other for other in selection if other != item)
        return selection if item is None else (*selection, item)
    return () if item is None else (item,)


@dataclass
class BarSelection:
    """The selected bars of a histogram, by index, and how clicking, dragging
    and the arrow keys change them, as in Orange's Distributions."""

    selected: set[int] = field(default_factory=set)
    last: int | None = None  #: the bar that was clicked or dragged to last
    _adding: bool = False  #: dragging (or Shift) adds bars; else it removes them
    _key: Qt.Key | None = None  #: the arrow key that extends the selection

    def clear(self) -> None:
        """Select nothing."""
        self.selected.clear()
        self.last, self._adding, self._key = None, False, None

    def _add_range(self, bar: int) -> None:
        if self.last is None:
            self._adding = True
            bars = {bar}
        else:
            bars = set(range(min(self.last, bar), max(self.last, bar) + 1))
        self.selected = self.selected | bars if self._adding else self.selected - bars

    def press(self, bar: int, modifiers: Qt.KeyboardModifier) -> None:
        """The mouse button went down on a bar."""
        self._key = None
        if modifiers & SHIFT:
            self._add_range(bar)
        elif modifiers & CTRL:
            self._adding = bar not in self.selected
            self.selected ^= {bar}
        else:
            # A click on the only selected bar deselects it, but dragging from
            # there selects.
            self.selected = set() if self.selected == {bar} else {bar}
            self._adding = True
        self.last = bar

    def drag(self, bar: int) -> None:
        """The mouse moved over another bar with its button down."""
        self._key = None
        self._add_range(bar)
        self.last = bar

    def press_arrow(self, key: Qt.Key, shift: bool, n_bars: int) -> None:
        """The left or right arrow key moves the selection by a bar, or with
        ``shift`` extends it by one (and the other key takes it back)."""
        left = key == Qt.Key.Key_Left
        step = -1 if left else 1
        if not self.selected:
            self.last = n_bars - 1 if left else 0
            self.selected = {self.last}
        elif shift:
            first, last = min(self.selected), max(self.selected)
            leading, trailing = (first, last) if left else (last, first)
            if self._key is not None and self._key != key and first != last:
                self.selected = self.selected - {trailing}
                self.last = trailing + step
            elif 0 <= leading + step < n_bars:
                self._key = key
                self.last = leading + step
                self.selected = self.selected | {self.last}
        else:
            leading = min(self.selected) if left else max(self.selected)
            self.last = min(max(leading + step, 0), n_bars - 1)
            self.selected = {self.last}
        self._adding = True

    def release_shift(self) -> None:
        """The Shift key was released."""
        self._key = None


def group_change(modifiers: Qt.KeyboardModifier, n_groups: int) -> tuple[int, bool]:
    """What selecting points does to a selection of ``n_groups`` groups, as in
    Orange's Scatter Plot: the group that the points go into (0: none), and
    whether the earlier selection stays. Ctrl (Cmd on a Mac) adds them to the
    last group, Shift makes a new group, Alt removes them, and without a key
    they are the only group."""
    if modifiers & CTRL:
        return max(n_groups, 1), True
    if modifiers & SHIFT:
        return n_groups + 1, True
    if modifiers & ALT:
        return 0, True
    return 1, False


def set_change(modifiers: Qt.KeyboardModifier) -> str:
    """What picking rows does to a selection without groups, as in Orange's Bar Plot
    and Line Plot, by its name in the recipes' ``CHANGES``: Ctrl (Cmd on a Mac) adds
    those that aren't selected and removes the others, Alt removes them, Shift adds
    them, and without a key only they are selected."""
    for key, change in ((CTRL, "toggle"), (ALT, "remove"), (SHIFT, "add")):
        if modifiers & key:
            return change
    return "replace"


def compressed(marks: Sequence[tuple], counts: Sequence[float]) -> list[tuple]:
    """``marks`` (each a tuple that begins with its group) without the groups
    that no row is in, and the others renumbered. ``counts`` are the rows of
    group 0, 1, ... after all marks: a mark whose group is empty only has rows
    that later marks took over, so it can go."""
    numbers = {0: 0}
    for group in range(1, len(counts)):
        if counts[group]:
            numbers[group] = len(numbers)
    if len(numbers) == 1:
        return []
    return [(numbers[group], *rest) for group, *rest in marks if group in numbers]


class Layer(NamedTuple):
    """Rows selected and deselected by their positions in one order."""

    order: Order
    selected: list[Range]
    deselected: list[Range]  #: of what the earlier layers select


@dataclass
class RowSelection:
    """The selected rows of a table that is shown page by page, in an order
    that may change.

    The rows selected in one order can't be named in another one without the
    data, so what changes after the order did is a layer on top of the earlier
    ones, and the machine applies them all.
    """

    layers: list[Layer] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.layers)

    def replace(self, ranges: Iterable[Range], order: Order) -> None:
        """Select only the positions ``ranges``."""
        ranges = _union(ranges, [])
        self.layers = [Layer(order, ranges, [])] if ranges else []

    def change(self, added: Sequence[Range], removed: Sequence[Range], order: Order) -> None:
        """Select more positions and deselect some."""
        last = self.layers[-1] if self.layers and self.layers[-1].order == order else None
        _, selected, deselected = last or (order, [], [])
        selected = _union(difference(selected, removed), added)
        earlier = self.layers[:-1] if last else self.layers
        if earlier:
            deselected = _union(difference(deselected, added), removed)
            self.layers = [*earlier, Layer(order, selected, deselected)]
        else:
            self.replace(selected, order)

    def ranges(self, order: Order, n_rows: int) -> list[Range] | None:
        """The selected positions in ``order`` of the table's ``n_rows`` rows;
        ``None`` if only the machine can tell."""
        if not self.layers:
            return []
        first = self.layers[0]
        if len(self.layers) == 1 and (first.order == order or first.selected == [(0, n_rows)]):
            return first.selected
        return None

    def count(self) -> int | None:
        """The number of selected rows; ``None`` if only the machine can tell."""
        if len(self.layers) > 1:
            return None
        return sum(n_positions(layer.selected) for layer in self.layers)

    def marks(self) -> list[Mark]:
        """The selection as the recipes take it."""
        return [
            (group, RowsAt(ranges, *(layer.order or ())))
            for layer in self.layers
            for group, ranges in ((0, layer.deselected), (1, layer.selected))
            if ranges
        ]

    def as_setting(self) -> list[tuple]:
        """Plain values, for a workflow; :meth:`from_setting` reads them."""
        return [tuple(layer) for layer in self.layers]

    @classmethod
    def from_setting(cls, layers: Iterable[tuple]) -> RowSelection:
        """The selection that :meth:`as_setting` gave."""
        return cls([Layer(*layer) for layer in layers])

    def columns(self) -> set[str]:
        """The names of the columns whose order the selection needs."""
        return {layer.order[0] for layer in self.layers if layer.order is not None}
