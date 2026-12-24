"""Cloud Venn Diagram: Orange's Venn Diagram for cloud tables.

The options, their texts and the outputs are those of Orange's widget
(``Orange/widgets/visualize/owvenndiagram.py``, Orange 3.41, GPL-3.0-or-later), which sees
only the empty rows of cloud tables, and its diagram is drawn with Orange's own classes.

The machine compares all rows of the tables in one job, and only the number of rows in each
region comes back (``overlaps``). Which columns the tables have in common is known here, but
Orange compares columns only between tables with the same rows, which the same job tells. The
outputs are steps of the first table that name the other ones and the selected regions, not
the rows (:mod:`~orangecontrib.cloud.protocol.recipes.venn`). The machine computes them at once,
because their columns depend on the values: a column that several tables have comes once if
its values are the same.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import partial
from html import escape
from itertools import combinations
from typing import Any, NamedTuple

from AnyQt.QtCore import QSize, Qt, pyqtSignal
from AnyQt.QtGui import QBrush, QColor, QMouseEvent, QPainter, QPen, QResizeEvent
from AnyQt.QtWidgets import QGraphicsPathItem, QGraphicsScene, QGraphicsView, QSizePolicy
from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils import colorpalettes
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owvenndiagram import (
    EQUALITY_STR,
    IDENTITY_STR,
    VennDiagram,
    VennSetItem,
    VennVariableListModel,
    disjoint_set_label,
)
from Orange.widgets.widget import Msg, MultiInput

from orangecontrib.cloud.data.remote_table import (
    CloudRef,
    LocalDataError,
    RemoteTable,
    other_table,
)
from orangecontrib.cloud.protocol.jobs import JobKind, OverlapsParams, OverlapsResult
from orangecontrib.cloud.protocol.recipes.other_tables import TablesRecipe
from orangecontrib.cloud.protocol.recipes.venn import (
    MAX_TABLES,
    OTHER_ROWS,
    RENAMED,
    Matching,
    Output,
    RowsBy,
    VennColumns,
    VennRows,
    column_regions,
)
from orangecontrib.cloud.widgets.base import CloudTask, OWCloudBaseWidget
from orangecontrib.cloud.widgets.selection import SelectionOutputs

__all__ = ["OWCloudVennDiagram"]

#: Names of columns in the tooltip of a region, as in Orange.
NAMES_SHOWN = 32
#: Pixels around the diagram for the names of the tables, and the smallest one, as in Orange.
MARGIN, SMALLEST = 120, 200


@dataclass
class _Input:
    """A link of the Data input."""

    table: Table | None = None
    name: str = ""  #: of the last table that came
    title: str = ""  #: what the diagram calls it: the name, or what the user typed

    def receive(self, table: Table | None) -> None:
        """Take a new table. One with the same name keeps the user's title."""
        self.table = table
        if table is None:
            return
        name = table.ref.name if isinstance(table, RemoteTable) and table.ref else table.name
        if name != self.name:
            self.name = self.title = name


class _Request(NamedTuple):
    """What to ask the machine for."""

    tables: list[RemoteTable]
    matching: Matching
    known: OverlapsResult | None  #: the counts, if the machine has given them before
    #: The outputs to compute, with their recipes.
    steps: list[tuple[Output, TablesRecipe]]
    #: The names of the selected columns; ``None`` if rows are compared.
    columns: list[str] | None


@dataclass
class _Shown:
    """The numbers of the diagram that is drawn."""

    counts: list[int]  #: the items in each region
    all_items: list[int]  #: the items of each table, with those that repeat
    names: dict[int, list[str]] = field(default_factory=dict)  #: the columns in each region


class _View(QGraphicsView):
    """The diagram's view."""

    pressed = pyqtSignal()  #: the user clicked: a click can change several regions
    resized = pyqtSignal()

    def __init__(self, scene: QGraphicsScene):
        super().__init__(scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        expanding = QSizePolicy.Policy.Expanding
        self.setSizePolicy(expanding, expanding)
        self.setFrameStyle(QGraphicsView.Shape.StyledPanel)
        self.pressing = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.pressing = True
        super().mousePressEvent(event)
        self.pressing = False
        self.pressed.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.resized.emit()


def _loaded_tables(ref: CloudRef) -> set[str]:
    """The loaded tables that a cloud table's rows may come from."""
    loaded = {ref.table_id}
    for _, step in ref.steps:
        if isinstance(step, TablesRecipe):
            loaded = loaded.union(*(_loaded_tables(other.table) for other in step.others))
    return loaded


def _short(count: int) -> str:
    """The count for the small regions of five tables, in thousands or millions if it is
    long. The tooltip has all digits."""
    for unit, name in ((1_000_000, "M"), (1_000, "k")):
        if count >= 10 * unit:
            return f"{count / unit:,.0f}{name}"
    return f"{count:,}"


def _same_rows(overlaps: OverlapsResult) -> bool:
    """Whether every row is in all tables."""
    return not any(overlaps.counts[1:-1])


class OWCloudVennDiagram(SelectionOutputs, OWCloudBaseWidget):
    """How many rows, or columns, up to five cloud tables have in common."""

    name = "Cloud Venn Diagram"
    description = (
        "Show how many rows or columns two to five cloud tables have in common, as Orange's "
        "Venn Diagram does, from all rows on the machine."
    )
    icon = "icons/CloudVennDiagram.svg"
    priority = 69
    keywords = "cloud venn diagram, overlap, intersection, compare, sets"
    graph_name = "scene"  # QGraphicsScene

    class Inputs:
        data = MultiInput("Data", Table, doc="Up to five cloud tables.")

    class Error(OWCloudBaseWidget.Error):
        instances_mismatch = Msg(OTHER_ROWS)
        too_many_inputs = Msg("Venn diagram accepts at most five datasets.")

    class Warning(OWCloudBaseWidget.Warning):
        renamed_vars = Msg("Some variables have been renamed to avoid duplicates.\n{}")
        loaded_apart = Msg(
            "Some tables have no rows in common. Tables that were loaded or uploaded separately "
            "never do, even from the same file: match their rows by a column or by equality."
        )

    # Orange's Venn Diagram's settings, with its names.
    #: The selected regions of the diagram.
    selection: list = Setting([], schema_only=True)
    output_duplicates: bool = Setting(False)
    rowwise: bool = Setting(True)
    # Not Orange's: it forgets the choice, and a selection is of one way to match rows.
    #: How to match rows: a :class:`RowsBy` and the name of a column.
    matched_by: list = Setting([RowsBy.IDENTITY.value, None], schema_only=True)
    #: How many tables the diagram had in which the regions were selected.
    selected_among: int = Setting(0, schema_only=True)

    def __init__(self):
        super().__init__()
        self._inputs: list[_Input] = []
        #: What the machine said about these inputs, for each way to match the rows.
        self._overlaps: dict[Matching, OverlapsResult] = {}
        self._keys: tuple[str, ...] = ()  #: names the cloud tables
        #: The tables among which :attr:`selection` was made; ``None``: it is a saved one.
        self._selected_in: tuple[str, ...] | None = None
        self._usable = False  #: whether there are tables, and all of them are cloud tables
        self._pending = False  #: whether the last request waits for a machine
        self._drawing = False
        #: The outputs that the running task hasn't given yet.
        self._awaited: set[Output] = set()
        #: What the combo box shows: one of Orange's two texts, or a column.
        self.selected_feature: Any = IDENTITY_STR
        self._init_controls()
        self._init_diagram()

    # ------------------------------------------------------------------
    # GUI

    def _init_controls(self) -> None:
        box = gui.radioButtonsInBox(
            self.controlArea,
            self,
            "rowwise",
            ["Columns (features)", "Rows (instances), matched by"],
            box="Compare",
            callback=self._matching_changed,
        )
        gui.comboBox(
            gui.indentedBox(box, gui.checkButtonOffsetHint(box.buttons[0])),
            self,
            "selected_feature",
            model=VennVariableListModel(),
            callback=self._matching_chosen,
            tooltip=(
                "Instances are identical if originally coming from the same row of the same "
                "table.\nInstances can be checked for equality only if described by the same "
                "variables."
            ),
        )
        box = gui.vBox(self.controlArea, "Output")
        self.output_duplicates_cb = gui.checkBox(
            box,
            self,
            "output_duplicates",
            "Output duplicates",
            callback=self.commit.deferred,
            stateWhenDisabled=False,
            tooltip="All rows with the same text in the column, instead of the first one "
            "of each table",
        )
        gui.rubber(self.controlArea)
        self.add_send_button()
        self._update_duplicates_box()

    def _init_diagram(self) -> None:
        self.scene = QGraphicsScene(self)
        self.view = _View(self.scene)
        self.mainArea.layout().addWidget(self.view)
        self.vennwidget = VennDiagram()
        self.scene.addItem(self.vennwidget)
        self.vennwidget.itemTextEdited.connect(self._title_edited)
        self.scene.selectionChanged.connect(self._regions_changed)
        self.view.pressed.connect(self._regions_changed)
        self.view.resized.connect(self._resize_diagram)
        self._resize_diagram()

    def sizeHint(self) -> QSize:
        """Room for the diagram beside the controls."""
        return QSize(940, 640)

    def _resize_diagram(self) -> None:
        """Fit the diagram and the names around it into the view."""
        room = self.view.contentsRect()

        def excess(size: float) -> float:
            """How many pixels a diagram of this size lacks."""
            self.vennwidget.resize(size, size)
            needed = self.scene.itemsBoundingRect()
            return max(needed.width() - room.width(), needed.height() - room.height())

        size = max(SMALLEST, min(room.width(), room.height()) - MARGIN)
        lacks = excess(size)
        if lacks > 0:  # the names keep their size, and the rest grows with the diagram
            smaller = max(SMALLEST, size - lacks)
            still = excess(smaller)
            if still > 0 and smaller > SMALLEST:
                slope = (lacks - still) / (size - smaller)
                excess(max(SMALLEST, smaller - still / slope - 1))
        self.scene.setSceneRect(self.scene.itemsBoundingRect())

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.data
    def set_data(self, index: int, data: Table | None) -> None:
        """Receive a new table on a link of the Data input."""
        self._inputs[index].receive(data)

    @Inputs.data.insert
    def insert_data(self, index: int, data: Table | None) -> None:
        """Receive a table on a new link of the Data input."""
        self._inputs.insert(index, _Input())
        self._inputs[index].receive(data)

    @Inputs.data.remove
    def remove_data(self, index: int) -> None:
        """A link of the Data input is gone."""
        self._inputs.pop(index)

    @property
    def _used(self) -> list[_Input]:
        """The links whose tables are compared: of the first five, those with a table."""
        return [item for item in self._inputs[:MAX_TABLES] if item.table is not None]

    @property
    def tables(self) -> list[Table]:
        """The tables that are compared, in the order of the links."""
        return [item.table for item in self._used]

    def handleNewSignals(self) -> None:
        """Compare the new tables."""
        self.cancel()
        self._overlaps.clear()
        self.Error.too_many_inputs(shown=len(self._inputs) > MAX_TABLES)
        self._offer_columns()
        for output in Output:
            self._receive(output, None)
        self._set_cloud_status("")
        try:
            for table in self.tables:
                other_table(table, "Data")
        except LocalDataError as exc:
            self._usable, self._keys = False, ()
            self._draw()
            self._show_error(self.Error.cloud_error, exc.message)
            return
        self._clear_cloud_messages()
        self._keys = tuple(table.key for table in self.tables)
        self._usable = bool(self.tables)
        self._draw()
        if self._usable:
            self._start()

    def on_cloud_connected(self) -> None:
        if self._pending and self._usable:
            self._start()

    # ------------------------------------------------------------------
    # What makes rows the same

    def _offer_columns(self) -> None:
        """Offer the text columns that all tables have, and equality if they have the same
        columns, and choose what the user chose, if it is there."""
        domains = [table.domain for table in self.tables]
        same_domains = all(domain == domains[0] for domain in domains)
        columns = []
        if domains:
            first = domains[0]
            columns = [var for var in first.variables + first.metas if var.is_string]
            for domain in domains[1:]:
                columns = [var for var in columns if var in domain.variables + domain.metas]
        self.controls.selected_feature.model().set_variables(columns, same_domains)
        by, name = self.matched_by
        choice = next((var for var in columns if var.name == name), None)
        if by == RowsBy.EQUALITY and same_domains:
            choice = EQUALITY_STR
        self.selected_feature = IDENTITY_STR if choice is None else choice
        self._update_duplicates_box()

    @property
    def matching(self) -> Matching:
        """How to match the rows; to compare columns, by identity."""
        if not self.rowwise or self.selected_feature == IDENTITY_STR:
            return Matching(RowsBy.IDENTITY)
        if self.selected_feature == EQUALITY_STR:
            return Matching(RowsBy.EQUALITY)
        return Matching(RowsBy.COLUMN, self.selected_feature.name)

    def _update_duplicates_box(self) -> None:
        self.output_duplicates_cb.setEnabled(self.matching.by == RowsBy.COLUMN)

    def _matching_chosen(self) -> None:
        self.rowwise = True
        by, name = self.matching
        self.matched_by = [by.value, name]
        self._matching_changed()

    def _matching_changed(self) -> None:
        self._update_duplicates_box()
        if not self._usable:
            return
        self.cancel()
        self._clear_cloud_messages()
        self._draw()
        if not self.auto_commit and self.matching not in self._overlaps:
            self._start(send=False)  # for the diagram
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The diagram

    def _numbers(self) -> _Shown | None:
        """What the diagram shows, or ``None`` if that isn't known or the tables can't be
        compared."""
        overlaps = self._overlaps.get(self.matching)
        if overlaps is None:
            return None
        if self.rowwise:
            return _Shown(overlaps.counts, overlaps.rows)
        if not _same_rows(overlaps):
            return None
        domains = [table.domain for table in self.tables]
        shown = _Shown([0] * 2 ** len(domains), [len(domain.attributes) for domain in domains])
        for name, region in column_regions(domains).items():
            shown.counts[region] += 1
            shown.names.setdefault(region, []).append(name)
        return shown

    def _draw(self) -> None:
        """Draw what is known about the tables, with the selected regions, or nothing. And
        show the messages about it."""
        overlaps = self._overlaps.get(self.matching)
        by_identity = overlaps is not None and self.matching.by == RowsBy.IDENTITY
        self.Error.instances_mismatch(
            shown=by_identity and not self.rowwise and not _same_rows(overlaps)
        )
        self.Warning.loaded_apart(shown=by_identity and self._loaded_apart(overlaps))
        self.Warning.renamed_vars.clear()
        self._drawing = True  # what happens to the regions now isn't the user's doing
        try:
            shown = self._numbers()
            if shown is None:
                self.vennwidget.clear()
            else:
                self._draw_regions(shown)
        finally:
            self._drawing = False

    def _draw_regions(self, shown: _Shown) -> None:
        """As Orange's ``OWVennDiagram._createDiagram``."""
        n = len(self._used)
        colors = colorpalettes.LimitedDiscretePalette(n, force_glasbey=True)
        items = []
        for i, item in enumerate(self._used):
            different = sum(count for r, count in enumerate(shown.counts) if r >> i & 1)
            text = f"{different:,}"
            if different != shown.all_items[i]:
                text += f" <i>(all: {shown.all_items[i]:,})</i>"
            circle = VennSetItem(text=item.title, informativeText=text)
            color = colors[i]
            color.setAlpha(100)
            circle.setBrush(QBrush(color))
            circle.setPen(QPen(Qt.PenStyle.NoPen))
            items.append(circle)
        self.vennwidget.setItems(items)
        selected = self._restored_selection()
        for region, area in enumerate(self.vennwidget.vennareas()):
            count = shown.counts[region]
            if region:
                area.setText(_short(count) if n == MAX_TABLES else f"{count:,}")
            area.setToolTip(self._region_text(region, count, shown.names.get(region, [])))
            area.setPen(QPen(QColor(10, 10, 10, 200), 1.5))
            area.setFlag(QGraphicsPathItem.GraphicsItemFlag.ItemIsSelectable, True)
            area.setSelected(region in selected)
        self._resize_diagram()

    def _region_text(self, region: int, count: int, names: list[str]) -> str:
        label = disjoint_set_label(region, len(self._used), simplify=False)
        text = f"<h4>|{label}| = {count:,}</h4>"
        if names:
            text += f"<span>{', '.join(map(escape, names[:NAMES_SHOWN]))}"
            if len(names) > NAMES_SHOWN:
                text += f"</br>({len(names) - NAMES_SHOWN} items not shown)"
            text += "</span>"
        return text

    def _loaded_apart(self, overlaps: OverlapsResult) -> bool:
        """Whether two tables without common rows come from different loaded tables."""
        loaded = [_loaded_tables(table.ref) for table in self.tables]
        for i, j in combinations(range(len(loaded)), 2):
            both = 1 << i | 1 << j
            shared = any(n for r, n in enumerate(overlaps.counts) if r & both == both)
            if not shared and not loaded[i] & loaded[j] and overlaps.rows[i] and overlaps.rows[j]:
                return True
        return False

    def _title_edited(self, index: int, text: str) -> None:
        self._used[index].title = text
        self._resize_diagram()

    # ------------------------------------------------------------------
    # The selection

    def _restored_selection(self) -> list[int]:
        """The selected regions, if they were selected among these tables. A saved selection
        waits until as many tables have come. New tables clear it, as in Orange."""
        if len(self._keys) != self.selected_among:
            return []
        if self._selected_in not in (None, self._keys):
            self.selection = []
        self._selected_in = self._keys
        return self.selection

    def _regions_changed(self) -> None:
        """Take over what the user selected."""
        if self._drawing or self.view.pressing:
            return
        areas = self.vennwidget.vennareas()
        selected = [region for region, area in enumerate(areas) if area.isSelected()]
        if not areas or selected == self._restored_selection():
            return
        self.selection = selected
        self.selected_among, self._selected_in = len(self._keys), self._keys
        self.commit.deferred()

    # ------------------------------------------------------------------
    # Asking the machine

    def send_outputs(self) -> None:
        """Compute the outputs for the selected regions."""
        if self._usable:
            self._start()

    def _start(self, send: bool = True) -> None:
        """Have the machine count what isn't known yet and, with ``send``, make the outputs."""
        request = self._request(send)
        self._awaited = {output for output, _ in request.steps}
        self._pending = not self.run_cloud(partial(_compared, request), on_done=self._compared)
        if self._pending:
            self._send_nothing()

    def _request(self, send: bool) -> _Request:
        tables, matching = self.tables, self.matching
        others = [other_table(table, "Data") for table in tables[1:]]
        regions = self._restored_selection()
        columns = None
        if not self.rowwise:
            named = column_regions([table.domain for table in tables])
            columns = [name for name, region in named.items() if region in regions]

        def step(output: Output) -> TablesRecipe:
            if not self.rowwise:
                return VennColumns(others, output, regions)
            duplicates = self.output_duplicates and matching.by == RowsBy.COLUMN
            return VennRows(
                others, output, regions, matching, duplicates and output == Output.SELECTED
            )

        steps = [(output, step(output)) for output in Output] if send else []
        return _Request(tables, matching, self._overlaps.get(matching), steps, columns)

    def on_partial_result(self, result: tuple[Any, Any]) -> None:
        """Draw the counts, or send an output, as soon as they are there."""
        what, value = result
        if isinstance(what, Matching):
            self._overlaps[what] = value
            self._draw()
        else:
            self._receive(what, value)

    def _receive(self, output: Output, table: RemoteTable | None) -> None:
        """Send an output, and show which of its columns got other names."""
        self._awaited.discard(output)
        if table is not None:
            for message in table.messages:
                # All columns that "Selected Data" renames are in "Data" too, which comes last.
                self.Warning.renamed_vars(message.removeprefix(RENAMED))
            self._put_labels(table)
        outputs = {
            Output.SELECTED: self.Outputs.selected_data,
            Output.ANNOTATED: self.Outputs.annotated_data,
        }
        self._send(outputs[output], table)

    def _put_labels(self, table: RemoteTable) -> None:
        """Give the columns the colors and labels that widgets here gave them: the machine
        doesn't have them."""
        for var in table.domain.variables + table.domain.metas:
            for source in self.tables:
                if var in source.domain:
                    known = source.domain[var].attributes.items()
                    var.attributes.update({k: v for k, v in known if k != "Selected"})
                    break

    def _send_nothing(self) -> None:
        """Clear the outputs that didn't come: those of an earlier choice aren't right."""
        for output in list(self._awaited):
            self._receive(output, None)

    def _compared(self, n_rows: int) -> None:
        self._set_cloud_status(f"From all {n_rows:,} rows. {self.cloud_status}")

    def on_exception(self, ex: Exception) -> None:
        self._send_nothing()
        super().on_exception(ex)

    def send_report(self) -> None:
        """Report the diagram, as Orange's widget."""
        self.report_plot()


def _compared(request: _Request, task: CloudTask) -> int:
    """Count the rows and make the outputs, in the worker thread. Returns how many rows the
    tables have."""
    overlaps = request.known
    if overlaps is None:
        task.set_status("Comparing all rows on the machine")
        used_as = f"Data of {VennRows.widget}"
        tables = [task.resolve(table, used_as) for table in request.tables]
        by, column = request.matching
        params = OverlapsParams(by=by.value, column=column)
        result = task.run_job(JobKind.OVERLAPS.value, {"tables": tables}, params.model_dump())
        overlaps = OverlapsResult.model_validate(result.values)
        task.send_partial((request.matching, overlaps))
    if request.columns is not None and not _same_rows(overlaps):
        for output, _ in request.steps:
            task.send_partial((output, None))
        return sum(overlaps.rows)
    for output, recipe in request.steps:
        task.set_status("Making the tables of all rows")
        table = None
        if output == Output.ANNOTATED or _something(request, overlaps, recipe.regions):
            table = task.preprocessed(request.tables[0], recipe)
        task.send_partial((output, table))
    return sum(overlaps.rows)


def _something(request: _Request, overlaps: OverlapsResult, regions: Iterable[int]) -> bool:
    """Whether the selected ``regions`` have rows or columns."""
    if request.columns is not None:
        return bool(request.columns)
    return any(overlaps.counts[region] for region in regions)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudVennDiagram).run()
