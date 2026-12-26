"""Cloud Data Table: look at the rows of a cloud table, page by page, and
select some of them.

The rows come from the machine (``GET /v1/tables/{id}/rows``); sorting by a
column (click its header) sorts all rows on the machine. The widget shows the
exact row and column counts and computes nothing on this computer.

The selected rows go on as a cloud table, in the order shown, as in Orange's
Data Table: "Selected Data" (all rows if none is selected), and "Data" with the
column "Selected". A selection holds positions in the whole table, not on the
page (:class:`~.selection.RowSelection`): Shift extends it over pages, and
Ctrl+A selects all rows.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from AnyQt.QtCore import Qt, QTimer
from AnyQt.QtWidgets import QApplication, QHeaderView, QLabel
from Orange.data import Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input

from orangecontrib.cloud.client.providers.base import MachineHandle
from orangecontrib.cloud.data.remote_table import (
    LOCAL_DATA,
    RemoteTable,
    is_cloud_table,
)
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.protocol.recipes.selection import RowsAt
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest, TableInfo
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget, machine_label
from orangecontrib.cloud.widgets.rows_view import RowsModel, RowsView
from orangecontrib.cloud.widgets.selection import (
    SHIFT,
    Layer,
    Order,
    Range,
    RowSelection,
    SelectionOutputs,
    annotated_rows,
    annotation,
    clipped,
    count_text,
    difference,
    n_positions,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudDataTable"]

#: How often to check, in ms, whether the mouse button is still down.
RELEASE_CHECK = 50


class _Page(NamedTuple):
    """A page of rows, as the machine sent it."""

    info: TableInfo
    rows: Table
    start: int  #: the position of the first row in the table, in ``order``
    order: Order
    #: The selection that the machine looked up on the page, if only it can,
    #: with the page's selected positions and the number of all selected rows.
    layers: list[Layer] | None = None
    selected: tuple[Range, ...] = ()
    n_selected: int = 0


class _Anchor(NamedTuple):
    """Where a selection that Shift extends begins."""

    position: int
    order: Order
    selection: RowSelection  #: with the anchor, and before it was extended


def _look_up_selection(
    task: CloudTask,
    data: RemoteTable,
    page: _Page,
    selection: RowSelection,
) -> _Page:
    """``page`` with the ``selection``, made in other orders than the page's:
    the machine marks the rows, as for the output "Data"."""
    marked = annotated_rows(data, [annotation(selection.marks())])
    selected = marked.domain.metas[-1] if data.domain.class_vars else marked.domain.class_var
    table_id = task.resolve(marked)
    stop = page.start + len(page.rows)
    rows = task.client.table_rows(table_id, page.start, stop, *(page.order or ()))
    positions = rows.get_column(selected.name).nonzero()[0] + page.start
    column = marked.domain.index(selected)
    request = StatsRequest(kind=StatsKind.DISTRIBUTION, columns=[column])
    counts = task.client.stats(table_id, request)["columns"][column]["counts"]
    return page._replace(
        layers=selection.layers, selected=tuple(to_ranges(positions)), n_selected=int(counts[1])
    )


class OWCloudDataTable(SelectionOutputs, OWCloudBaseWidget):
    """Show the rows of a cloud table, a page at a time, fetched from the machine."""

    name = "Cloud Data Table"
    description = "Show the rows of a cloud table, a page at a time, fetched from the machine."
    icon = "icons/CloudDataTable.svg"
    category = sections.DATA
    priority = 50
    keywords = "cloud data table, view, rows, spreadsheet"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")

    rows_per_page: int = Setting(1000)
    select_rows: bool = Setting(True)
    #: ``None``, or ``rows`` (the number of rows of the table, to know it
    #: again), ``layers`` (of the ``RowSelection``) and ``columns``.
    stored_selection: dict[str, Any] | None = Setting(None, schema_only=True)
    stored_sort: Order = Setting(None, schema_only=True)

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        #: The table's metadata on the machine, after the first page.
        self.table_info: TableInfo | None = None
        self.page_start = 0
        self.sort_column: str | None = None
        self.descending = False
        #: The selected rows, and columns by name (``None``: all of them).
        self.selection = RowSelection()
        self.selected_columns: list[str] | None = None
        #: The number of selected rows; ``None`` until the machine counted them.
        self.n_selected: int | None = 0
        #: The page shown, and the selected positions on it (``None`` if only
        #: the machine can tell).
        self._page: _Page | None = None
        self._on_page: list[Range] | None = []
        #: Whether there are no rows to send yet, or none in the chosen order.
        self._outputs_wait = True
        self._anchor: _Anchor | None = None
        #: The workflow's selection and order, until the first data's page arrives.
        self._saved_selection, self._saved_sort = self.stored_selection, self.stored_sort
        self._add_controls()

        self.model = RowsModel(self)
        self.view = RowsView()
        self.view.setModel(self.model)
        self.view.set_full_rows(self.select_rows)
        self.view.setSortingEnabled(True)  # the header only: the machine sorts
        self.view.setWordWrap(False)
        self.view.verticalHeader().setDefaultSectionSize(22)
        header = self.view.horizontalHeader()
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.sortIndicatorChanged.connect(self._header_clicked)
        self.view.selectionFinished.connect(self._selected_in_view)
        self.view.pressed.connect(lambda index: self._row_pressed(index.row()))
        self.view.verticalHeader().sectionPressed.connect(self._row_pressed)
        self.view.allSelected.connect(self.select_all)
        self.mainArea.layout().addWidget(self.view)
        #: Sends the selection once the mouse button is up: dragging over the
        #: row headers changes the selection many times.
        self._release_timer = QTimer(self, interval=RELEASE_CHECK, singleShot=True)
        self._release_timer.timeout.connect(self._commit_when_released)
        self._update_controls()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Info")
        self.info_label = QLabel("No data.")
        box.layout().addWidget(self.info_label)

        box = gui.vBox(self.controlArea, "Rows")
        gui.spin(
            box, self, "rows_per_page", 100, 10000, step=100, label="Rows per page:",
            callback=self._rows_per_page_changed, keyboardTracking=False,
        )  # fmt: skip
        self.page_label = QLabel()
        box.layout().addWidget(self.page_label)
        row = gui.hBox(box)
        self.first_button = gui.button(row, self, "First", callback=self.first_page, width=60)
        self.prev_button = gui.button(row, self, "Previous", callback=self.previous_page)
        self.next_button = gui.button(row, self, "Next", callback=self.next_page)
        self.last_button = gui.button(row, self, "Last", callback=self.last_page, width=60)

        box = gui.vBox(self.controlArea, "Selection")
        self.selection_label = gui.widgetLabel(box, "")
        self.clear_button = gui.button(
            box, self, "Clear Selection", callback=self.clear_selection, autoDefault=False
        )
        gui.checkBox(
            box, self, "select_rows", "Select full rows", callback=self._select_rows_changed
        )
        gui.rubber(self.controlArea)

        self.restore_button = gui.button(
            self.buttonsArea, self, "Restore Original Order", callback=self.restore_order,
            tooltip="Show rows in the original order", autoDefault=False,
        )  # fmt: skip
        self.add_send_button()

    # ------------------------------------------------------------------
    # Input

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.cancel()
        self.data = data
        self.table_info = self._page = None
        self.page_start = 0
        self._clear_state(data)
        self.model.set_page(None)
        self._clear_cloud_messages()
        if data is not None and not is_cloud_table(data):
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
        self._outputs_wait = True
        self.commit.now()  # nothing, until the first page has arrived
        self._update_controls()
        self.fetch()

    def _clear_state(self, data: Table | None) -> None:
        """Forget the order and the selection; the first data gets those of the
        workflow, if it has their columns (and see :meth:`_check_restored`)."""
        self.selection, self._anchor, self._on_page = RowSelection(), None, []
        self.selected_columns, self.n_selected = None, 0
        self.sort_column, self.descending = None, False
        if data is not None:
            columns = {var.name for var in (*data.domain.variables, *data.domain.metas)}
            if self._saved_sort is not None and self._saved_sort[0] in columns:
                self.sort_column, self.descending = self._saved_sort
            saved = self._saved_selection
            if saved is not None:
                selection = RowSelection.from_setting(saved["layers"])
                if selection.columns() | set(saved["columns"] or ()) <= columns:
                    self.selection, self.selected_columns = selection, saved["columns"]
        self._set_sort_indicator()

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self.fetch()

    def drop_results(self) -> None:
        """Show no rows, and send none that are in another order than the chosen one."""
        last, self._page = self._page, None
        self.model.set_page(None)
        self._update_controls()
        if last is not None and last.order != self.order:
            self._outputs_wait = True
            self.commit.deferred()

    # ------------------------------------------------------------------
    # Pages

    @property
    def n_rows(self) -> int | None:
        """The table's number of rows (``None`` without a table)."""
        return self.table_info.n_rows if self.table_info is not None else None

    @property
    def order(self) -> Order:
        """The order of the rows: by a column, or ``None`` for the table's own."""
        return None if self.sort_column is None else (self.sort_column, self.descending)

    def fetch(self) -> bool:
        """Fetch the page that starts at ``self.page_start`` from the machine."""
        data = self.data
        if not is_cloud_table(data):
            return False
        start, stop, order = self.page_start, self.page_start + self.rows_per_page, self.order
        selection = RowSelection(self.selection.layers)

        def work(task: CloudTask) -> _Page:
            task.set_status("Fetching rows from the machine")
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            rows = task.client.table_rows(table_id, start, stop, *(order or ()))
            page = _Page(info, rows, start, order)
            if selection.ranges(order, info.n_rows) is None and len(rows):
                page = _look_up_selection(task, data, page, selection)
            return page

        return self.run_cloud(work)

    def on_cloud_result(self, result: _Page) -> None:
        is_new, last, self._page = self.table_info is None, self._page, result
        self.table_info = result.info
        waited, self._outputs_wait = self._outputs_wait, False
        self.model.set_page(result.rows, result.start)
        self.view.resizeColumnsToContents()
        self._on_page = None
        if last is None:
            self._set_sort_indicator()
        if is_new:
            self._check_restored()
        self._show_selection()
        self._update_controls()
        if is_new:
            self.commit.now()
        elif waited or (last is not None and last.order != result.order):
            self.commit.deferred()

    def go_to(self, start: int) -> None:
        """Show the page that starts at row ``start``."""
        n = self.n_rows or 0
        last = max(0, (n - 1) // self.rows_per_page * self.rows_per_page)
        start = max(0, min(start, last))
        if start != self.page_start or self.model.page is None:
            self.page_start = start
            self.fetch()

    def first_page(self) -> None:
        """Show the first page."""
        self.go_to(0)

    def previous_page(self) -> None:
        """Show the previous page."""
        self.go_to(self.page_start - self.rows_per_page)

    def next_page(self) -> None:
        """Show the next page."""
        self.go_to(self.page_start + self.rows_per_page)

    def last_page(self) -> None:
        """Show the last page."""
        self.go_to(self.n_rows or 0)

    def _rows_per_page_changed(self) -> None:
        self.page_start = self.page_start // self.rows_per_page * self.rows_per_page
        self.fetch()

    # ------------------------------------------------------------------
    # Sorting

    def sort_by(self, column: str | None, descending: bool = False) -> None:
        """Sort all rows on the machine by ``column`` (``None``: the table's
        order) and show the first page."""
        self.sort_column, self.descending, self.page_start = column, descending, 0
        self.stored_sort = self.order
        self._set_sort_indicator()
        self.fetch()

    def restore_order(self) -> None:
        """Show the rows in the table's own order."""
        self.sort_by(None)

    def _header_clicked(self, section: int, order: Qt.SortOrder) -> None:
        if 0 <= section < len(self.model.columns):
            descending = order == Qt.SortOrder.DescendingOrder
            self.sort_by(self.model.columns[section].name, descending)

    def _set_sort_indicator(self) -> None:
        header = self.view.horizontalHeader()
        names = self._column_names()
        section = names.index(self.sort_column) if self.sort_column in names else -1
        order = Qt.SortOrder.DescendingOrder if self.descending else Qt.SortOrder.AscendingOrder
        header.blockSignals(True)
        header.setSortIndicator(section, order)
        header.blockSignals(False)

    # ------------------------------------------------------------------
    # Selection

    def _column_names(self) -> list[str]:
        """The table's columns, in the order of the view."""
        return [var.name for var in self.model.columns]

    def _selected_in_view(self) -> None:
        """The user selected rows on the page: change the selection of the
        whole table accordingly."""
        page, replaced = self._page, self.view.was_replaced()
        if page is None or (self._on_page is None and not replaced):
            return  # the machine is still looking up what is selected here
        rows, columns = self.view.selected_blocks()
        current = max(0, self.view.currentIndex().row())
        shift = bool(QApplication.keyboardModifiers() & SHIFT)
        if shift and self._anchor_elsewhere():
            self._extend_to(current)
            return
        names = self._column_names()
        chosen = {name for first, stop in columns for name in names[first:stop]}
        ranges = [(page.start + first, page.start + stop) for first, stop in rows]
        if replaced:
            self.selection.replace(ranges, page.order)
        else:
            chosen |= self._chosen_columns()
            self._change_selection(ranges)
        self._on_page = ranges
        if len(chosen) == len(names) or not self.selection:
            self.selected_columns = None
        else:
            self.selected_columns = [name for name in names if name in chosen]
        if not shift:
            self._anchor = _Anchor(
                page.start + current, page.order, RowSelection(self.selection.layers)
            )
        self._selection_changed()

    def _change_selection(self, ranges: list[Range]) -> None:
        """Select the positions ``ranges`` on the page, and no others there."""
        added, removed = difference(ranges, self._on_page), difference(self._on_page, ranges)
        self.selection.change(added, removed, self._page.order)
        if self.n_selected is not None:
            self.n_selected += n_positions(added) - n_positions(removed)
            if self.n_selected == 0:
                self.selection.replace([], None)

    def _chosen_columns(self) -> set[str]:
        """The names of the columns that are selected, with some rows."""
        if not self.selection:
            return set()
        return set(self._column_names() if self.selected_columns is None else self.selected_columns)

    def _anchor_elsewhere(self) -> bool:
        """Whether Shift extends a selection that began on another page."""
        anchor, page = self._anchor, self._page
        if anchor is None or anchor.order != page.order:
            return False
        return not page.start <= anchor.position < page.start + len(page.rows)

    def _extend_to(self, row: int) -> None:
        """Select everything from the anchor to a row of the page."""
        position, order, before = self._anchor
        first, last = sorted((position, self._page.start + row))
        self.selection = RowSelection(before.layers)
        self.selection.change([(first, last + 1)], [], order)
        self.n_selected = self._on_page = None
        self._selection_changed()

    def _row_pressed(self, row: int) -> None:
        """Shift on a row that is already selected changes nothing in the view,
        but it shortens a selection that began on another page."""
        shift = bool(QApplication.keyboardModifiers() & SHIFT)
        if shift and self._page is not None and self._anchor_elsewhere():
            position = self._page.start + row
            if any(first <= position < stop for first, stop in self._on_page or ()):
                self._extend_to(row)

    def select_all(self) -> None:
        """Select all rows of the table."""
        if self.n_rows:
            self.selection.replace([(0, self.n_rows)], None)
            self.selected_columns, self._anchor = None, None
            self._selection_changed()

    def clear_selection(self) -> None:
        """Select nothing."""
        self.selection.replace([], None)
        self.selected_columns, self._anchor = None, None
        self._selection_changed()

    def _select_rows_changed(self) -> None:
        """Full rows or cells: as in Orange, full rows from now on, or already
        for the selected ones."""
        self.view.set_full_rows(self.select_rows)
        if self.select_rows and self.selected_columns is not None:
            self.selected_columns = None
            self._selection_changed()

    def _selection_changed(self) -> None:
        """Show the changed selection, save it and send it."""
        self._count_selection()
        self._save_selection()
        if self.task is None:
            self._show_selection()
        else:
            self.fetch()  # again: the page on its way is for the earlier selection
        self._update_controls()
        self._commit_when_released()

    def _count_selection(self) -> None:
        count = self.selection.count()
        if count is not None:  # else it was kept up to date, or the machine counts
            self.n_selected = count

    def _commit_when_released(self) -> None:
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self._release_timer.start()
        else:
            self.commit.deferred()

    def _show_selection(self) -> None:
        """Select in the view what is selected on the page. Where only the
        machine can tell, the page comes again, with its answer."""
        page = self._page
        if page is None:
            return
        ranges = self.selection.ranges(page.order, page.info.n_rows)
        if ranges is not None:
            self._on_page = clipped(ranges, page.start, page.start + len(page.rows))
        elif page.layers is self.selection.layers:
            self.n_selected, self._on_page = page.n_selected, list(page.selected)
        elif self._on_page is None:
            self.fetch()
            return
        names = self._column_names()
        chosen = self._chosen_columns() if self._on_page else ()
        columns = to_ranges(sorted(names.index(name) for name in chosen))
        rows = [(first - page.start, stop - page.start) for first, stop in self._on_page]
        # Only if it differs: selecting again would disturb a drag with Ctrl.
        if self.view.selected_blocks() != (rows, columns):
            self.view.show_selection(rows, columns)

    def _save_selection(self) -> None:
        self.stored_selection = None
        if self.selection:
            self.stored_selection = {
                "rows": self.n_rows,
                "layers": self.selection.as_setting(),
                "columns": self.selected_columns,
            }

    def _check_restored(self) -> None:
        """After new data's first page: keep the workflow's selection only if
        this is the same table, one with as many rows."""
        saved, self._saved_selection, self._saved_sort = self._saved_selection, None, None
        if saved is not None and saved["rows"] != self.n_rows:
            self.selection, self.selected_columns = RowSelection(), None
        self._count_selection()
        self.stored_sort = self.order
        self._save_selection()

    # ------------------------------------------------------------------
    # Outputs

    def selected_table(self) -> Table | None:
        """The selected rows and columns in the order shown; without a
        selection, all rows."""
        if self._outputs_wait or not is_cloud_table(self.data):
            return None
        marks = self.selection.marks()
        if not marks:
            if self.order is None:
                return self.data
            marks = [(1, RowsAt([(0, self.n_rows)]))]
            return selected_rows(self.data, marks, order=self.order, n_rows=self.n_rows)
        table = selected_rows(self.data, marks, order=self.order, n_rows=self.n_selected)
        if self.selected_columns is None:
            return table
        domain = self.data.domain
        parts = (domain.attributes, domain.class_vars, domain.metas)
        return table.transform(
            Domain(*([v for v in part if v.name in self.selected_columns] for part in parts))
        )

    def annotated_table(self) -> Table | None:
        """All rows, with the column "Selected"."""
        if self._outputs_wait or not is_cloud_table(self.data):
            return None
        return annotated_rows(self.data, [annotation(self.selection.marks())])

    # ------------------------------------------------------------------

    def _update_controls(self) -> None:
        info = self.table_info
        if info is None:
            self.info_label.setText("No data." if self.data is None else "")
            self.page_label.setText("")
        else:
            n_columns = info.n_attributes + info.n_class_vars + info.n_metas
            self.info_label.setText(
                f"{info.n_rows:,} rows, {n_columns} columns\n"
                f"({info.n_attributes} features, {info.n_class_vars} target, "
                f"{info.n_metas} meta)"
            )
            shown = len(self.model.page) if self.model.page is not None else 0
            if shown:
                self.page_label.setText(
                    f"Rows {self.page_start + 1:,}–{self.page_start + shown:,} of {info.n_rows:,}"
                )
            else:
                self.page_label.setText(f"No rows here (the table has {info.n_rows:,}).")
        self._set_sort_indicator()
        n = self.n_rows or 0
        self.first_button.setEnabled(self.page_start > 0)
        self.prev_button.setEnabled(self.page_start > 0)
        has_next = self.page_start + self.rows_per_page < n
        self.next_button.setEnabled(has_next)
        self.last_button.setEnabled(has_next)
        self._update_selection_controls()

    def _update_selection_controls(self) -> None:
        self.clear_button.setEnabled(bool(self.selection))
        self.restore_button.setEnabled(self.sort_column is not None)
        self.selection_label.setText(count_text(self.n_selected))

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        return f"Rows from {machine_label(info, handle)}."


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDataTable).run()
