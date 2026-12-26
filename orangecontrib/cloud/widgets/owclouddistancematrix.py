"""Cloud Distance Matrix: the distances of a matrix that stays on the machine, a page at a
time, as Orange's Distance Matrix shows them all.

The table has all rows and columns, and the widget asks the machine for the distances that
come on the screen (:mod:`.distance_matrix_view`), on a thread of its own
(:class:`~.distances_viewer.PageLoader`): scrolling doesn't stop the job of a selection.

The selection is symmetric, as in Orange: a selected row is a selected column too. The
selected items go on as a smaller matrix, which the machine copies (a ``select_distances``
job), and between rows also as the cloud table's rows, which need no job.
"""

from __future__ import annotations

from dataclasses import replace

from AnyQt.QtCore import QSize, Qt, QTimer
from AnyQt.QtWidgets import QApplication, QTableView
from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.itemselectionmodel import SymmetricSelectionModel, selection_rows
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Output

from orangecontrib.cloud.data.cloud_distances import CloudDistances, reading_matrix
from orangecontrib.cloud.protocol.distances import CellsRequest, MatrixCells, MatrixInfo
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.recipes.selection import RowsAt
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.distance_matrix_view import CellsModel, MatrixView
from orangecontrib.cloud.widgets.distances_viewer import (
    NO_LABELS,
    CellsPage,
    OWCloudDistancesViewer,
    with_columns,
)
from orangecontrib.cloud.widgets.selection import (
    Range,
    SelectionOutputs,
    n_positions,
    selected_rows,
)
from orangecontrib.cloud.widgets.task import CloudTask, free

__all__ = ["OWCloudDistanceMatrix", "selected_distances"]

#: How often to check, in ms, whether the mouse button is still down.
RELEASE_CHECK = 50


def selected_distances(
    task: CloudTask, distances: CloudDistances, ranges: list[Range]
) -> CloudDistances:
    """The distances between the items at ``ranges``, which the machine copies (worker
    thread). All of them are the same distances."""
    n_items = n_positions(ranges)
    if n_items == distances.n_items:
        return distances
    inputs = {"distances": distances.resolve(task.machine_id)}
    with reading_matrix():
        result = task.run_job(JobKind.SELECT_DISTANCES, inputs, {"ranges": ranges})
    info, labels = result.objects["distances"], result.values["labels"]
    if labels is None:
        table = selected_rows(distances.table, [(1, RowsAt(ranges))], n_rows=n_items)
    else:
        table = with_columns(distances, labels)
    return replace(
        distances,
        object_id=info.id,
        n_items=n_items,
        table=table,
        labels=None if labels is None else tuple(labels),
        size_bytes=info.size_bytes,
    )


class OWCloudDistanceMatrix(SelectionOutputs, OWCloudDistancesViewer):
    """Show distances that stay on the machine, a page at a time."""

    name = "Cloud Distance Matrix"
    description = "Show the distances of a matrix on the cloud machine, a page at a time."
    icon = "icons/CloudDistanceMatrix.svg"
    category = sections.UNSUPERVISED
    priority = 200
    keywords = "cloud distance matrix, view distances"

    CHOOSES_LABEL = SHOWS_ANY = True

    class Outputs:
        distances = Output(
            "Distances",
            CloudDistances,
            dynamic=False,
            doc="The distances between the selected items, kept on the machine.",
        )
        selected_data = Output("Selected Data", Table, doc="The selected rows of the cloud table.")

    #: The number of items and what they are, and the selected ones, as ranges; ``None``
    #: for no selection.
    selection: tuple[tuple[int, str], list[Range]] | None = Setting(None, schema_only=True)

    def __init__(self):
        super().__init__()
        #: What "Distances" has sent last, for which items, and whether it is a copy that
        #: the machine made for it.
        self._output: CloudDistances | None = None
        self._output_ranges: list[Range] = []
        self._output_copied = False
        self._add_controls()
        self.model = CellsModel(self)
        self.view = MatrixView()
        self.view.setModel(self.model)
        self.view.setSelectionBehavior(QTableView.SelectionBehavior.SelectItems)
        self.view.setSelectionModel(SymmetricSelectionModel(self.model, self.view))
        self.view.selectionModel().selectionChanged.connect(self._selected_in_view)
        self.view.moved.connect(self.load_page)
        self.mainArea.layout().addWidget(self.view)
        #: Sends the selection once the mouse button is up: dragging changes it many times.
        self._release_timer = QTimer(self, interval=RELEASE_CHECK, singleShot=True)
        self._release_timer.timeout.connect(self._commit_when_released)
        #: Sends the selection of a workflow after its distances are shown: a task can't
        #: start another one when it ends.
        self._saved_timer = QTimer(self, interval=0, singleShot=True)
        self._saved_timer.timeout.connect(self._commit_saved)
        self._update_texts()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Info")
        self.info_label = gui.widgetLabel(box, "")
        self.add_selection_label(box)
        box = gui.vBox(self.controlArea, "Labels")
        self.add_label_choice(box)
        gui.rubber(self.controlArea)
        self.add_send_button()

    def sizeHint(self) -> QSize:
        return QSize(1000, 600)

    # ------------------------------------------------------------------
    # The matrix and its pages

    def clear_view(self) -> None:
        self.loader.cancel()
        self._saved_timer.stop()
        self.model.set_matrix(None)
        self._send(self.Outputs.selected_data, None)
        self._send_distances(None, [])
        self._update_texts()

    def refresh(self) -> None:
        """Get what the machine says of new distances."""
        distances, stale = self.distances, self.take_stale()

        def work(task: CloudTask) -> MatrixInfo:
            free(task.client, stale)
            object_id = distances.resolve(task.machine_id)
            task.set_status("Reading the distances")
            with reading_matrix():
                return task.client.distance_matrix(object_id)

        self.run_cloud(work, on_done=self._open)
        self._update_texts()

    def _open(self, info: MatrixInfo) -> None:
        """Show new distances, with the selection of the workflow, or of the distances
        before, if they are between as many items. Its copy comes after this: if the machine
        has no memory for it, the user can select fewer."""
        if not self.set_info(info):
            return
        self.model.set_matrix(info)
        self.view.show_labels(self.annotation_idx != NO_LABELS)
        if self.selection is not None and self.selection[0] == (info.n_items, info.axis):
            self.selection = self.selection[0], [tuple(ends) for ends in self.selection[1]]
            self._select(self.ranges)
            self._saved_timer.start()
        else:
            self.selection = None
        self.load_page()
        self._update_texts()

    def _select(self, ranges: list[Range]) -> None:
        """Select the items at ``ranges`` in the view."""
        model = self.view.selectionModel()
        model.blockSignals(True)
        model.setSelectedItems([i for start, stop in ranges for i in range(start, stop)])
        model.blockSignals(False)
        self.view.viewport().update()

    def load_page(self) -> None:
        """Ask for what is on the screen, if it isn't there."""
        if self.model.info is None or self.loader.task is not None:
            return  # a page that arrives looks again
        page, labels = self.model.page, self.annotation_idx
        if page is not None and page.labels == labels and page.covers(*self.view.visible()):
            return
        rows, columns = self.view.wanted()
        self.ask_for(CellsRequest(rows=rows, columns=columns, **self.label_request()))

    def show_page(self, page: CellsPage) -> None:
        """Show the distances on the screen."""
        if page.labels == self.annotation_idx:
            if self.label is not None and not isinstance(self.label, str):
                page.color_labels(self.label)
            self.model.set_page(page)
            self.view.fit_labels(page.cells)
        # The view may have moved meanwhile, or the labels leave less room.
        self.view.look_again()

    def labels_changed(self) -> None:
        """The user chose other labels, or none."""
        self.view.show_labels(self.annotation_idx != NO_LABELS)
        super().labels_changed()

    def on_cloud_connected(self) -> None:
        super().on_cloud_connected()
        if self.is_shown and self.ranges != self._output_ranges:
            self.commit.deferred()  # selected without a machine, or cut off

    # ------------------------------------------------------------------
    # The selection

    @property
    def ranges(self) -> list[Range]:
        """The selected items."""
        return [] if self.selection is None else self.selection[1]

    def _selected_in_view(self) -> None:
        """The user changed the selection."""
        if self.model.info is None:
            return
        ranges = selection_rows(self.view.selectionModel().selection())
        info = self.model.info
        self.selection = ((info.n_items, info.axis), ranges) if ranges else None
        self._update_texts()
        self._commit_when_released()

    def _commit_saved(self) -> None:
        self.commit.now()

    def _commit_when_released(self) -> None:
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self._release_timer.start()
        else:
            self.commit.deferred()

    # ------------------------------------------------------------------
    # Outputs

    @gui.deferred
    def commit(self) -> None:
        """Send the selected rows, and have the machine copy their distances."""
        if self.model.info is None:
            return
        self._send(self.Outputs.selected_data, self._selected_rows())
        ranges, distances = self.ranges, self.distances
        self.cancel()  # a job for the selection before
        if ranges == self._output_ranges:
            return
        self._send_distances(None, [])
        if not ranges:
            return
        stale = self.take_stale()

        def work(task: CloudTask) -> CloudDistances:
            free(task.client, stale)
            return selected_distances(task, distances, ranges)

        self.run_cloud(work, on_done=lambda selected: self._send_distances(selected, ranges))

    def _selected_rows(self) -> Table | None:
        """The selected rows of the cloud table; between columns there are none."""
        if not self.ranges or self.distances.axis != "rows":
            return None
        return selected_rows(
            self.distances.table,
            [(1, RowsAt(self.ranges))],
            n_rows=n_positions(self.ranges),
        )

    def _send_distances(self, output: CloudDistances | None, ranges: list[Range]) -> None:
        """Send the distances between the items at ``ranges``. A copy that they replace is
        deleted at the next run."""
        old, copied = self._output, self._output_copied
        if old is not None and copied:
            self._stale.append((old.machine_id, old.object_id))
        self._output, self._output_ranges = output, ranges
        self._output_copied = output is not None and output is not self.distances
        if output is not old:
            self.Outputs.distances.send(output)

    # ------------------------------------------------------------------

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._update_texts()

    def _update_texts(self) -> None:
        distances, info = self.distances, self.matrix_info
        if distances is None:
            text = "No distances."
        elif info is None:
            text = "Reading the distances…" if self.task is not None else "Not shown."
        else:
            text = (
                f"{distances.metric} distances\nbetween {info.n_items:,} {info.axis},\n"
                f"from {info.least:.6g} to {info.largest:.6g}"
            )
        self.info_label.setText(text)
        self.show_n_selected(n_positions(self.ranges) if info is not None else 0)

    def send_report(self) -> None:
        """Report the distances on the screen, as Orange's Distance Matrix does all."""
        page = self.model.page
        if self.distances is None or page is None:
            return
        rows, columns = self.view.visible()
        self.report_items(
            (
                ("Distances", str(self.distances)),
                ("Shown", f"rows {rows[0] + 1:,} to {rows[1]:,} and columns "
                          f"{columns[0] + 1:,} to {columns[1]:,}"),
            )
        )  # fmt: skip
        self.report_table(_report_rows(page.cells, page, rows, columns))


def _report_rows(cells: MatrixCells, page: CellsPage, rows: Range, columns: Range) -> list[list]:
    """The visible part of the page as texts, with its labels."""
    top, left = page.rows[0], page.columns[0]
    texts = []
    if cells.column_labels is not None:
        shown = cells.column_labels.texts[columns[0] - left : columns[1] - left]
        texts.append(["", *shown])
    for row in range(max(rows[0], top), min(rows[1], page.rows[1])):
        values = cells.cells[row - top, columns[0] - left : columns[1] - left]
        label = "" if cells.row_labels is None else cells.row_labels.texts[row - top]
        texts.append([label, *(f"{value:.3f}" for value in values)])
    return texts


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDistanceMatrix).run()
