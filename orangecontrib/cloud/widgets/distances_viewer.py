"""The base of the widgets that show a distance matrix which stays on the machine: Cloud
Distance Matrix and Cloud Distance Map.

The widget gets a :class:`~orangecontrib.cloud.data.cloud_distances.CloudDistances` and
asks the machine for what it shows of the matrix (``GET /v1/distances/{id}`` and ``POST
/v1/distances/{id}/cells``). :class:`OWCloudDistancesViewer` takes the input and offers the
labels of the rows and columns, which the machine reads from the table that the distances
were computed from. As in Orange, the widget remembers the chosen labels for data with the
same columns.

A subclass gives :meth:`~OWCloudDistancesViewer.clear_view`, which forgets what is shown,
:meth:`~OWCloudDistancesViewer.refresh`, which asks for what new distances need,
:meth:`~OWCloudDistancesViewer.load_page`, which asks for the part that is missing with
:meth:`~OWCloudDistancesViewer.ask_for`, and :meth:`~OWCloudDistancesViewer.show_page`. Once
it has a ``MatrixInfo``, it calls :meth:`~OWCloudDistancesViewer.set_info`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from AnyQt.QtCore import QObject
from AnyQt.QtCore import pyqtSignal as Signal
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextHandler, ContextSetting
from Orange.widgets.utils.concurrent import ConcurrentMixin, TaskState
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.client.providers.base import MachineHandle
from orangecontrib.cloud.data.cloud_distances import CloudDistances, reading_matrix
from orangecontrib.cloud.protocol.distances import (
    ATTRIBUTE_NAMES,
    CellsRequest,
    ItemLabels,
    MatrixCells,
    MatrixInfo,
)
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.widgets import distances_output  # noqa: F401 - summary of the input
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget, computed_with, machine_label
from orangecontrib.cloud.widgets.selection import Range

__all__ = [
    "ENUMERATION",
    "NO_LABELS",
    "CellsPage",
    "LabelsContextHandler",
    "OWCloudDistancesViewer",
    "PageLoader",
    "with_columns",
]

#: The indices of the first two choices of labels, as in Orange: none, and numbers from 1.
NO_LABELS, ENUMERATION = 0, 1


def with_columns(distances: CloudDistances, columns: list[str]) -> Table:
    """The cloud table that the distances come from, with only these features."""
    domain = distances.table.domain
    features = [domain[name] for name in columns]
    return distances.table.transform(Domain(features, domain.class_vars, domain.metas))


@dataclass(eq=False)
class CellsPage:
    """Some rows and columns of the matrix."""

    rows: Range
    columns: Range
    cells: MatrixCells
    #: The choice of labels that it has.
    labels: Any = None
    #: The colors of the labels, if they have some.
    row_colors: np.ndarray | None = None
    column_colors: np.ndarray | None = None

    def covers(self, rows: Range, columns: Range) -> bool:
        """Whether these rows and columns are on the page."""
        return all(
            page[0] <= wanted[0] and wanted[1] <= page[1]
            for page, wanted in ((self.rows, rows), (self.columns, columns))
        )

    def color_labels(self, var: Variable) -> None:
        """Color the labels by the values of ``var``, as Orange does."""
        self.row_colors = _colors(var, self.cells.row_labels)
        self.column_colors = _colors(var, self.cells.column_labels)


def _colors(var: Variable, labels: ItemLabels | None) -> np.ndarray | None:
    if labels is None or labels.values is None:
        return None
    if var.is_discrete:
        return var.palette.values_to_qcolors(labels.values)
    return var.palette.values_to_qcolors(labels.values, *(labels.span or (0, 1)))


class PageLoader(QObject, ConcurrentMixin):
    """Asks the machine for the pages of a matrix, on a thread of its own: this doesn't
    stop a job of the widget, nor the other way round."""

    loaded = Signal(object)  #: a :class:`CellsPage`
    failed = Signal(object)  #: the exception

    def __init__(self, parent: OWCloudBaseWidget):
        super().__init__(parent)
        ConcurrentMixin.__init__(self)

    def load(self, distances: CloudDistances, request: CellsRequest, labels: Any) -> None:
        """Ask for a page, with this choice of ``labels``. The widget must be connected."""
        widget, session = self.parent(), self.parent().session
        client, machine_id = session.client, session.handle and session.handle.machine_id

        def work(state: TaskState) -> CellsPage:
            with client.giving_up_when(state.is_interruption_requested), reading_matrix():
                cells = client.distance_cells(distances.resolve(machine_id), request)
            return CellsPage(request.rows, request.columns, cells, labels)

        self.start(work)
        widget.end_before_closing(self.task)

    def on_done(self, result: CellsPage) -> None:
        self.loaded.emit(result)

    def on_exception(self, ex: Exception) -> None:
        self.failed.emit(ex)

    def on_partial_result(self, result: Any) -> None:
        """There are none."""


class LabelsContextHandler(ContextHandler):
    """Remembers the settings for distances whose items have the same labels to choose from,
    as Orange's Distance Map does for data with the same columns."""

    def new_context(self, names: list[str]) -> Any:  # pylint: disable=arguments-differ
        """A context for the labels with these ``names``."""
        context = super().new_context()
        context.names = list(names)
        return context

    def match(self, context: Any, names: list[str]) -> int:  # pylint: disable=arguments-differ
        """Whether ``context`` is for the labels with these ``names``."""
        return self.PERFECT_MATCH if context.names == list(names) else self.NO_MATCH


class OWCloudDistancesViewer(OWCloudBaseWidget, openclass=True):
    """Base class of the widgets that show distances (see the module's documentation)."""

    class Inputs:
        distances = Input(
            "Distances", CloudDistances, doc="Distances kept on the machine (Cloud Distances)."
        )

    class Error(OWCloudBaseWidget.Error):
        empty_matrix = Msg("Distance matrix is empty.")
        not_symmetric = Msg("Distance matrix is not symmetric.")
        infinite = Msg(
            "Some distances are infinite, so there is no picture of them. They come from infinite "
            "or very large values in a feature, or from 1/X of a distance of 0. Cloud Distance "
            "Matrix shows them."
        )

    settingsHandler = LabelsContextHandler()
    annotation_idx: int = ContextSetting(NO_LABELS)

    #: The fewest items whose distances the widget shows.
    LEAST_ITEMS = 1
    #: Whether to show Orange's Distance Matrix's first choice of labels for new data.
    CHOOSES_LABEL = False
    #: Whether the widget shows any matrix. Else it needs a symmetric one without infinite
    #: distances.
    SHOWS_ANY = False

    def __init__(self):
        super().__init__()
        self.distances: CloudDistances | None = None
        #: What the machine says of all distances.
        self.matrix_info: MatrixInfo | None = None
        #: Objects on the machine to delete at the next run: (machine ID, object ID).
        self._stale: list[tuple[str | None, str]] = []
        self.loader = PageLoader(self)
        self.loader.loaded.connect(self._page_loaded)
        self.loader.failed.connect(self._page_failed)
        #: Whether the last page couldn't be fetched, and a message says so.
        self._page_error = False

    def add_label_choice(self, box: Any, **options: Any) -> None:
        """Add the choice of the labels to ``box``."""
        self.annot_combo = gui.comboBox(
            box, self, "annotation_idx", callback=self.labels_changed, contentsLength=12,
            searchable=True, **options,
        )  # fmt: skip
        self.annot_combo.setModel(VariableListModel())
        self._set_annotations([])

    def add_selection_label(self, box: Any) -> None:
        """Add a line to ``box`` that says how many items are selected."""
        self.selection_label = gui.widgetLabel(box, "")

    def show_n_selected(self, n_items: int) -> None:
        """Say how many items are selected."""
        axis = "rows" if self.distances is None else self.distances.axis
        number = f"{n_items:,}" if n_items else "No"
        self.selection_label.setText(f"{number} {axis[:-1] if n_items == 1 else axis} selected")

    def _set_annotations(self, columns: list[Variable | str]) -> None:
        self.annot_combo.model()[:] = ["None", "Enumeration", *columns]
        self.annotation_idx = NO_LABELS

    # ------------------------------------------------------------------
    # Input

    @Inputs.distances
    def set_distances(self, distances: CloudDistances | None) -> None:
        """Receive the Distances input."""
        self.cancel()
        self.closeContext()
        self._clear_cloud_messages()
        self.Error.clear()
        self.distances, self.matrix_info, self._page_error = distances, None, False
        self._set_annotations([])
        self.clear_view()
        if distances is not None and distances.n_items < self.LEAST_ITEMS:
            self.Error.empty_matrix()
        elif distances is not None:
            self.refresh()

    def on_cloud_connected(self) -> None:
        wait = self.is_shown or self.is_refused or self.task is not None
        if self.distances is not None and not wait:
            self.refresh()
        elif self._page_error:
            self.load_page()

    @property
    def is_refused(self) -> bool:
        """Whether the widget can't show these distances at all."""
        errors = self.Error.empty_matrix, self.Error.not_symmetric, self.Error.infinite
        return any(error.is_shown() for error in errors)

    @property
    def is_shown(self) -> bool:
        """Whether the distances are shown. Override for more than what is known of them."""
        return self.matrix_info is not None

    def clear_view(self) -> None:
        """Forget what is shown, and send nothing. Override."""

    def refresh(self) -> None:
        """Ask the machine for what new distances need. Override."""

    def set_info(self, info: MatrixInfo) -> bool:
        """New distances have arrived: offer their labels. Whether they can be shown."""
        self.matrix_info = info
        if not self.can_show(info):
            message = self.Error.infinite if info.symmetric else self.Error.not_symmetric
            message()
            return False
        columns = self._label_columns(info)
        self._set_annotations(columns)
        names = [column if isinstance(column, str) else column.name for column in columns]
        if self.CHOOSES_LABEL:
            known = info.label in names
            self.annotation_idx = 2 + names.index(info.label) if known else ENUMERATION
        self.openContext(names)
        return True

    def can_show(self, info: MatrixInfo) -> bool:
        """Whether the widget can show such distances."""
        return self.SHOWS_ANY or (info.symmetric and not info.infinite)

    def _label_columns(self, info: MatrixInfo) -> list[Variable | str]:
        """The columns of the table that can label the items. Override to leave some out."""
        if info.axis == "columns":
            return [ATTRIBUTE_NAMES]
        domain = self.distances.table.domain
        return [domain[name] for name in info.label_columns]

    # ------------------------------------------------------------------
    # Pages

    def load_page(self) -> None:
        """Ask for the part of the matrix, or the labels, that is missing. Override."""

    def show_page(self, page: CellsPage) -> None:
        """Show what :meth:`load_page` asked for. Override."""

    def ask_for(self, request: CellsRequest) -> None:
        """Fetch a page with the chosen labels, unless there is no machine."""
        if self.session.is_connected:
            self.loader.load(self.distances, request, self.annotation_idx)
        else:
            self._page_error = True  # asks again when it's back
            self.Error.not_connected()

    def _page_loaded(self, page: CellsPage) -> None:
        if self._page_error:
            self._page_error = False
            self._clear_cloud_messages()
        self.show_page(page)

    def _page_failed(self, ex: Exception) -> None:
        """Say why a page didn't come, until one does."""
        self.on_exception(ex)
        self._page_error = True

    # ------------------------------------------------------------------
    # Labels

    def labels_changed(self) -> None:
        """The user chose other labels."""
        if self.is_shown:
            self.load_page()

    @property
    def label(self) -> Variable | str | None:
        """The column that labels the items, if one does."""
        if self.annotation_idx <= ENUMERATION:
            return None
        return self.annot_combo.model()[self.annotation_idx]

    def label_request(self) -> dict[str, Any]:
        """What a :class:`CellsRequest` says for the chosen labels."""
        label = self.label
        if label is None:
            return {"numbers": self.annotation_idx == ENUMERATION}
        return {"labels": label if isinstance(label, str) else label.name}

    # ------------------------------------------------------------------

    def onDeleteWidget(self) -> None:
        self.loader.cancel()
        super().onDeleteWidget()

    def take_stale(self) -> list[str]:
        """The IDs of the objects on this machine that can go now."""
        handle = self.session.handle
        machine_id = handle.machine_id if handle is not None else None
        stale = [i for m, i in self._stale if m == machine_id]
        self._stale = []
        return stale

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        if runtime is None:  # no job: the machine only looked something up
            return f"Distances from {machine_label(info, handle)}."
        cost = self.cloud_cost_text(handle)
        text = computed_with(None, handle, runtime)  # short: the versions computed nothing new
        return f"{text} {cost}" if cost else text
