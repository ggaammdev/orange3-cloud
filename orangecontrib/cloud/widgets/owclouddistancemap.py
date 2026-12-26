"""Cloud Distance Map: a matrix that stays on the machine as an image, as Orange's
Distance Map shows it.

Up to :data:`MOST_DRAWN` rows, the image has a cell for each distance. Of more, the machine
averages blocks of distances, so that every one counts, and the widget says how many each
cell stands for. The colors belong to what is drawn: they go from 0, or the least cell if that
is negative, to the largest cell.

The rows and columns are in the order of the matrix, or in that of a clustering, which the
machine finds as Orange's widget does (an ``order_distances`` job). It needs memory next to
the matrix, which is checked before it starts. The order stays on the machine, and the
widget keeps its ID for these distances: a request for cells, or the recipe of a selection,
names positions in it. So a selection of a few cells holds all rows that they stand for,
and is still only two ranges of positions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from AnyQt.QtCore import QSize, Qt
from Orange.data import Table
from Orange.data.domain import filter_visible
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils import colorpalettes, itemmodels
from Orange.widgets.utils.colorgradientselection import ColorGradientSelection
from Orange.widgets.utils.signals import AttributeList
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.utils.heatmap import GradientColorMap
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.client.providers.base import MachineType
from orangecontrib.cloud.client.providers.sizes import DISK_DEFAULT_GB
from orangecontrib.cloud.data.cloud_distances import (
    CloudDistances,
    DistancesTooLargeError,
    check_linkage_memory,
    reading_matrix,
)
from orangecontrib.cloud.gui.machine_size import SizeNeed, size_hints
from orangecontrib.cloud.protocol.distances import (
    MAX_ORDERED_LEAVES,
    CellsRequest,
    MatrixCells,
    MatrixInfo,
    TreeTop,
)
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.recipes.selection import Mark, RowsAt, RowsAtOrder
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.distance_map import DistanceMapView, MapImage
from orangecontrib.cloud.widgets.distances_viewer import (
    ENUMERATION,
    NO_LABELS,
    CellsPage,
    OWCloudDistancesViewer,
    with_columns,
)
from orangecontrib.cloud.widgets.selection import (
    Range,
    SelectionOutputs,
    annotated_rows,
    annotation,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["MOST_DRAWN", "OWCloudDistanceMap"]

#: Up to this many items each distance is a cell of the map, and of more there are at most
#: as many blocks: about as many as a large screen has pixels for.
MOST_DRAWN = 1000
#: The linkage of the machine's ``order_distances`` job, Orange's for this widget.
LINKAGE = "average"


@dataclass(eq=False)
class _Order:
    """The order of the items by a clustering."""

    object_id: str  #: the order on the machine
    machine_id: str | None
    digest: str  #: the same for the same order
    tree: TreeTop
    items: np.ndarray | None  #: the columns' indices, between columns


@dataclass(eq=False)
class _Map:
    """What is drawn."""

    info: MatrixInfo
    order: _Order | None = None
    block: int = 1
    cells: MatrixCells | None = None

    @property
    def key(self) -> tuple[int, str, str | None]:
        """Says what the positions of a selection are positions of."""
        digest = None if self.order is None else self.order.digest
        return self.info.n_items, self.info.axis, digest


def _ordered(
    task: CloudTask, distances: CloudDistances, leaves: bool, sizes: list[MachineType]
) -> _Order:
    """Have the machine order the items by clustering them (worker thread). ``sizes``:
    the machine sizes to suggest if that doesn't fit."""
    task.set_status("Checking the machine's memory")
    check_linkage_memory(distances, LINKAGE, task.client.info(), sizes)
    inputs = {"distances": distances.resolve(task.machine_id)}
    params = {"ordered_leaves": leaves, "merges": MOST_DRAWN}
    result = task.run_job(JobKind.ORDER_DISTANCES, inputs, params)
    order_id, tree_id = (result.objects[name].id for name in ("order", "tree"))
    task.set_status("Fetching the tree")
    tree = task.get_object(tree_id)
    task.free([tree_id])
    items = task.get_object(order_id) if distances.axis == "columns" else None
    return _Order(order_id, task.machine_id, result.values["digest"], tree, items)


class OWCloudDistanceMap(SelectionOutputs, OWCloudDistancesViewer):
    """Show distances that stay on the machine as an image."""

    name = "Cloud Distance Map"
    description = "Show the distances of a matrix on the cloud machine as an image."
    icon = "icons/CloudDistanceMap.svg"
    category = sections.UNSUPERVISED
    priority = 1200
    keywords = "cloud distance map, visualize distances"

    LEAST_ITEMS = 2
    NoOrdering, Clustering, OrderedClustering = 0, 1, 2

    class Outputs(SelectionOutputs.Outputs):
        features = Output("Features", AttributeList, dynamic=False)

    class Information(OWCloudDistancesViewer.Information):
        averages = Msg("{}")
        no_ordered_leaves = Msg(
            "Clustering with ordered leaves is only for up to {:,} {}, because it takes too "
            "long for more, so the map is sorted by Clustering."
        )

    sorting: int = Setting(NoOrdering)
    palette_name: str = Setting(colorpalettes.DefaultContinuousPaletteName)
    color_low: float = Setting(0.0)
    color_high: float = Setting(1.0)
    #: What the positions are of (``_Map.key``), and those of the selected rows and columns
    #: of the map; ``None`` for no selection.
    selection: tuple[tuple, Range, Range] | None = Setting(None, schema_only=True)

    graph_name = "grid_widget"

    def __init__(self):
        super().__init__()
        self._map: _Map | None = None
        #: The orders of these distances on the machine, by ``sorting``.
        self._orders: dict[int, _Order] = {}
        #: What "Features" has sent last.
        self._features: AttributeList | None = None
        self._add_controls()
        self.view = DistanceMapView(self._color_map())
        self.grid_widget = self.view.grid_widget
        self.mainArea.layout().addWidget(self.view)
        self._update_texts()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Info")
        self.info_label = gui.widgetLabel(box, "")
        self.add_selection_label(box)
        self.sorting_combo = gui.comboBox(
            self.controlArea, self, "sorting", box="Element Sorting",
            items=["None", "Clustering", "Clustering with ordered leaves"],
            callback=self._sorting_changed,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Colors")
        self.color_choice = choice = ColorGradientSelection(
            thresholds=(self.color_low, self.color_high)
        )
        model = itemmodels.ContinuousPalettesModel(parent=self)
        choice.setModel(model)
        choice.setCurrentIndex(max(0, choice.findData(self.palette_name, model.KeyRole)))
        choice.activated.connect(self._colors_changed)
        choice.thresholdsChanged.connect(self._colors_changed)
        box.layout().addWidget(choice)
        box = gui.vBox(self.controlArea, "Annotations")
        self.add_label_choice(box)
        self.annotation_note = gui.widgetLabel(box, "")
        gui.rubber(self.controlArea)
        self.add_send_button()

    def sizeHint(self) -> QSize:
        return QSize(1000, 700)

    # ------------------------------------------------------------------
    # The map

    @property
    def is_shown(self) -> bool:
        return self._map is not None

    def still_used(self) -> set[str]:
        """The orders, which the outputs name too."""
        return {order.object_id for order in self._orders.values()}

    def clear_view(self) -> None:
        self._orders = {}
        size_hints().set(self, None)
        self._clear_map()
        self.commit.now()

    def _clear_map(self) -> None:
        self.loader.cancel()
        self._map = None
        self.view.clear_map()
        self.Information.clear()
        self._update_texts()

    def _sorting_changed(self) -> None:
        selected = bool(self.ranges)
        self._clear_map()
        if selected:  # the map may not come, and then nothing is selected
            self.commit.deferred()
        if self.distances is not None and not self.is_refused:
            self.refresh()

    def _limit_sorting(self) -> None:
        """Offer ordered leaves only for as many items as Orange does."""
        distances = self.distances
        fits = distances.n_items <= MAX_ORDERED_LEAVES
        item = self.sorting_combo.model().item(self.OrderedClustering)
        enabled = Qt.ItemFlag.ItemIsEnabled
        item.setFlags(item.flags() | enabled if fits else item.flags() & ~enabled)
        if not fits and self.sorting == self.OrderedClustering:
            self.sorting = self.Clustering
            self.Information.no_ordered_leaves(MAX_ORDERED_LEAVES, distances.axis)

    def refresh(self) -> None:
        """Get the map in the chosen order."""
        self._limit_sorting()
        size_hints().set(self, None)
        distances, sorting = self.distances, self.sorting
        known = self._orders.get(sorting)
        _, sizes = self.size_choices()

        def work(task: CloudTask) -> _Map:
            object_id = distances.resolve(task.machine_id)
            task.set_status("Reading the distances")
            with reading_matrix():
                info = task.client.distance_matrix(object_id)
                if not self.can_show(info):
                    return _Map(info)
                order = known
                if order is None and sorting != self.NoOrdering:
                    leaves = sorting == self.OrderedClustering
                    order = _ordered(task, distances, leaves, sizes)
                n = info.n_items
                block = -(-n // MOST_DRAWN)
                task.set_status("Reading the distances")
                request = CellsRequest(
                    rows=(0, n), columns=(0, n), block=block, order=order and order.object_id
                )
                return _Map(info, order, block, task.client.distance_cells(object_id, request))

        self.run_cloud(work, on_done=lambda drawn: self._show_map(drawn, sorting))
        self._update_texts()

    def _show_map(self, drawn: _Map, sorting: int) -> None:
        """Draw a new map, with the selection if it is of the same positions."""
        is_new = self.matrix_info is None
        if is_new and not self.set_info(drawn.info):
            return
        self._map = drawn
        if drawn.order is not None:
            self._orders[sorting] = drawn.order
        image = MapImage(drawn.cells.cells, drawn.info.n_items, drawn.block)
        self.view.show_map(image, None if drawn.order is None else drawn.order.tree)
        self._show_colors()
        saved = self.selection
        if saved is not None and tuple(saved[0]) == drawn.key:
            image.select((tuple(saved[1]), tuple(saved[2])))
        self._keep_selection()
        image.selectionChanged.connect(self._selected)
        self._say_averages()
        self._update_texts()
        self.load_page()
        if is_new:
            self.commit.now()
        else:
            self.commit.deferred()

    def _say_averages(self) -> None:
        """Say how many distances a cell stands for, and what the colors belong to."""
        block, info = self._map.block, self._map.info
        low, high = self._span
        ends = f"0 to the largest average, {high:.4g}"
        if low < 0:
            ends = f"the least average, {low:.4g}, to the largest, {high:.4g}"
        self.Information.averages(
            f"Each cell of the map is the average of the {block * block:,} distances between "
            f"{block:,} {info.axis} and {block:,} {info.axis} (fewer at the end). The colors "
            f"go from {ends}. The largest distance is {info.largest:.4g}.",
            shown=block > 1,
        )

    # ------------------------------------------------------------------
    # Colors

    @property
    def _span(self) -> tuple[float, float]:
        """What the colors go from and to, of what is drawn: distances or averages. In Orange
        they always start at 0, so all negative distances look the same."""
        if self._map is None:
            return 0.0, 1.0
        cells = self._map.cells.cells
        return min(0.0, float(cells.min())), max(0.0, float(cells.max()))

    def _color_map(self) -> GradientColorMap:
        palette = self.color_choice.currentData()
        thresholds = self.color_low, max(self.color_low, self.color_high)
        return GradientColorMap(palette.lookup_table(), thresholds, span=self._span)

    def _colors_changed(self) -> None:
        self.palette_name = self.color_choice.currentData().name
        self.color_low, self.color_high = self.color_choice.thresholds()
        self._show_colors()

    def _show_colors(self) -> None:
        self.view.set_colors(self._color_map())

    # ------------------------------------------------------------------
    # Labels

    def _label_columns(self, info: MatrixInfo) -> list:
        """As in Orange, without the hidden columns that aren't metas."""
        columns = super()._label_columns(info)
        if info.axis == "columns":
            return columns
        shown = {*filter_visible(columns), *self.distances.table.domain.metas}
        return [column for column in columns if column in shown]

    def load_page(self) -> None:
        """Ask for the labels, and without any for the numbers of the items, which the
        tooltips show."""
        n, order = self._map.info.n_items, self._map.order
        labels = self.label_request() if self.annotation_idx != NO_LABELS else {"numbers": True}
        request = CellsRequest(
            rows=(0, n), columns=(0, 0), block=self._map.block,
            order=order and order.object_id, **labels,
        )  # fmt: skip
        self.ask_for(request)

    def show_page(self, page: CellsPage) -> None:
        """Write the labels beside the map if each cell is one distance."""
        texts = page.cells.row_labels.texts
        chosen, large = page.labels != NO_LABELS, self._map.block > 1
        self.view.image.texts = texts
        self.view.set_labels(texts if chosen and not large else None)
        note = f"(over {MOST_DRAWN:,} {self._map.info.axis}: in the tooltips)"
        self.annotation_note.setText(note if chosen and large else "")

    # ------------------------------------------------------------------
    # The selection

    def _selected(self) -> None:
        """The user changed the selection."""
        self._keep_selection()
        self.commit.deferred()

    def _keep_selection(self) -> None:
        selected = self.view.image.selected()
        self.selection = None if selected is None else (self._map.key, *selected)
        self.show_n_selected(sum(stop - start for start, stop in self.ranges))

    @property
    def ranges(self) -> list[Range]:
        """The positions of the items that are in the selected rows or columns of the map,
        as ranges in its order."""
        if self._map is None or self.selection is None:
            return []
        positions = [np.arange(*selected) for selected in self.selection[1:]]
        return to_ranges(np.unique(np.concatenate(positions)))

    def _marks(self) -> list[Mark]:
        """The selected rows of the cloud table."""
        ranges, order = self.ranges, self._map.order
        if not ranges:
            return []
        rows = RowsAt(ranges) if order is None else RowsAtOrder(ranges, order.object_id)
        return [(1, rows)]

    def _selected_columns(self) -> list[str]:
        """The names of the selected columns, in the order of the table."""
        if not self.ranges or self._map.info.axis == "rows":
            return []
        positions = np.concatenate([np.arange(*selected) for selected in self.ranges])
        order = self._map.order
        columns = positions if order is None else order.items[positions]
        return [self.distances.labels[i] for i in np.sort(columns)]

    # ------------------------------------------------------------------
    # Outputs

    def selected_table(self) -> Table | None:
        """The selected rows, or all rows with only the selected features."""
        if not self.ranges:
            return None
        columns = self._selected_columns()
        if columns:
            return with_columns(self.distances, columns)
        n_rows = sum(stop - start for start, stop in self.ranges)
        return selected_rows(self.distances.table, self._marks(), n_rows=n_rows)

    def annotated_table(self) -> Table | None:
        """All rows, with the selected ones marked; nothing between columns."""
        if self._map is None or self._map.info.axis == "columns":
            return None
        return annotated_rows(self.distances.table, [annotation(self._marks())])

    def send_outputs(self) -> None:
        super().send_outputs()
        columns = self._selected_columns()
        domain = self.distances.table.domain if columns else None
        features = AttributeList([domain[name] for name in columns]) if columns else None
        if features != self._features:
            self._features = features
            self.Outputs.features.send(features)

    # ------------------------------------------------------------------

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        if isinstance(ex, DistancesTooLargeError):
            # The Cloud settings' size picker suggests a machine that fits.
            need = SizeNeed(ex.needed_bytes, ex.needed_bytes, DISK_DEFAULT_GB, self.name)
            size_hints().set(self, need)
        self._update_texts()

    def _update_texts(self) -> None:
        distances, info = self.distances, self.matrix_info
        if distances is None:
            text = "No distances."
        elif self._map is None:
            text = "Reading the distances…" if self.task is not None else "Not shown."
        else:
            text = f"{distances.metric} distances\nbetween {info.n_items:,} {info.axis}"
        self.info_label.setText(text)
        if self._map is None:
            self.show_n_selected(0)

    def send_report(self) -> None:
        """Report the map, as Orange's Distance Map does."""
        annotation_name = self.annot_combo.currentText()
        if self.annotation_idx <= ENUMERATION:
            annotation_name = annotation_name.lower()
        self.report_items(
            (
                ("Sorting", self.sorting_combo.currentText().lower()),
                ("Annotations", annotation_name),
            )
        )
        if self._map is not None:
            self.report_plot()
            if self._map.block > 1:
                self.report_caption(str(self.Information.averages))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDistanceMap).run()
