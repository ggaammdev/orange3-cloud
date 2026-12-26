"""Cloud Self-Organizing Map: Orange's Self-Organizing Map for a cloud table, trained with all its
rows on the machine.

A ``som`` job trains the map and leaves on the machine in which cell each row is. Its answer has
the number of rows in each cell. A second job, ``som_colors``, counts the values of the column
that colours the map in each cell, so another colour doesn't train the map again
(``server/ops/som.py``). The selection, the shapes and their size need no job at all.

The outputs are recorded steps that name the map and the selected cells
(:class:`~orangecontrib.cloud.protocol.recipes.map_cells.MapRows`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from AnyQt.QtCore import Qt, QTimer
from AnyQt.QtGui import QColor, QKeyEvent
from AnyQt.QtWidgets import QGraphicsItem
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting

# Not its widget class: Orange would register it again, as this module's widget.
from Orange.widgets.unsupervised import owsom
from Orange.widgets.utils.colorpalettes import BinnedContinuousPalette, Palette
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.localization import pl
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, recorded
from orangecontrib.cloud.protocol.jobs import JobKind, SOMColorsParams, SOMParams
from orangecontrib.cloud.protocol.recipes.map_cells import MapRows
from orangecontrib.cloud.protocol.self_organizing_map import (
    LARGEST_SIDE,
    SMALLEST_SIDE,
    CellColors,
    MapGrid,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.finding import LONG_RUNTIME_TEXT, KeepsFound
from orangecontrib.cloud.widgets.map_view import MISSING_NAME, ROWS_COLOR, MapView, counts_text
from orangecontrib.cloud.widgets.plots import MAX_GROUPS
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotation,
    count_text,
    group_names,
)
from orangecontrib.cloud.widgets.step import RandomSeed
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import ViewerResult

__all__ = ["OWCloudSelfOrganizingMap"]

PCA, RANDOM, REPLICABLE = range(3)
#: The largest circle's share of its cell.
CIRCLE = 0.8


class _Trained(NamedTuple):
    """A map on the machine, and the values of the job that trained it."""

    object_id: str
    machine_id: str | None
    params: SOMParams
    values: dict[str, Any]

    @property
    def grid(self) -> MapGrid:
        """The cells."""
        return MapGrid(self.values["size_x"], self.values["size_y"], self.params.hexagonal)

    @property
    def key(self) -> tuple:
        """Says which map this is: the same table and settings give the same one again."""
        given = self.params.initialization, self.params.seed, self.values["rows"]
        return (*self.grid, *given)


def bin_names(binning: Any) -> list[str]:
    """The names of a numeric column's bins, as in Orange's widget. The bins of a few different
    times have no label for their last end, so there Orange's leaves out a bin."""
    n_bins = len(binning.thresholds) - 1
    if n_bins == 1:  # a single value
        return list(binning.labels[:1])
    labels, short_labels = binning.labels[1:n_bins], binning.short_labels[1:n_bins]
    between = [f"{x} - {y}" for x, y in zip(labels[:-1], short_labels[1:], strict=True)]
    return [f"< {labels[0]}", *between, f"≥ {labels[-1]}"]


class OWCloudSelfOrganizingMap(RandomSeed, KeepsFound, OWCloudSelectionViewer):
    """A self-organizing map of all rows of a cloud table."""

    name = "Cloud Self-Organizing Map"
    description = (
        "A self-organizing map of a cloud table, trained with all its rows: rows that are alike "
        "are in the same cell or in cells next to each other."
    )
    icon = "icons/CloudSelfOrganizingMap.svg"
    category = sections.UNSUPERVISED
    priority = 3160
    keywords = "cloud self-organizing map, som, kohonen"

    class Error(OWCloudSelectionViewer.Error):
        no_numeric_variables = Msg("Data contains no numeric columns.")

    class Warning(OWCloudSelectionViewer.Warning):
        ignoring_disc_variables = Msg("SOM ignores categorical variables.")
        single_attribute = Msg("Data contains a single numeric column.")
        missing_values = Msg("{:,} data {} with undefined value(s) {} not shown.")
        missing_colors = Msg("Some data instances have undefined value of '{}'.")
        no_defined_colors = Msg("'{}' has no defined values.")
        long_runtime = Msg(LONG_RUNTIME_TEXT)

    class Information(OWCloudSelectionViewer.Information):
        modified = Msg(
            'The parameter settings have been changed. Press "Start" to rerun with the new '
            "settings."
        )
        stopped = Msg('Stopped. Press "Start" to train the map with these settings.')
        batch = Msg(
            "Orange's algorithm looks at one row after the other, which takes too long for this "
            "table. The map comes from the batch algorithm, which looks at all rows in each step."
        )

    # Orange's Self-Organizing Map's settings, except for the selection.
    auto_dimension: bool = Setting(True)
    size_x: int = Setting(10)
    size_y: int = Setting(10)
    hexagonal: int = Setting(1)
    initialization: int = Setting(PCA)
    attr_color = ContextSetting(None)
    size_by_instances: bool = Setting(True)
    pie_charts: bool = Setting(False)
    #: Which map it is (:attr:`_Trained.key`), and pairs of a selected cell's number and its
    #: group (1, 2, ...); ``None`` for no selection.
    selection: tuple[tuple, list[tuple[int, int]]] | None = Setting(None, schema_only=True)

    graph_name = "view"  # QGraphicsView

    def __init__(self):
        super().__init__()
        self.for_new_data = True  # for RandomSeed
        #: The group of each cell of the map; 0: not selected.
        self.groups = np.empty(0, dtype=int)
        #: The workflow's selection, until its map arrives.
        self._saved_selection = self.selection
        #: Whether the task that runs trains a map, and whether the user stopped the last one.
        self._training = self._stopped = False
        #: The settings of the map that is there or in work (:meth:`_settings`).
        self._used_settings: tuple | None = None
        #: The maps that the outputs need, by the outputs' names: not always :attr:`found`,
        #: if they wait for "Send Selection".
        self._sent_maps: dict[str, str] = {}
        self._add_controls()
        self.view = MapView()
        self.view.selection_changed.connect(self._select)
        self.view.selection_moved.connect(self._move_selection)
        self.mainArea.layout().addWidget(self.view)
        self.selection_label = gui.widgetLabel(self.buttonsArea, count_text(0))
        self.add_send_button()
        self._show_state()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, box="SOM")
        shape = gui.comboBox(box, self, "", items=("Hexagonal grid", "Square grid"))
        shape.setCurrentIndex(1 - self.hexagonal)
        shape.activated.connect(self._shape_changed)
        self.shape_combo = shape
        box2 = gui.indentedBox(box, 10)
        gui.checkBox(
            box2, self, "auto_dimension", "Set dimensions automatically",
            callback=self._auto_dimension_changed,
        )  # fmt: skip
        self.manual_box = row = gui.hBox(box2)
        options = {
            "minv": SMALLEST_SIDE, "maxv": LARGEST_SIDE, "step": 5,
            "alignment": Qt.AlignmentFlag.AlignRight, "callback": self._settings_changed,
        }  # fmt: skip
        gui.spin(row, self, "size_x", **options)
        gui.widgetLabel(row, "×")
        gui.spin(row, self, "size_y", **options)
        gui.rubber(row)
        row.setEnabled(not self.auto_dimension)
        gui.comboBox(
            box, self, "initialization", callback=self._settings_changed,
            items=("Initialize with PCA", "Random initialization", "Replicable random"),
        )  # fmt: skip
        self.run_button = gui.button(box, self, "Start", callback=self._start_or_stop)

        box = gui.vBox(self.controlArea, "Color")
        model = DomainModel(placeholder="(Same color)", valid_types=DomainModel.PRIMITIVE)
        self.add_column_choice(box, "attr_color", model, callback=self._color_changed)
        gui.checkBox(box, self, "pie_charts", "Show pie charts", callback=self.redraw)
        gui.checkBox(
            box, self, "size_by_instances", "Size by number of instances", callback=self.redraw
        )
        gui.rubber(self.controlArea)

    # ------------------------------------------------------------------
    # The settings of the map

    def _settings(self) -> tuple:
        """The settings that the map depends on."""
        size = None if self.auto_dimension else (self.size_x, self.size_y)
        return self.hexagonal, size, self.initialization

    def _settings_changed(self) -> None:
        """As in Orange, the map waits for the user to press Start."""
        changed = self._settings() != self._used_settings
        self.Information.modified(shown=changed and self.run_button.isEnabled())

    def _shape_changed(self, index: int) -> None:
        self.hexagonal = 1 - index
        self._settings_changed()

    def _auto_dimension_changed(self) -> None:
        self.manual_box.setEnabled(not self.auto_dimension)
        if not self.auto_dimension:
            self.size_x, self.size_y = (5 * round(size / 5) for size in (self.size_x, self.size_y))
        elif self.found is not None:
            self.size_x, self.size_y, _ = MapGrid.for_rows(self.found.values["rows"], True)
        self._settings_changed()

    def _new_params(self) -> SOMParams:
        """The params to train a new map with, and new random numbers if the user wants them."""
        hexagonal, size, initialization = self._used_settings = self._settings()
        size_x, size_y = size or (None, None)
        return SOMParams(
            size_x=size_x,
            size_y=size_y,
            hexagonal=bool(hexagonal),
            initialization="pca" if initialization == PCA else "random",
            seed=self.draw_seed() if initialization == RANDOM else 0,
        )

    # ------------------------------------------------------------------
    # The data

    def clear_view(self) -> None:
        super().clear_view()
        self.Error.no_numeric_variables.clear()
        self.Warning.clear()
        self.Information.clear()
        self.forget_found()
        self.groups, self._stopped = np.empty(0, dtype=int), False
        self.selection = self._saved_selection

    def choose_columns(self, domain: Domain) -> None:
        self.attr_color = domain.class_var
        n_numeric = sum(var.is_continuous for var in domain.attributes)
        self.Error.no_numeric_variables(shown=not n_numeric)
        self.Warning.ignoring_disc_variables(shown=0 < n_numeric < len(domain.attributes))
        self.Warning.single_attribute(shown=n_numeric == 1)

    def _color_to_draw(self) -> Variable | None:
        """The column that colours the map. One with too many values doesn't: an error says so."""
        var = self.attr_color
        n_values = len(var.values) if var is not None and var.is_discrete else 0
        self.Error.too_many_groups(var, n_values, MAX_GROUPS, shown=n_values > MAX_GROUPS)
        return None if n_values > MAX_GROUPS else var

    def refresh(self) -> None:
        """Get what the view shows: the map, if there is none yet, and the colours."""
        if self.data is None or self.Error.no_numeric_variables.is_shown():
            self._show_state()
            return
        self._stopped = False
        data, color, trained = self.data, self._color_to_draw(), self.found
        column = None if color is None else data.domain.index(color)
        params = self._new_params() if trained is None else trained.params
        self.Information.stopped.clear()
        self._settings_changed()

        def work(task: CloudTask) -> ViewerResult:
            table_id = task.resolve(data)
            info, there = task.client.table_info(table_id), trained
            if (
                there is None
                or there.machine_id != task.machine_id
                or not task.has_object(there.object_id)
            ):
                task.send_partial(None)
                there = self._train(task, table_id, params)
                task.send_partial(there)
            colors = None
            if column is not None:
                inputs = {"data": table_id, "map": there.object_id}
                counted = SOMColorsParams(column=column).model_dump()
                colors = task.job_object(JobKind.SOM_COLORS, inputs, counted, "colors")
            return ViewerResult(info, {"map": there, "color": color, "colors": colors})

        started = self.fetch(work, self._show)
        self._show_state(training=started and trained is None)

    def _train(self, task: CloudTask, table_id: str, params: SOMParams) -> _Trained:
        """Train a map, in the worker thread."""
        task.set_status("Training the map with all rows")

        def takes(duration: str, values: dict[str, Any]) -> str:
            return f"Training the map with {values['rows']:,} rows takes {duration}"

        result = self.find(task, JobKind.SOM, {"data": table_id}, params, takes)
        return _Trained(result.objects["map"].id, task.machine_id, params, result.values)

    def on_partial_result(self, result: str | _Trained | None) -> None:
        """``None``: the training begins, also of a map that the machine has lost. Then how long
        it will take, and the trained map, which stays also if the colours fail."""
        if result is None:
            self._show_state(training=True)
        elif isinstance(result, str):
            self.Warning.long_runtime(result)
        else:
            self.found = result
            self._show_state()

    # ------------------------------------------------------------------
    # The maps on the machine

    def still_used(self) -> set[str]:
        return super().still_used().union(self._sent_maps.values())

    def sends_found(self) -> bool:
        return bool(self.still_used() - super().still_used())

    def send_nothing(self) -> None:
        self.commit.now()  # the result is gone already

    def run_again(self) -> None:
        self.refresh()

    # ------------------------------------------------------------------
    # Start and Stop

    def _show_state(self, training: bool = False) -> None:
        """Whether the machine trains a map, and so what the button does."""
        self._training = training
        self.run_button.setText("Stop" if training else "Start")
        numeric = self.data is not None and not self.Error.no_numeric_variables.is_shown()
        self.run_button.setEnabled(numeric)
        if not training:
            self.Warning.long_runtime.clear()

    def _start_or_stop(self) -> None:
        if self._training:
            self.show_nothing()
            self._stopped = True
            self.Information.stopped()
            return
        self.forget_found()
        self.for_new_data = False
        try:
            self.refresh()
        finally:
            self.for_new_data = True

    def cancel(self) -> None:
        super().cancel()
        self._show_state()

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._show_state()

    def _color_changed(self) -> None:
        """Count the values of another column, once there is a map."""
        if not self._training and not self._stopped:
            self.refresh()

    # ------------------------------------------------------------------
    # Drawing

    def _show(self, result: ViewerResult) -> None:
        """Draw a new result."""
        self.found = trained = result.stats["map"]
        if self.auto_dimension:
            self.size_x, self.size_y, _ = trained.grid
        saved, self._saved_selection = self._saved_selection or self.selection, None
        self.groups = np.zeros(trained.grid.n_cells, dtype=int)
        if saved is not None and tuple(saved[0]) == trained.key:
            for cell, group in saved[1]:
                self.groups[cell] = group
        missing = trained.values["missing"]
        self.Warning.missing_values(
            missing, pl(missing, "instance"), pl(missing, "is|are"), shown=missing > 0
        )
        self.Information.batch(shown=trained.values["batch"])
        self.replot()
        self._keep_selection()
        if result.stats["color"] != self._color_to_draw():  # chosen while the map was trained
            QTimer.singleShot(0, self._color_changed)

    @property
    def counts(self) -> np.ndarray:
        """The rows in each cell of the drawn map."""
        return np.array(self.result.stats["map"].values["counts"])

    def replot(self) -> None:
        """Draw the last result with the present options."""
        self.controls.pie_charts.setEnabled(self.attr_color is not None)
        self.Warning.missing_colors.clear()
        self.Warning.no_defined_colors.clear()
        if self.result is None:
            self.view.clear()
            return
        grid = self.result.stats["map"].grid
        if self.view.grid != grid:
            self.view.draw_grid(grid)
        color, colors = self.result.stats["color"], self.result.stats["colors"]
        if colors is not None and not colors.n_values:
            self.Warning.no_defined_colors(color.name)
            color = None
        counts = self.counts
        radii = CIRCLE / 2 * (counts / counts.max() if self.size_by_instances else counts > 0)
        cells = [(cell, radii[cell], int(counts[cell])) for cell in np.flatnonzero(counts).tolist()]
        if color is None:
            shapes, legend = self._plain_circles(cells), []
        else:
            shapes, legend = self._colored_shapes(cells, color, colors)
        self.view.draw_shapes(shapes)
        self.view.draw_legend(legend)
        self.view.draw_groups(self.groups)

    @staticmethod
    def _plain_circles(cells: list[tuple[int, float, int]]) -> dict[int, QGraphicsItem]:
        """Circles in one colour for cells, each with its radius and number of rows."""
        shapes = {}
        for cell, radius, n_rows in cells:
            shapes[cell] = circle = owsom.ColoredCircle(radius, ROWS_COLOR, 0)
            circle.setToolTip(f"{n_rows:,} {pl(n_rows, 'instance')}")
        return shapes

    def _colored_shapes(
        self, cells: list[tuple[int, float, int]], color: Variable, colors: CellColors
    ) -> tuple[dict[int, QGraphicsItem], list[tuple[str, QColor]]]:
        """Pie charts, or circles in the colour of the most frequent value, stronger if it is
        more frequent; and the names of the colours."""
        if color.is_discrete:
            palette: Palette = color.palette
            names = list(color.values)
        else:
            thresholds = colors.binning.thresholds
            palette = BinnedContinuousPalette.from_palette(color.palette, thresholds)
            names = bin_names(colors.binning)
        shades, shapes = list(palette.qcolors_w_nan), {}
        for cell, radius, n_rows in cells:
            counts = colors.of(cell)
            if self.pie_charts:
                shape = owsom.PieChart(counts / n_rows, radius, shades)
            else:
                # Gray if all values are missing, where Orange takes the first value's colour.
                most = int(counts[:-1].argmax()) if counts[:-1].any() else -1
                shape = owsom.ColoredCircle(radius, shades[most], counts[most] / n_rows)
            shape.setToolTip(counts_text([*names, MISSING_NAME], shades, counts))
            shapes[cell] = shape
        missing = bool((colors.values == colors.n_values).any())
        self.Warning.missing_colors(color.name, shown=missing and not self.pie_charts)
        return shapes, list(zip(names, shades, strict=False))

    # ------------------------------------------------------------------
    # The selection

    def _select(self, picked: np.ndarray, action: int) -> None:
        """The user marked cells, given by their columns and rows."""
        if not self.up_to_date:
            if self.view.grid is not None:
                self.view.draw_groups(self.groups)  # without the marks
            return
        picked, groups = picked[self.view.grid.places()], self.groups.copy()
        if action == MapView.SelectionSet:
            groups = picked.astype(int)
        elif action == MapView.SelectionRemove:
            groups[picked] = 0
        else:
            new = action == MapView.SelectionNewGroup
            groups[picked] = groups.max() + 1 if new else max(1, groups.max())
        self.groups = groups
        self.view.draw_groups(groups)
        self._keep_selection()
        self.commit.deferred()

    def _move_selection(self, event: QKeyEvent) -> None:
        """An arrow key moves the selection to the next cell, if at most one is selected."""
        if not self.up_to_date:
            return
        grid, key = self.view.grid, event.key()
        selected = np.flatnonzero(self.groups)
        if len(selected) > 1:
            return
        if len(selected):
            x, y = (int(places[selected[0]]) for places in grid.places())
            x += (key == Qt.Key.Key_Right) - (key == Qt.Key.Key_Left)
            y += (key == Qt.Key.Key_Down) - (key == Qt.Key.Key_Up)
        else:
            first = key in (Qt.Key.Key_Right, Qt.Key.Key_Down)
            x, y = (0, 0) if first else (grid.size_x - 1, grid.size_y - 1)
        y = min(max(y, 0), grid.size_y - 1)
        x = min(max(x, 0), grid.size_x - 1 - grid.hexagonal * (y % 2))
        picked = np.zeros(grid[:2], dtype=bool)
        picked[x, y] = True
        if not self.groups[grid.number(x, y)]:
            self._select(picked, MapView.SelectionSet)

    def _keep_selection(self) -> None:
        """Keep the selection as plain values, and say how many rows it has."""
        cells = np.flatnonzero(self.groups)
        pairs = list(zip(cells.tolist(), self.groups[cells].tolist(), strict=True))
        self.selection = (self.found.key, pairs) if pairs else None
        self.selection_label.setText(count_text(int(self.counts[cells].sum())))

    # ------------------------------------------------------------------
    # Outputs

    def _send(self, output: Output, table: Table | None) -> None:
        super()._send(output, table)
        self._sent_maps.pop(output.name, None)
        if table is not None:
            self._sent_maps[output.name] = table.ref.steps[-1][1].found

    def send_outputs(self) -> None:
        """Send the selection, and delete the map of the outputs before it."""
        super().send_outputs()
        self.delete_unused()

    def _table(self, all_rows: bool) -> RemoteTable | None:
        """The rows of the selected cells, or all rows in the map, with its columns."""
        trained: _Trained = self.result.stats["map"]
        counts = self.counts
        cells = np.flatnonzero((self.groups > 0) & (counts > 0))
        if not all_rows and not len(cells):
            return None
        groups = self.groups[cells]
        n_groups = int(groups.max(initial=0))
        name, values, codes = annotation([], n_groups)[1:]
        if not all_rows:  # as Orange's: also a single group has a name
            values, codes = tuple(group_names(n_groups)), (0, *range(n_groups))
        pairs = zip(cells.tolist(), groups.tolist(), strict=True)
        recipe = MapRows(trained.object_id, trained.grid, pairs, (name, values, codes), all_rows)
        n_rows = trained.values["rows"] if all_rows else int(counts[cells].sum())
        return recorded(self.data, recipe, recipe.domain(self.data.domain), n_rows)

    def selected_table(self) -> Table | None:
        return None if self.result is None else self._table(all_rows=False)

    def annotated_table(self) -> Table | None:
        return None if self.result is None else self._table(all_rows=True)

    def send_report(self) -> None:
        """Report the map, as Orange's Self-Organizing Map does."""
        if self.result is None:
            return
        self.report_plot()
        color = self.result.stats["color"]
        if color is not None:
            self.report_caption(f"Self-organizing map colored by '{color.name}'")

    def onDeleteWidget(self) -> None:
        self.view.clear()
        super().onDeleteWidget()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSelfOrganizingMap).run()
