"""Cloud Violin Plot: Orange's Violin Plot for a cloud table.

The machine computes each group's density curve and box from all rows
(``density``), and the widget scales and draws them as Orange's does. The values
of a table small enough to draw every row (at most :data:`~.plots.MAX_POINTS`)
come with them, for the density dots and lines. A range of values dragged over a
violin selects the group's rows with these values, which go on as cloud tables:
"Selected Data", and "Data" with the column "Selected". The machine counts them
(``regions``), and it also finds the order of the columns by relevance (``anova``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QRectF, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QGraphicsLineItem, QGraphicsPathItem, QGraphicsRectItem
from Orange.data import ContinuousVariable, Domain, Table, Variable
from Orange.data.filter import FilterContinuous, FilterDiscrete, Values
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owscatterplotgraph import AxisItem
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.recipes.selection import Mark
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest
from orangecontrib.cloud.widgets.plots import (
    MAX_POINTS,
    MousePlot,
    cosmetic_pen,
    draw_rectangle,
    set_labels,
    value_colors,
)
from orangecontrib.cloud.widgets.selection import (
    SHIFT,
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    selected_rows,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult, column_index

__all__ = ["OWCloudViolinPlot", "Violin", "violins"]

#: The kernels: the name in the widget and the machine's ``kernel``.
KERNELS = (("Normal", "gaussian"), ("Epanechnikov", "epanechnikov"), ("Linear", "linear"))
SCALES = ("Area", "Count", "Width")
AREA, COUNT, WIDTH = range(3)
#: The numbers of a box in the machine's answer.
BOX = ("low", "q25", "median", "q75", "high")
VERTICAL = 1
BLACK, WHITE = QColor(0, 0, 0), QColor(255, 255, 255)
NO_GROUP_COLOR = QColor(192, 192, 192)
SELECTION_PEN = QColor(255, 255, 100)
SELECTION_BRUSH = QColor(255, 255, 0, 100)
#: The place of the widest violin, and of a selection on it, in widths of that one.
PLACE_WIDTH, SELECTION_WIDTH = 1.25, 1.2
#: Orange draws a violin for any number of values; more than this take seconds, and
#: can't be told apart.
MAX_GROUPS = 1000
#: Pixels that the mouse has to move with its button down to select a range.
DRAG_PIXELS = 3

#: The selected values of a group: its name (``None`` without a column of groups),
#: the lowest and the highest one.
SelectedRange = tuple[str | None, float, float]


@dataclass
class Violin:
    """What is drawn for one group. ``box`` has the machine's numbers, none for a
    group without values. A group without two different values has no curve."""

    group: str | None
    color: QColor
    box: dict[str, float]
    x: np.ndarray = field(default_factory=lambda: np.empty(0))  #: values along the curve
    density: np.ndarray = field(default_factory=lambda: np.empty(0))  #: scaled: the half width
    values: np.ndarray = field(default_factory=lambda: np.empty(0))  #: of a small table

    @property
    def width(self) -> float:
        """The width at the widest place; 0 without a curve."""
        return 2 * float(self.density.max(initial=0))

    @property
    def extent(self) -> tuple[float, float] | None:
        """The lowest and the highest value that is drawn, if any."""
        if self.x.size:
            return float(self.x[0]), float(self.x[-1])
        return (self.box["low"], self.box["high"]) if self.box else None

    def density_at(self, values: np.ndarray) -> np.ndarray:
        """The half width of the drawn violin at ``values``."""
        return np.interp(values, self.x, self.density) if self.x.size else np.zeros(len(values))


def violins(groups: list[dict[str, Any]], var: Any, scale: int) -> list[Violin]:
    """The violins of the machine's ``groups``, the values of ``var`` or all rows
    without one. ``scale`` says what is the same for all of them: the area, the width
    per row, or the width."""
    names = [None] if var is None else var.values
    colors = [NO_GROUP_COLOR] if var is None else value_colors(var)
    drawn = []
    for name, color, group in zip(names, colors, groups, strict=False):
        violin = Violin(name, color, {key: group[key] for key in BOX if key in group})
        violin.values = group.get("values", violin.values)
        if "y" in group:
            y = group["y"]
            factor = {AREA: 1, COUNT: group["n"] / y.max(), WIDTH: 1 / y.max()}[scale]
            violin.x, violin.density = group["x"], y * factor
        drawn.append(violin)
    return drawn


@dataclass
class _Drag:
    """The mouse button is down over a violin."""

    violin: Violin
    start: tuple[float, float]
    kept: tuple[SelectedRange, ...]  #: with Shift, what was selected before
    selected: SelectedRange | None = None  #: once the mouse has moved


class OWCloudViolinPlot(OWCloudSelectionViewer):
    """Violin plots of a numeric column of a cloud table, computed on all rows."""

    name = "Cloud Violin Plot"
    description = "Violin plots of a numeric column of a cloud table, computed on all rows."
    icon = "icons/CloudViolinPlot.svg"
    priority = 62
    keywords = "cloud violin plot, violin, kernel, density"

    class Error(OWCloudSelectionViewer.Error):
        no_cont_features = Msg("Plotting requires a numeric feature.")
        not_enough_instances = Msg("Plotting requires at least two instances.")
        too_many_subgroups = Msg(
            f"'{{}}' has {{:,}} values, and at most {MAX_GROUPS:,} subgroups can be drawn. "
            "Choose another column, or merge its rare values with Cloud Categories."
        )

    # Orange's Violin Plot's settings, except for the selection.
    value_var = ContextSetting(None)
    order_by_importance = Setting(False)
    group_var = ContextSetting(None)
    order_grouping_by_importance = Setting(False)
    show_box_plot = Setting(True)
    show_strip_plot = Setting(False)
    show_rug_plot = Setting(False)
    order_violins = Setting(False)
    show_grid = Setting(False)
    orientation_index = Setting(VERTICAL)
    kernel_index = Setting(0)
    scale_index = Setting(AREA)
    #: A ``SelectedRange`` for each violin with one.
    selection: tuple[SelectedRange, ...] = ContextSetting((), schema_only=True)

    graph_name = "plot.plotItem"

    def __init__(self):
        super().__init__()
        #: The violins, in the order of the groups, and that in which they are drawn.
        self.violins: list[Violin] = []
        self.order: list[int] = []
        #: The width of a violin's place.
        self.place_width = PLACE_WIDTH
        #: How many rows are selected, as the machine counted them.
        self.n_selected = 0
        self._drag: _Drag | None = None
        self._selection_items: list[QGraphicsRectItem] = []
        self._add_controls()
        #: The columns' own order, for :meth:`_order_columns`.
        self._orders = {name: model.order for name, model in self._column_models.items()}

        self.plot = MousePlot()
        self.plot.setAntialiasing(True)
        self.plot.getPlotItem().setContentsMargins(10, 10, 10, 10)
        self.plot.setAxisItems({side: AxisItem(side) for side in ("bottom", "left")})
        self.plot.pressed.connect(self._plot_pressed)
        self.plot.dragged.connect(self._plot_dragged)
        self.plot.released.connect(self._plot_released)
        self.mainArea.layout().addWidget(self.plot)
        self._update_controls()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Variable")
        model = DomainModel(valid_types=ContinuousVariable, separators=False)
        self.add_column_choice(box, "value_var", model, callback=self._variables_changed)
        gui.checkBox(
            box, self, "order_by_importance", "Order by relevance to subgroups",
            tooltip="Order by ANOVA over the subgroups", callback=self.refresh,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Subgroups")
        self.add_group_choice(box, "group_var", callback=self._variables_changed)
        gui.checkBox(
            box, self, "order_grouping_by_importance", "Order by relevance to variable",
            tooltip="Order by ANOVA over the variable values", callback=self.refresh,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Display")
        gui.checkBox(box, self, "show_box_plot", "Box plot", callback=self.redraw)
        gui.checkBox(box, self, "show_strip_plot", "Density dots", callback=self.redraw)
        gui.checkBox(box, self, "show_rug_plot", "Density lines", callback=self.redraw)
        self.rows_label = gui.widgetLabel(
            box, f"No dots and lines: the table has more than {MAX_POINTS:,} rows."
        )
        gui.checkBox(box, self, "order_violins", "Order subgroups", callback=self.redraw)
        gui.checkBox(box, self, "show_grid", "Show grid", callback=self.redraw)
        gui.radioButtons(
            box, self, "orientation_index", ["Horizontal", "Vertical"], label="Orientation: ",
            orientation=Qt.Orientation.Horizontal, callback=self.redraw,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Density Estimation")
        gui.comboBox(
            box, self, "kernel_index", items=[name for name, _ in KERNELS], label="Kernel:",
            labelWidth=60, orientation=Qt.Orientation.Horizontal, callback=self.refresh,
        )  # fmt: skip
        gui.comboBox(
            box, self, "scale_index", items=SCALES, label="Scale:", labelWidth=60,
            orientation=Qt.Orientation.Horizontal, callback=self.redraw,
        )  # fmt: skip
        gui.rubber(self.controlArea)
        self.add_send_button()

    def _update_controls(self) -> None:
        """Enable the options that change something in this view."""
        grouped = self.group_var is not None or self.data is None
        self.controls.order_violins.setEnabled(grouped)
        self.controls.scale_index.setEnabled(grouped)
        small = self.result is None or self.result.info.n_rows <= MAX_POINTS
        self.controls.show_strip_plot.setEnabled(small)
        self.controls.show_rug_plot.setEnabled(small)
        self.rows_label.setHidden(small)

    # ------------------------------------------------------------------
    # The data and its columns

    def clear_view(self) -> None:
        super().clear_view()
        self.Error.no_cont_features.clear()
        self.Error.not_enough_instances.clear()
        self.Error.too_many_subgroups.clear()
        self.selection, self.n_selected, self._drag = (), 0, None
        for name, order in self._orders.items():
            self._column_models[name].order = order

    def choose_columns(self, domain: Domain) -> None:
        numeric = self._columns("value_var")
        self.value_var = numeric[0] if numeric else None
        self.Error.no_cont_features(shown=not numeric)

    def _columns(self, name: str) -> list[Variable]:
        """The columns that the setting ``name`` can have, in their own order."""
        domain, listed = self.data.domain, set(self._column_models[name])
        columns = (*domain.class_vars, *domain.metas, *domain.attributes)
        return [var for var in columns if var in listed]

    def _variables_changed(self) -> None:
        self.selection = ()
        self.refresh()

    def _order_columns(self, name: str, p_values: dict[Variable, float] | None) -> None:
        """List the columns for the setting ``name`` by their p-values, those without
        one last, or in their own order without ``p_values``."""
        model, chosen, order = self._column_models[name], getattr(self, name), self._orders[name]
        if p_values is not None:
            # Orange puts columns without a test after p = 1.
            columns = sorted(p_values, key=lambda var: np.nan_to_num(p_values[var], nan=2))
            order = (*(part for part in order if part is None), columns)
        if model.order != order:
            model.order = order
            model.set_domain(self.data.domain)
            setattr(self, name, chosen)

    # ------------------------------------------------------------------
    # The machine's numbers

    def refresh(self) -> None:
        self._update_controls()
        if self.data is None or self.value_var is None or self._refuse_subgroups():
            return
        domain = self.data.domain
        value, group = domain.index(self.value_var), column_index(domain, self.group_var)
        kernel = KERNELS[self.kernel_index][1]
        requests = {
            "density": StatsRequest(
                kind=StatsKind.DENSITY, columns=[value], group_by=group, kernel=kernel,
                values_up_to=MAX_POINTS,
            )
        }  # fmt: skip
        columns = {
            name: [domain.index(var) for var in self._columns(name)] for name in self._column_models
        }
        if self.order_by_importance and group is not None:
            requests["value_var"] = StatsRequest(
                kind=StatsKind.ANOVA, columns=columns["value_var"], other_columns=[group]
            )
        if self.order_grouping_by_importance and columns["group_var"]:
            requests["group_var"] = StatsRequest(
                kind=StatsKind.ANOVA, columns=[value], other_columns=columns["group_var"]
            )
        if regions := self._regions():
            requests["selection"] = StatsRequest(kind=StatsKind.REGIONS, regions=regions)
        self.fetch_stats(requests, self._show)

    def _refuse_subgroups(self) -> bool:
        """Show an error, and nothing else, for a column with too many values."""
        n_groups = 0 if self.group_var is None else len(self.group_var.values)
        refused = n_groups > MAX_GROUPS
        self.Error.too_many_subgroups(self.group_var, n_groups, shown=refused)
        if refused:
            self.cancel()
            self.result, self.up_to_date = None, False
            self.replot()
            self.send_results()
        return refused

    def _show(self, result: ViewerResult) -> None:
        """Show the machine's answers."""
        domain = self.data.domain
        for i, name in enumerate(("value_var", "group_var")):
            p_values = None
            if name in result.stats:
                p_values = {domain[pair[i]]: p for pair, p in result.stats[name]["p"].items()}
            self._order_columns(name, p_values)
        counts = result.stats["selection"]["counts"] if "selection" in result.stats else (0, 0)
        self.n_selected = int(counts[1])
        self.Error.not_enough_instances(shown=result.info.n_rows < 2)
        self._update_controls()
        self.replot()

    # ------------------------------------------------------------------
    # Plot

    def replot(self) -> None:
        """Draw the violins of the last result with the current options."""
        self.plot.clear()
        self.violins, self.order, self._selection_items = [], [], []
        if self.result is not None and self.result.info.n_rows >= 2:
            groups = self.result.column("density")["groups"]
            self.violins = violins(groups, self.group_var, self.scale_index)
        self.order = list(range(len(self.violins)))
        if self.order_violins and self.group_var is not None:
            # As in Orange, a group without values is where a median of 0 would be.
            medians = [violin.box.get("median", 0) for violin in self.violins]
            self.order = np.argsort(medians, kind="stable").tolist()
        self.place_width = PLACE_WIDTH * (max((v.width for v in self.violins), default=0) or 1)
        for violin, place in zip(self._ordered, self._places, strict=True):
            self._draw_violin(violin, place)
        self._set_axes()
        self._draw_selection(self.selection)

    @property
    def _ordered(self) -> list[Violin]:
        """The violins as they are drawn: from the left, or from the top."""
        return [self.violins[i] for i in self.order]

    @property
    def _places(self) -> np.ndarray:
        """The middles of the violins, on the axis of the groups."""
        step = self.place_width if self.vertical else -self.place_width
        return step * np.arange(len(self.order))

    @property
    def vertical(self) -> bool:
        """Whether the violins stand side by side."""
        return self.orientation_index == VERTICAL

    def _xy(self, across: Any, along: Any) -> tuple[Any, Any]:
        """x and y of a point ``across`` a violin and ``along`` its values."""
        return (across, along) if self.vertical else (along, across)

    def _draw_violin(self, violin: Violin, place: float) -> None:
        if violin.x.size:
            along = np.concatenate([violin.x, violin.x[::-1], violin.x[:1]])
            half = violin.density
            across = place + np.concatenate([half, -half[::-1], half[:1]])
            outline = QGraphicsPathItem(pg.arrayToQPath(*self._xy(across, along)))
            outline.setPen(cosmetic_pen(BLACK, 1))
            outline.setBrush(violin.color)
            self._add(outline)
        if self.show_rug_plot and violin.values.size:
            values = np.unique(violin.values)
            half = violin.density_at(values)
            across = place + np.column_stack([-half, half]).ravel()
            x, y = self._xy(across, np.repeat(values, 2))
            self._add(pg.PlotCurveItem(x, y, connect="pairs", pen=cosmetic_pen(BLACK, 1)))
        if self.show_box_plot and violin.box:
            self._draw_box(violin.box, place)
        if self.show_strip_plot and violin.values.size:
            # The places across the violin are Orange's: it always draws the same dots.
            half = violin.density_at(violin.values)
            across = place + np.random.RandomState(0).uniform(-half, half)
            x, y = self._xy(across, violin.values)
            brush = pg.mkBrush(violin.color.lighter(150))
            self._add(pg.ScatterPlotItem(x=x, y=y, size=5, brush=brush))

    def _draw_box(self, box: dict[str, float], place: float) -> None:
        for low, high, width in (("low", "high", 2), ("q25", "q75", 6)):
            ends = (*self._xy(place, box[low]), *self._xy(place, box[high]))
            line = QGraphicsLineItem(*ends)
            line.setPen(cosmetic_pen(BLACK, width))
            self._add(line)
        x, y = self._xy(place, box["median"])
        # Its outline shows it where all values are the same, and there is no box.
        self._add(pg.ScatterPlotItem(x=[x], y=[y], size=6, pen=BLACK, brush=WHITE))

    def _add(self, item: Any) -> None:
        """Add an item to the plot, whose range :meth:`_set_axes` sets."""
        self.plot.addItem(item, ignoreBounds=True)

    def _set_axes(self) -> None:
        along, across = ("left", "bottom") if self.vertical else ("bottom", "left")
        axis = self.plot.getAxis(along)
        axis.setLabel(self.value_var.name if self.value_var is not None else "")
        axis.use_time(self.value_var is not None and self.value_var.is_time)
        axis.setTicks(None)
        self.plot.getAxis("left").setWidth(None)
        self.plot.getAxis(across).setLabel(self.group_var.name if self.group_var else "")
        self.plot.getAxis(across).use_time(False)
        self.plot.getAxis(across).enableAutoSIPrefix(False)  # names, not numbers
        places = self._places.tolist()
        names = [violin.group or "" for violin in self._ordered]
        set_labels(self.plot, across, list(zip(places, names, strict=True)))
        self.plot.showGrid(**dict(zip("xy", self._xy(False, self.show_grid), strict=True)))
        extents = [violin.extent for violin in self.violins if violin.extent is not None]
        if extents:
            low, high = min(e[0] for e in extents), max(e[1] for e in extents)
            half = self.place_width / 2
            x, y = self._xy((min(places) - half, max(places) + half), (low, high))
            self.plot.setRange(xRange=x, yRange=y, padding=0.02)

    # ------------------------------------------------------------------
    # Selection

    def _draw_selection(self, selection: tuple[SelectedRange, ...]) -> None:
        for item in self._selection_items:
            self.plot.removeItem(item)
        self._selection_items = []
        width = self.place_width * SELECTION_WIDTH / PLACE_WIDTH
        places = {v.group: place for v, place in zip(self._ordered, self._places, strict=True)}
        for group, low, high in selection:
            if group in places:
                x, y = self._xy(places[group] - width / 2, low)
                rectangle = QRectF(x, y, *self._xy(width, high - low))
                pen = cosmetic_pen(SELECTION_PEN, 1)
                item = draw_rectangle(self.plot, rectangle, pen, SELECTION_BRUSH)
                self._selection_items.append(item)

    def _plot_pressed(self, x: float, y: float, modifiers: Qt.KeyboardModifier) -> None:
        """The button went down: without Shift, nothing stays selected."""
        if not self.up_to_date or not self.violins:
            return
        across, _ = self._xy(x, y)
        distance = across if self.vertical else -across
        place = int(np.clip(np.round(distance / self.place_width), 0, len(self.order) - 1))
        kept = self.selection if modifiers & SHIFT else ()
        self._drag = _Drag(self.violins[self.order[place]], (x, y), kept)
        self._draw_selection(kept)

    def _plot_dragged(self, x: float, y: float) -> None:
        """Select the values from where the button went down to here."""
        drag = self._drag
        if drag is None:
            return
        moved = np.subtract((x, y), drag.start)
        if drag.selected is None and max(np.abs(moved) / self._pixel()) < DRAG_PIXELS:
            return
        ends = sorted(self._xy(*point)[1] for point in (drag.start, (x, y)))
        drag.selected = (drag.violin.group, *ends)
        self._draw_selection(self._dragged_selection(drag))

    def _pixel(self) -> tuple[float, float]:
        """The size of a pixel in the plot's coordinates."""
        return self.plot.getViewBox().viewPixelSize()

    @staticmethod
    def _dragged_selection(drag: _Drag) -> tuple[SelectedRange, ...]:
        """What is selected: a violin has one range at most."""
        others = tuple(selected for selected in drag.kept if selected[0] != drag.violin.group)
        return (*others, drag.selected)

    def _plot_released(self) -> None:
        drag, self._drag = self._drag, None
        if drag is None:
            return
        selection = drag.kept if drag.selected is None else self._dragged_selection(drag)
        if selection == self.selection:
            return
        self.selection = selection
        if selection:
            self.refresh()  # the machine counts the rows, and then they are sent
        else:
            self.n_selected = 0
            self.commit.deferred()

    def _selected(self) -> list[SelectedRange]:
        """The selected ranges of the groups that the column still has."""
        names = [None] if self.group_var is None else self.group_var.values
        return [selected for selected in self.selection if selected[0] in names]

    def _regions(self) -> list[Region]:
        """The selected rows, for the machine to count them."""
        domain, regions = self.data.domain, []
        for name, low, high in self._selected():
            bounds = [(domain.index(self.value_var), low, high)]
            if self.group_var is not None:
                code = self.group_var.values.index(name)
                bounds.append((domain.index(self.group_var), code, code))
            regions.append(Region(group=1, bounds=bounds))
        return regions

    def _marks(self) -> list[Mark]:
        """The selected rows, for the outputs."""
        marks = []
        for name, low, high in self._selected():
            rows = [FilterContinuous(self.value_var, FilterContinuous.Between, low, high)]
            if self.group_var is not None:
                rows.append(FilterDiscrete(self.group_var, [name]))
            marks.append((1, Values(rows)))
        return marks

    def selected_table(self) -> Table | None:
        if self.result is None or not self.n_selected:
            return None
        return selected_rows(self.data, self._marks(), n_rows=self.n_selected)

    def annotated_table(self) -> Table | None:
        if self.data is None or self.result is None and self.value_var is not None:
            return None
        return annotated_rows(self.data, [annotation(self._marks())])

    def send_report(self) -> None:
        """Report the plot, as Orange's Violin Plot does."""
        if self.data is not None:
            self.report_plot()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudViolinPlot).run()
