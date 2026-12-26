"""Cloud Bar Plot: Orange's Bar Plot for a cloud table.

A bar for each row, so the widget fetches all rows of the table, and refuses one
with more than :data:`~.plots.MAX_POINTS`: Cloud Group By gives a small table of a
large one, and the user says how. It never draws a sample or an aggregate by itself.
Every option is then applied here, without asking the machine again. The rows of the
selected bars go on as cloud tables: "Selected Data", and "Data" with the column
"Selected".
"""

from __future__ import annotations

from collections.abc import Iterable
from html import escape
from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QPointF, QRectF, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QApplication, QToolTip
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    Variable,
)
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils import instance_tooltip
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owscatterplotgraph import AxisItem
from Orange.widgets.visualize.utils.plotutils import HelpEventDelegate
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.recipes.selection import CHANGES, Mark, RowsAt
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.plots import (
    MAX_GROUPS,
    MAX_POINTS,
    MISSING_COLOR,
    BarGraph,
    LabelAxis,
    add_to_legend,
    cosmetic_pen,
    value_colors,
)
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    count_text,
    selected_rows,
    set_change,
    to_ranges,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult

__all__ = ["OWCloudBarPlot"]

BAR_WIDTH = 0.7
#: Orange's choice of the rows' numbers as annotations.
ENUMERATION = "Enumeration"
WHITE, BLACK = QColor(255, 255, 255), QColor(0, 0, 0)
GROUP_LINE_COLOR = QColor(200, 200, 100)
GRID_ALPHA = 80 / 255
#: Narrower bars, in pixels, have outlines in their own color: white ones would
#: cover them, and without one some would be too narrow to be drawn at all.
NARROW = 4


class OWCloudBarPlot(OWCloudSelectionViewer):
    """A bar for each row of a small cloud table."""

    name = "Cloud Bar Plot"
    description = (
        f"A bar for each row of a cloud table with at most {MAX_POINTS:,} rows, "
        "such as the groups of Cloud Group By."
    )
    icon = "icons/CloudBarPlot.svg"
    category = sections.VISUALIZE
    priority = 190
    keywords = "cloud bar plot, bar chart, chart"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Error(OWCloudSelectionViewer.Error):
        no_cont_features = Msg("Plotting requires a numeric feature.")
        too_many_rows = Msg(
            f"The table has {{:,}} rows. This widget draws a bar for each row, and at most "
            f"{MAX_POINTS:,} bars. Aggregate the rows with Cloud Group By first."
        )

    # Orange's Bar Plot's settings, except for the selection.
    selected_var = ContextSetting(None)
    group_var = ContextSetting(None)
    annot_var = ContextSetting(None)
    color_var = ContextSetting(None)
    show_legend = Setting(True)
    #: The number of rows of the table, to know it again, and the selected ones, as
    #: ranges of positions; ``None`` for no selection.
    selection: tuple[int, list[tuple[int, int]]] | None = Setting(None, schema_only=True)

    graph_name = "plot.plotItem"

    def __init__(self):
        super().__init__()
        #: The rows of the bars, from the left, and each bar's height (NaN: no bar).
        self.order = np.empty(0, dtype=int)
        self.heights = np.empty(0)
        #: Whether each row of the table is selected.
        self.selected = np.empty(0, dtype=bool)
        #: The workflow's selection, until the first data's result arrives.
        self._saved_selection = self.selection
        #: The bars that are selected (``True``) and those that aren't, with the colour of
        #: each, as an index in the palette.
        self._bars: dict[bool, tuple[pg.BarGraphItem, np.ndarray]] = {}
        self._narrow = False
        self._group_lines: pg.VTickGroup | None = None
        #: The table, the values and the groups drawn last: with other ones, the bars
        #: are elsewhere, and the plot shows them all.
        self._drawn: tuple[Any, ...] | None = None
        self._add_controls()

        self.graph = BarGraph(self._select_rectangle, self._select_at)
        self.graph.add_buttons(self.buttonsArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, count_text(0))
        self.add_send_button()
        self.plot = self.graph.plot
        self._add_axes()
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.graph.view_box.sigRangeChanged.connect(self._zoomed)
        self.graph.view_box.sigResized.connect(self._zoomed)
        self._tooltips = HelpEventDelegate(self._show_tooltip, self)
        self.plot.scene().installEventFilter(self._tooltips)
        self.mainArea.layout().addWidget(self.plot)
        self._draw_axes()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Columns")
        model = DomainModel(valid_types=ContinuousVariable)
        self.add_column_choice(box, "selected_var", model, "Values:", self.redraw)
        model = DomainModel(placeholder="None", valid_types=DiscreteVariable)
        self.add_column_choice(box, "group_var", model, "Group by:", self.redraw)
        model = DomainModel(placeholder="None", valid_types=(DiscreteVariable, StringVariable))
        model.order = (*model.order[:1], ENUMERATION, *model.order[1:])
        self.add_column_choice(box, "annot_var", model, "Annotations:", self.redraw)
        self.add_group_choice(
            box, "color_var", "Color:", none="(Same color)", callback=self._color_chosen
        )
        gui.checkBox(box, self, "show_legend", "Show legend", callback=self._draw_legend)
        gui.rubber(self.controlArea)

    def _add_axes(self) -> None:
        """The bars' annotations below the plot, and the groups below these."""
        self.plot.setAxisItems({"left": AxisItem("left"), "bottom": LabelAxis(rotate_ticks=True)})
        self.annotation_axis = self.plot.getAxis("bottom")
        self.group_axis = LabelAxis()
        self.group_axis.linkToView(self.graph.view_box)
        self.plot.plotItem.layout.addItem(self.group_axis, 4, 1)
        self.plot.showGrid(y=True, alpha=GRID_ALPHA)

    # ------------------------------------------------------------------
    # The data and its rows

    def clear_view(self) -> None:
        super().clear_view()
        self.Error.no_cont_features.clear()
        self.Error.too_many_rows.clear()
        self.selected = np.empty(0, dtype=bool)
        if self._saved_selection is None:
            self.selection = None

    def choose_columns(self, domain: Domain) -> None:
        numeric = self._column_models["selected_var"]
        self.selected_var = numeric[0] if numeric else None
        self.Error.no_cont_features(shown=not numeric)

    def refresh(self) -> None:
        if self.data is None or self.selected_var is None:
            return
        if not self.refuse_groups(self.color_var, MAX_GROUPS):
            self.fetch_stats({}, self._show, rows_up_to=MAX_POINTS)

    def _color_chosen(self) -> None:
        if self.result is None:  # the last colour was refused, for example
            self.refresh()
        elif not self.refuse_groups(self.color_var, MAX_GROUPS):
            self.redraw()

    def _show(self, result: ViewerResult) -> None:
        """Draw the rows, if there aren't too many."""
        n_rows = result.info.n_rows
        saved, self._saved_selection = self._saved_selection or self.selection, None
        if n_rows > MAX_POINTS:
            self.selection = None
            self.Error.too_many_rows(n_rows)
            self.show_nothing()
            return
        self.selected = np.zeros(n_rows, dtype=bool)
        if saved is not None and saved[0] == n_rows:  # else not the workflow's table
            for start, stop in saved[1]:
                self.selected[start:stop] = True
        self._save_selection()
        self.replot()

    @property
    def rows(self) -> Table | None:
        """All rows of the table, once they are here; ``None`` for an empty table."""
        return self.result.rows if self.result is not None else None

    # ------------------------------------------------------------------
    # What is drawn, in the order of the bars

    def _column(self, var: Variable) -> np.ndarray:
        return self.rows.get_column(var)[self.order]

    def labels(self) -> list[str]:
        """The bars' annotations; none without a choice."""
        if self.annot_var is None or self.rows is None:
            return []
        if self.annot_var == ENUMERATION:
            return [str(row + 1) for row in self.order]
        return [self.annot_var.str_val(value) for value in self._column(self.annot_var)]

    def groups(self) -> list[tuple[float, float, str]]:
        """The first and the last bar of each group, and its name; none without a choice."""
        if self.group_var is None or self.rows is None:
            return []
        codes = np.nan_to_num(self._column(self.group_var), nan=-1)
        starts = np.append(0, np.flatnonzero(np.diff(codes)) + 1)
        ends = np.append(starts[1:], len(codes)) - 1
        names = [self.group_var.str_val(c if c >= 0 else np.nan) for c in codes[starts]]
        return list(zip(starts.tolist(), ends.tolist(), names, strict=True))

    def colors(self) -> np.ndarray:
        """The index of each bar's colour: the value of the colour column, or -1."""
        if self.color_var is None:
            return np.full(len(self.order), -1)
        return np.nan_to_num(self._column(self.color_var), nan=-1).astype(int)

    # ------------------------------------------------------------------
    # Plot

    def replot(self) -> None:
        """Draw a bar for each row of the last result."""
        self.plot.clear()
        self._bars, self._group_lines = {}, None
        self.order, self.heights = np.empty(0, dtype=int), np.empty(0)
        if self.rows is not None and self.selected_var is not None:
            self.order = np.arange(len(self.rows))
            if self.group_var is not None:
                # As in Orange, the rows without a group are last.
                self.order = np.argsort(self.rows.get_column(self.group_var), kind="stable")
            heights = self._column(self.selected_var)
            self.heights = np.where(np.isfinite(heights), heights, np.nan)
            self._draw_bars()
            self._draw_groups()
        self._draw_axes()
        self._draw_legend()
        if len(self.order):
            heights = np.append(self.heights, 0)
            drawn = self.data, self.selected_var, self.group_var
            ends = np.nanmin(heights), np.nanmax(heights)
            self.graph.show_range((-0.5, len(heights) - 1.5), ends, new=drawn != self._drawn)
            self._drawn = drawn

    def _draw_bars(self) -> None:
        """Draw the bars, the selected ones on top."""
        for item, _ in self._bars.values():
            self.plot.removeItem(item)
        self._bars, self._narrow = {}, self._pixels(BAR_WIDTH) < NARROW
        colors, brushes = self.colors(), [pg.mkBrush(color) for color in self._palette()]
        for selected in (False, True):
            drawn = np.isfinite(self.heights) & (self.selected[self.order] == selected)
            places = np.flatnonzero(drawn)
            if len(places):
                item = pg.BarGraphItem(
                    x=places, height=self.heights[places], width=BAR_WIDTH,
                    brushes=[brushes[color] for color in colors[places]],
                    **self._outlines(selected, colors[places]),
                )  # fmt: skip
                self.plot.addItem(item, ignoreBounds=True)
                self._bars[selected] = item, colors[places]

    def _palette(self) -> list[QColor]:
        """The colours of :meth:`colors`: the last one is that of rows without a value."""
        return [*value_colors(self.color_var), MISSING_COLOR]

    def _pixels(self, width: float) -> float:
        """How many pixels wide something is that is as wide as ``width`` bars and gaps."""
        return width / (self.graph.view_box.viewPixelSize()[0] or 1)

    def _outlines(self, selected: bool, colors: np.ndarray) -> dict[str, Any]:
        """The pens of the bars in these ``colors``, as options of their item."""
        if selected:
            style = Qt.PenStyle.SolidLine if self._narrow else Qt.PenStyle.DashLine
            return {"pen": cosmetic_pen(BLACK, 1, style), "pens": None}
        if not self._narrow:
            return {"pen": cosmetic_pen(WHITE, 1), "pens": None}
        pens = [cosmetic_pen(color, 1) for color in self._palette()]
        return {"pens": [pens[color] for color in colors]}

    def _zoomed(self, *_: Any) -> None:
        """The user zoomed, or the window has another size."""
        narrow = self._pixels(BAR_WIDTH) < NARROW
        if narrow != self._narrow:
            self._narrow = narrow
            for selected, (item, colors) in self._bars.items():
                item.setOpts(**self._outlines(selected, colors))
        if self._group_lines is not None:
            width = len(self.order) / (len(self._group_lines.xvals) + 1)
            self._group_lines.setVisible(self._pixels(width) >= NARROW)

    def _draw_groups(self) -> None:
        """Lines between the groups."""
        if self.group_var is not None:
            places = [start - 0.5 for start, _, _ in self.groups()[1:]]
            pen = cosmetic_pen(GROUP_LINE_COLOR, 1)
            self._group_lines = pg.VTickGroup(places, [0, 1], pen=pen)
            self.plot.addItem(self._group_lines, ignoreBounds=True)

    def _draw_axes(self) -> None:
        shown = len(self.order) > 0
        left = self.plot.getAxis("left")
        left.setLabel(self.selected_var.name if shown else "")
        left.use_time(shown and self.selected_var.is_time)
        self.annotation_axis.setLabel(str(self.annot_var or "") if shown else "")
        labels = self.labels() if shown else []
        self.annotation_axis.set_labels(np.arange(len(labels)), labels)
        self.group_axis.setLabel(self.group_var.name if shown and self.group_var else "")
        groups = self.groups() if shown else []
        places = [(first + last) / 2 for first, last, _ in groups]
        self.group_axis.set_labels(places, [name for *_, name in groups])
        self.plot.showAxis("left", shown)
        annotated = self.annot_var is not None or self.group_var is None
        self.plot.showAxis("bottom", shown and annotated)
        self.group_axis.setVisible(shown and self.group_var is not None)

    def _draw_legend(self) -> None:
        self.legend.clear()
        shown = self.show_legend and len(self.order) > 0 and self.color_var is not None
        if shown:
            add_to_legend(self.legend, self.color_var, size=8)
        self.legend.setVisible(shown)

    def _show_tooltip(self, event: Any) -> bool:
        """The values of the row whose bar is under the mouse, as in Orange."""
        bar = self._bar_at(self.graph.view_box.mapSceneToView(event.scenePos()))
        if bar is None:
            return False
        row = self.rows[int(self.order[bar])]
        chosen = (self.selected_var, self.group_var, self.annot_var, self.color_var)
        columns = list(dict.fromkeys(var for var in chosen if isinstance(var, Variable)))
        text = "<br/>".join(escape(f"{var.name} = {row[var]}") for var in columns)
        others = instance_tooltip(self.rows.domain, row, skip_attrs=columns)
        if others:
            text = f"<b>{text}</b><br/><br/>{others}"
        QToolTip.showText(event.screenPos(), text, self.plot)
        return True

    # ------------------------------------------------------------------
    # Selection

    def _bar_at(self, point: QPointF) -> int | None:
        """The bar at a point of the plot, if any."""
        bar = round(point.x())
        if not 0 <= bar < len(self.heights) or abs(point.x() - bar) > BAR_WIDTH / 2:
            return None
        low, high = sorted((0, self.heights[bar]))
        return bar if low <= point.y() <= high else None

    def _select_at(self, point: QPointF) -> None:
        """The user clicked on a bar or beside all of them."""
        bar = self._bar_at(point)
        self._select([] if bar is None else [bar])

    def _select_rectangle(self, rectangle: QRectF) -> None:
        """The user dragged a rectangle, which selects the bars that it touches."""
        r, x, half = rectangle.normalized(), np.arange(len(self.heights)), BAR_WIDTH / 2
        across = (r.left() <= x + half) & (r.right() >= x - half)
        up = (r.top() <= self.heights) & (r.bottom() > 0)
        down = (r.top() <= 0) & (r.bottom() > self.heights)
        self._select(np.flatnonzero(across & (up | down)))

    def _select(self, bars: Iterable[int]) -> None:
        """Change the selection by the rows of ``bars``, as the modifier keys say."""
        if self.rows is None:
            return
        picked = np.zeros(len(self.selected), dtype=bool)
        picked[self.order[np.fromiter(bars, dtype=int)]] = True
        change = CHANGES[set_change(QApplication.keyboardModifiers())]
        self.selected = change(self.selected, picked)
        self._save_selection()
        self._draw_bars()
        self.commit.deferred()

    def _save_selection(self) -> None:
        """Keep the selection as plain values, and say how many rows it has."""
        ranges = to_ranges(np.flatnonzero(self.selected))
        self.selection = (len(self.selected), ranges) if ranges else None
        self.selection_label.setText(count_text(int(self.selected.sum())))

    # ------------------------------------------------------------------
    # Outputs

    def _marks(self) -> list[Mark]:
        return [(1, RowsAt(self.selection[1]))] if self.selected.any() else []

    def selected_table(self) -> Table | None:
        if self.result is None or not self.selected.any():
            return None
        return selected_rows(self.data, self._marks(), n_rows=int(self.selected.sum()))

    def annotated_table(self) -> Table | None:
        if self.data is None or (self.result is None and self.selected_var is not None):
            return None
        return annotated_rows(self.data, [annotation(self._marks())])

    def send_report(self) -> None:
        """Report the plot, as Orange's Bar Plot does."""
        if self.data is not None:
            self.report_plot()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudBarPlot).run()
