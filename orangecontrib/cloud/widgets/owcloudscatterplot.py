"""Cloud Scatter Plot: two numeric columns of a cloud table against each other.

The machine counts all rows on a grid (``histogram2d``), and the widget
draws that density: darker cells hold more rows, and with a colour column
each cell takes the colour of its most common value. A table small enough
(at most :data:`~.plots.MAX_POINTS` rows) comes whole from the machine
instead, and every row is drawn as a point.

Rows are selected as in Orange's Scatter Plot, in groups: points by their
position in the table, and on a density all rows within the rectangles (the
machine counts them: ``regions``). They go on as cloud tables: "Selected Data"
with the column "Group", and "Data" with the column "Selected". They stay
selected when other axes are chosen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QRectF, Qt
from AnyQt.QtWidgets import QApplication
from Orange.data import ContinuousVariable, Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.recipes.selection import Mark, RowsAt, within
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest
from orangecontrib.cloud.widgets.plots import (
    MAX_POINTS,
    MISSING_COLOR,
    SelectionGraph,
    add_to_legend,
    cosmetic_pen,
    draw_density,
    draw_points,
    draw_rectangle,
    group_colors,
)
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    compressed,
    count_text,
    group_change,
    group_names,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult, column_index

__all__ = ["OWCloudScatterPlot"]

#: A rectangle's group (0: it takes rows out of the selection), and the name
#: and the bounds of the column on each axis: (group, x, low, high, y, low, high).
Rectangle = tuple[int, str, float, float, str, float, float]


def _by_axis(rectangles: list[Rectangle]) -> list[tuple[int, tuple, tuple]]:
    """``rectangles`` as (group, (x, low, high), (y, low, high))."""
    return [(r[0], r[1:4], r[4:7]) for r in rectangles]


class OWCloudScatterPlot(OWCloudSelectionViewer):
    """Scatter plot of a cloud table: the density of all rows, or every point."""

    name = "Cloud Scatter Plot"
    description = "Scatter plot of a cloud table: the density of all rows, or every point."
    icon = "icons/CloudScatterPlot.svg"
    priority = 63
    keywords = "cloud, scatter plot, density, histogram"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Warning(OWCloudSelectionViewer.Warning):
        no_columns = Msg("The table needs at least one numeric column.")

    attr_x = ContextSetting(None)
    attr_y = ContextSetting(None)
    attr_color = ContextSetting(None)
    resolution = Setting(100)
    #: ``None``, or ``rows`` (the number of rows of the table, to know it
    #: again) with ``points`` (per group, ranges of positions) or ``rectangles``.
    selection: dict[str, Any] | None = Setting(None, schema_only=True)

    def __init__(self):
        super().__init__()
        #: The drawn points (x, y), or ``None`` when drawing the density.
        self.points: tuple[np.ndarray, np.ndarray] | None = None
        #: The drawn 2D histogram (x first), or ``None`` when drawing points.
        self.density: np.ndarray | None = None
        #: The workflow's selection, until the first data's result arrives.
        self._saved_selection = self.selection
        #: The selection of points: each row's group, 0 for none.
        self.groups: np.ndarray | None = None
        #: The selection of a density, applied in order, and each group's rows.
        self.rectangles: list[Rectangle] = []
        self.group_sizes: list[int] = []
        #: The changed rectangles, until the machine has counted their rows.
        self._new_rectangles: list[Rectangle] | None = None
        #: The data and axes drawn last: other ones are shown whole.
        self._drawn: tuple | None = None
        box = gui.vBox(self.controlArea, "Axes")
        self.xy_model = DomainModel(valid_types=ContinuousVariable, separators=False)
        self.add_column_choice(box, "attr_x", self.xy_model, "X:")
        self.add_column_choice(box, "attr_y", self.xy_model, "Y:")
        box = gui.vBox(self.controlArea, "Attributes")
        self.add_group_choice(box, "attr_color", "Color:", none="(Same color)")
        gui.spin(
            box, self, "resolution", 20, 400, step=10, label="Density grid:",
            callback=self.refresh, keyboardTracking=False,
        )  # fmt: skip
        gui.rubber(self.controlArea)

        self.graph = SelectionGraph(self._select_rectangle, self._select_nothing)
        self.graph.add_buttons(self.buttonsArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, "No rows selected")
        self.add_send_button()
        self.plot = self.graph.plot
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.mainArea.layout().addWidget(self.plot)

    def clear_view(self) -> None:
        super().clear_view()
        self.Warning.no_columns.clear()
        self._forget_selection()
        if self._saved_selection is None:
            self.selection = None

    def choose_columns(self, domain: Domain) -> None:
        numeric = list(self.xy_model)
        if not numeric:
            self.Warning.no_columns()
        else:
            self.attr_x, self.attr_y = numeric[0], numeric[min(1, len(numeric) - 1)]

    def refresh(self) -> None:
        if self.data is None or self.attr_x is None or self.attr_y is None:
            return
        domain = self.data.domain
        requests = {
            "density": StatsRequest(
                kind=StatsKind.HISTOGRAM2D,
                columns=[domain.index(self.attr_x), domain.index(self.attr_y)],
                group_by=column_index(domain, self.attr_color),
                grid=self.resolution,
            )
        }
        if self._saved_selection is not None:
            self._new_rectangles = self._saved_rectangles(domain)
        if self._latest_rectangles():
            requests["selection"] = StatsRequest(
                kind=StatsKind.REGIONS,
                regions=[
                    Region(group=g, bounds=[(domain.index(x), *xs), (domain.index(y), *ys)])
                    for g, (x, *xs), (y, *ys) in _by_axis(self._latest_rectangles())
                ],
            )
        self.fetch_stats(requests, self._show, rows_up_to=MAX_POINTS)

    def _show(self, result: ViewerResult) -> None:
        """Draw a result, with the selection as the machine counted it."""
        rectangles, self._new_rectangles = self._latest_rectangles(), None
        saved, self._saved_selection = self._saved_selection, None
        if saved is not None and saved["rows"] != result.info.n_rows:
            rectangles = []  # not the workflow's table
        elif saved is not None and result.rows is not None:
            self._restore_points(saved)
        counts = result.stats["selection"]["counts"] if rectangles else [0]
        self.rectangles = compressed(rectangles, counts) if result.rows is None else []
        self.group_sizes = [int(n) for n in counts[1:] if n]
        self._save()
        self.replot()

    def replot(self) -> None:
        """Draw the last result: every point, or the density."""
        self.plot.clear()
        self.legend.clear()
        self.points = self.density = None
        result, x, y, color = self.result, self.attr_x, self.attr_y, self.attr_color
        if result is None or x is None or y is None:
            return
        if result.rows is not None:
            points = draw_points(self.plot, result.rows, (x, y), color, self.groups)
            points.item.sigClicked.connect(self._points_clicked)
            self.points = points.x, points.y
        else:
            self.density = draw_density(self.plot, result.stats["density"], color)
            self._draw_rectangles()
        add_to_legend(self.legend, color, size=8)
        self.plot.getAxis("bottom").setLabel(x.name)
        self.plot.getAxis("left").setLabel(y.name)
        if not self._axes_are_drawn():
            self._drawn = (self.data, x, y)
            self.graph.show_all()

    def _axes_are_drawn(self) -> bool:
        """Whether the plot shows this data on these axes: other ones may be
        on their way."""
        axes = (self.data, self.attr_x, self.attr_y)
        return self._drawn is not None and all(
            a is b for a, b in zip(self._drawn, axes, strict=True)
        )

    def _draw_rectangles(self) -> None:
        """Draw the selected rectangles that are on the shown axes."""
        colors = [MISSING_COLOR, *group_colors(len(self.group_sizes))]
        for group, (x, x0, x1), (y, y0, y1) in _by_axis(self.rectangles):
            if (x, y) == (self.attr_x.name, self.attr_y.name):
                style = Qt.PenStyle.SolidLine if group else Qt.PenStyle.DashLine
                pen = cosmetic_pen(colors[group], 3 if group else 2, style)
                draw_rectangle(self.plot, QRectF(x0, y0, x1 - x0, y1 - y0), pen)

    # ------------------------------------------------------------------
    # Selection

    def _latest_rectangles(self) -> list[Rectangle]:
        """The rectangles, also those the machine hasn't counted yet."""
        return self.rectangles if self._new_rectangles is None else self._new_rectangles

    def _forget_selection(self) -> None:
        self.groups, self.rectangles, self.group_sizes = None, [], []
        self._new_rectangles = None

    def _select_rectangle(self, rectangle: QRectF) -> None:
        """The user dragged a rectangle over the points or the density."""
        if self.result is None or not self._axes_are_drawn():
            return
        rectangle = rectangle.normalized()
        x0, x1, y0, y1 = (
            rectangle.left(), rectangle.right(), rectangle.top(), rectangle.bottom()
        )  # fmt: skip
        if self.result.rows is not None:
            x, y = (self.result.rows.get_column(var) for var in (self.attr_x, self.attr_y))
            self._select_points(np.flatnonzero((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)))
            return
        group, keep = group_change(QApplication.keyboardModifiers(), self.n_groups)
        added = (group, self.attr_x.name, x0, x1, self.attr_y.name, y0, y1)
        self._new_rectangles = [*(self._latest_rectangles() if keep else ()), added]
        self.refresh()  # the machine counts the rows, and then they are sent

    def _points_clicked(self, _: Any, points: Any, *__: Any) -> None:
        self._select_points([point.data() for point in points])

    def _select_points(self, rows: Any) -> None:
        """Select the points that show ``rows`` of the table."""
        group, keep = group_change(QApplication.keyboardModifiers(), self.n_groups)
        n_rows = self.result.info.n_rows
        groups = self.groups.copy() if keep and self.groups is not None else np.zeros(n_rows, int)
        groups[rows] = group
        # Without the groups that lost all their points; 0 stays 0.
        self.groups = np.unique(np.append(0, groups), return_inverse=True)[1][1:]
        self._selection_changed()

    def _select_nothing(self) -> None:
        """The user clicked beside the points."""
        if self.result is None or self.n_groups == 0:
            return
        self._forget_selection()
        self._selection_changed()

    def _selection_changed(self) -> None:
        self._save()
        if self.result.rows is not None:
            self.replot()
        else:
            self.redraw()  # an older density doesn't have a new color or axis
        self.commit.deferred()

    @property
    def n_groups(self) -> int:
        """The number of groups in the selection."""
        if self.groups is not None:
            return int(self.groups.max(initial=0))
        return max((rectangle[0] for rectangle in self._latest_rectangles()), default=0)

    def _save(self) -> None:
        """Keep the selection as plain values, and say how many rows it has."""
        n_rows = self.result.info.n_rows
        if self.n_groups == 0:
            self.selection = None
        elif self.groups is not None:
            points = [self._positions(group) for group in range(1, self.n_groups + 1)]
            self.selection = {"rows": n_rows, "points": points}
        else:
            self.selection = {"rows": n_rows, "rectangles": list(self.rectangles)}
        self.selection_label.setText(count_text(sum(self._sizes())))

    def _saved_rectangles(self, domain: Domain) -> list[Rectangle]:
        """The workflow's rectangles, if ``domain`` has their columns."""
        rectangles = [tuple(r) for r in self._saved_selection.get("rectangles", ())]
        columns = {name for r in rectangles for name in (r[1], r[4])}
        known = all(name in domain and domain[name].is_continuous for name in columns)
        return rectangles if known else []

    def _restore_points(self, saved: dict[str, Any]) -> None:
        """Select the workflow's points."""
        self.groups = np.zeros(saved["rows"], int)
        for group, ranges in enumerate(saved.get("points", ()), start=1):
            for start, stop in ranges:
                self.groups[start:stop] = group

    # ------------------------------------------------------------------
    # Outputs

    def _positions(self, group: int) -> list[tuple[int, int]]:
        """The rows of a group of points, as ranges of positions."""
        return to_ranges(np.flatnonzero(self.groups == group))

    def _sizes(self) -> list[int]:
        """The number of rows in each group."""
        if self.groups is not None:
            return np.bincount(self.groups)[1:].tolist()
        return self.group_sizes

    def _marks(self) -> list[Mark]:
        if self.groups is not None:
            return [(g, RowsAt(self._positions(g))) for g in range(1, self.n_groups + 1)]
        domain = self.data.domain
        return [
            (group, within([(domain[x], *xs), (domain[y], *ys)]))
            for group, (x, *xs), (y, *ys) in _by_axis(self.rectangles)
        ]

    def selected_table(self) -> Table | None:
        sizes = self._sizes()
        if self.result is None or not sizes:
            return None
        groups = ("Group", group_names(len(sizes)))
        return selected_rows(self.data, self._marks(), groups=groups, n_rows=sum(sizes))

    def annotated_table(self) -> Table | None:
        if self.result is None:
            return None
        return annotated_rows(self.data, [annotation(self._marks(), len(self._sizes()))])


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudScatterPlot).run()
