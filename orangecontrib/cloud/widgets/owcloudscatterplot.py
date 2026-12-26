"""Cloud Scatter Plot: two numeric columns of a cloud table against each other.

The machine counts all rows on a grid (``histogram2d``), and the widget
draws that density: darker cells hold more rows, and with a colour column
each cell takes the colour of its most common value. A table small enough
(at most :data:`~.plots.MAX_POINTS` rows) comes whole from the machine
instead, and every row is drawn as a point.

The Features input chooses the columns, such as those of the pair that is selected in Cloud
Correlations.

Rows are selected as in Orange's Scatter Plot, in groups (:mod:`.point_selection`): points,
or on a density all rows within the rectangles that the user draws. They go on as cloud
tables: "Selected Data" with the column "Group", and "Data" with the column "Selected".
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QRectF, Qt
from Orange.data import ContinuousVariable, Domain
from Orange.data.filter import Values
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import AttributeList, Input, Msg

from orangecontrib.cloud.protocol.recipes.selection import within
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.plots import (
    MAX_GROUPS,
    MAX_POINTS,
    SelectionGraph,
    add_to_legend,
    draw_density,
    draw_points,
    draw_selected_rectangles,
)
from orangecontrib.cloud.widgets.point_selection import OWCloudPointsViewer, Rectangle
from orangecontrib.cloud.widgets.viewer import TwoInputFeatures, ViewerResult, column_index

__all__ = ["OWCloudScatterPlot"]


class OWCloudScatterPlot(TwoInputFeatures, OWCloudPointsViewer):
    """Scatter plot of a cloud table: the density of all rows, or every point."""

    name = "Cloud Scatter Plot"
    description = "Scatter plot of a cloud table: the density of all rows, or every point."
    icon = "icons/CloudScatterPlot.svg"
    category = sections.VISUALIZE
    priority = 140
    keywords = "cloud, scatter plot, density, histogram"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Inputs(OWCloudPointsViewer.Inputs):
        features = Input("Features", AttributeList, doc="The two columns to show.")

    class Warning(OWCloudPointsViewer.Warning):
        no_columns = Msg("The table needs at least one numeric column.")
        no_input_features = Msg("Features from the input signal are not present in the data")

    attr_x = ContextSetting(None)
    attr_y = ContextSetting(None)
    attr_color = ContextSetting(None)
    resolution = Setting(100)

    def __init__(self):
        super().__init__()
        #: The drawn points (x, y), or ``None`` when drawing the density.
        self.points: tuple[np.ndarray, np.ndarray] | None = None
        #: The drawn 2D histogram (x first), or ``None`` when drawing points.
        self.density: np.ndarray | None = None
        #: The data and axes drawn last: other ones are shown whole.
        self._drawn: tuple | None = None
        self.attr_box = box = gui.vBox(self.controlArea, "Axes")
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

        self.graph = SelectionGraph(self._select_rectangle, self.select_nothing)
        self.graph.add_buttons(self.buttonsArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, "No rows selected")
        self.add_send_button()
        self.plot = self.graph.plot
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.mainArea.layout().addWidget(self.plot)

    def clear_view(self) -> None:
        super().clear_view()
        self.Warning.no_columns.clear()

    def choose_columns(self, domain: Domain) -> None:
        numeric = list(self.xy_model)
        if not numeric:
            self.Warning.no_columns()
        else:
            self.attr_x, self.attr_y = numeric[0], numeric[min(1, len(numeric) - 1)]

    @Inputs.features
    def set_input_features(self, features: AttributeList | None) -> None:
        """Receive the Features input: the first two of them are shown."""
        self.input_features = features
        self.refresh()

    def refresh(self) -> None:
        self.use_input_features()
        if self.data is None or self.attr_x is None or self.attr_y is None:
            return
        if self.refuse_groups(self.attr_color, MAX_GROUPS):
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
        requests.update(self.selection_requests())
        self.fetch_stats(requests, self._show, rows_up_to=MAX_POINTS)

    def _show(self, result: ViewerResult) -> None:
        """Draw a result, with the selection as the machine counted it."""
        self.take_selection(result)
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
        shown = [
            (group, QRectF(x0, y0, x1 - x0, y1 - y0))
            for group, x, x0, x1, y, y0, y1 in self.rectangles
            if (x, y) == (self.attr_x.name, self.attr_y.name)
        ]
        draw_selected_rectangles(self.plot, shown, len(self.group_sizes))

    # ------------------------------------------------------------------
    # Selection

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
            self.select_points(np.flatnonzero((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1)))
        else:
            self.select_rectangle(self.attr_x.name, x0, x1, self.attr_y.name, y0, y1)

    def _points_clicked(self, _: Any, points: Any, *__: Any) -> None:
        self.select_points([point.data() for point in points])

    def show_selection(self) -> None:
        if self.result.rows is not None:
            self.replot()
        else:
            self.redraw()  # an older density doesn't have a new color or axis

    def region(self, rectangle: Rectangle) -> Region:
        domain = self.data.domain
        group, x, x0, x1, y, y0, y1 = rectangle
        return Region(group=group, bounds=[(domain.index(x), x0, x1), (domain.index(y), y0, y1)])

    def rows_within(self, rectangle: Rectangle) -> Values:
        domain = self.data.domain
        _, x, x0, x1, y, y0, y1 = rectangle
        return within([(domain[x], x0, x1), (domain[y], y0, y1)])

    def has_columns_of(self, domain: Domain, rectangle: Rectangle) -> bool:
        names = rectangle[1], rectangle[4]
        return all(name in domain and domain[name].is_continuous for name in names)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudScatterPlot).run()
