"""Cloud Scatter Plot: two numeric columns of a cloud table against each other.

The machine counts all rows on a grid (``histogram2d``), and the widget
draws that density: darker cells hold more rows, and with a colour column
each cell takes the colour of its most common value. A table small enough
(at most :data:`~.plots.MAX_POINTS` rows) comes whole from the machine
instead, and every row is drawn as a point.
"""

from __future__ import annotations

import numpy as np
from Orange.data import ContinuousVariable, Domain
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets.plots import (
    MAX_POINTS,
    add_to_legend,
    draw_density,
    draw_points,
    plot_widget,
)
from orangecontrib.cloud.widgets.viewer import OWCloudViewer, column_index

__all__ = ["OWCloudScatterPlot"]


class OWCloudScatterPlot(OWCloudViewer):
    """Scatter plot of a cloud table: the density of all rows, or every point."""

    name = "Cloud Scatter Plot"
    description = "Scatter plot of a cloud table: the density of all rows, or every point."
    icon = "icons/CloudScatterPlot.svg"
    priority = 63
    keywords = "cloud, scatter plot, density, histogram"

    class Warning(OWCloudViewer.Warning):
        no_columns = Msg("The table needs at least one numeric column.")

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

        self.plot = plot_widget(zoom=True)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.mainArea.layout().addWidget(self.plot)

    def clear_view(self) -> None:
        self.Warning.no_columns.clear()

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
        request = StatsRequest(
            kind=StatsKind.HISTOGRAM2D,
            columns=[domain.index(self.attr_x), domain.index(self.attr_y)],
            group_by=column_index(domain, self.attr_color),
            grid=self.resolution,
        )
        self.fetch_stats({"density": request}, lambda _: self.replot(), rows_up_to=MAX_POINTS)

    def replot(self) -> None:
        """Draw the last result: every point, or the density."""
        self.plot.clear()
        self.legend.clear()
        self.points = self.density = None
        result, x, y, color = self.result, self.attr_x, self.attr_y, self.attr_color
        if result is None or x is None or y is None:
            return
        if result.rows is not None:
            self.points = draw_points(self.plot, result.rows, (x, y), color)
        else:
            self.density = draw_density(self.plot, result.stats["density"], color)
        add_to_legend(self.legend, color, size=8)
        self.plot.getAxis("bottom").setLabel(x.name)
        self.plot.getAxis("left").setLabel(y.name)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudScatterPlot).run()
