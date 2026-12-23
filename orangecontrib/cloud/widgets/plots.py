"""What the Cloud viewers that draw a plot share: the plot widget, the colours
of a categorical column, its legend, and drawing all rows of a cloud table over
two numeric columns.

A table of at most :data:`MAX_POINTS` rows comes whole from the machine
(``rows_up_to`` of :meth:`~.viewer.OWCloudViewer.fetch_stats`), and
:func:`draw_points` draws every row. Of a larger one, :func:`draw_density`
draws the machine's counts of all rows on a grid (the ``histogram2d``
statistics). Neither ever draws a sample of the rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QRectF
from AnyQt.QtGui import QColor
from Orange.data import DiscreteVariable, Table, Variable

__all__ = [
    "MAX_POINTS",
    "add_to_legend",
    "density_image",
    "draw_density",
    "draw_points",
    "plot_widget",
    "value_colors",
]

#: Tables with at most this many rows are drawn as points.
MAX_POINTS = 20_000
#: Points and cells without a colour column.
ROWS_COLOR = QColor(0, 80, 200)
#: Points whose value in the colour column is missing.
MISSING_COLOR = QColor(128, 128, 128)


def plot_widget(*, zoom: bool = False) -> pg.PlotWidget:
    """An empty plot; with ``zoom``, the mouse zooms and pans it."""
    plot = pg.PlotWidget(background=None)
    if not zoom:
        plot.setMouseEnabled(False, False)
    plot.hideButtons()
    return plot


def value_colors(var: DiscreteVariable | None) -> list[QColor]:
    """The colours of the values of ``var``; none without a column."""
    return [QColor(*color) for color in var.colors] if var is not None else []


def add_to_legend(legend: pg.LegendItem, var: DiscreteVariable | None, **marker: Any) -> None:
    """Add the values of ``var`` and their colours; ``marker`` are options of
    pyqtgraph's ``ScatterPlotItem`` (e.g. ``symbol``, ``size``)."""
    for value, color in zip(var.values if var else (), value_colors(var), strict=False):
        legend.addItem(pg.ScatterPlotItem(brush=color, pen=None, **marker), value)


def density_image(
    counts: np.ndarray, group_counts: np.ndarray | None, colors: list[QColor]
) -> np.ndarray:
    """An RGBA image of a 2D histogram (x first): the opacity grows with the
    logarithm of the count; with ``group_counts``, a cell has the colour of
    its most common group."""
    image = np.zeros((*counts.shape, 4), dtype=np.ubyte)
    top = np.log1p(counts.max()) or 1.0
    image[..., 3] = (np.log1p(counts) / top * 230).astype(np.ubyte)
    image[..., 3][counts > 0] = np.maximum(image[..., 3][counts > 0], 25)
    if group_counts is None or not colors:
        rgb = np.array(ROWS_COLOR.getRgb()[:3])
        image[..., :3] = rgb
    else:
        palette = np.array([c.getRgb()[:3] for c in colors], dtype=np.ubyte)
        image[..., :3] = palette[np.argmax(group_counts, axis=0)]
    return image


def draw_density(
    plot: pg.PlotWidget, stats: dict[str, Any], color: DiscreteVariable | None = None
) -> np.ndarray | None:
    """Draw the machine's ``histogram2d`` statistics, whose groups are the
    values of ``color``. Returns the drawn counts (x first), ``None`` for no rows."""
    counts = stats.get("counts")
    if counts is None:
        return None
    image = density_image(counts, stats.get("group_counts"), value_colors(color))
    item = pg.ImageItem(image, axisOrder="col-major")  # image[x, y]
    x_edges, y_edges = stats["x_edges"], stats["y_edges"]
    item.setRect(QRectF(x_edges[0], y_edges[0], x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0]))
    plot.addItem(item)
    return counts


def draw_points(
    plot: pg.PlotWidget, rows: Table, axes: tuple[Variable, Variable], color: Variable | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Draw every row at its values of the ``axes`` (x and y), in the colour of
    its value of ``color``. Returns the drawn points: their x and y."""
    x, y = (rows.get_column(var) for var in axes)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    brushes: Any = pg.mkBrush(ROWS_COLOR)
    if color is not None:
        codes = rows.get_column(color)[valid]
        palette = [pg.mkBrush(c) for c in value_colors(color)]
        gray = pg.mkBrush(MISSING_COLOR)
        brushes = [palette[int(c)] if np.isfinite(c) else gray for c in codes]
    plot.addItem(pg.ScatterPlotItem(x=x, y=y, size=6, pen=None, brush=brushes))
    return x, y
