"""What the Cloud viewers that draw a plot share: the plot widgets, the colours
of a categorical column, its legend, drawing all rows of a cloud table over
two numeric columns, and showing what is selected.

A table of at most :data:`MAX_POINTS` rows comes whole from the machine
(``rows_up_to`` of :meth:`~.viewer.OWCloudViewer.fetch_stats`), and
:func:`draw_points` draws every row. Of a larger one, :func:`draw_density`
draws the machine's counts of all rows on a grid (the ``histogram2d``
statistics). Neither ever draws a sample of the rows.

:class:`MousePlot` reports clicks and drags in the plot's coordinates, for
plots of bars and boxes. :class:`SelectionGraph` is a plot in which the mouse
selects a rectangle, pans or zooms, with Orange's own view box and buttons
(those of its Scatter Plot). :mod:`.selection` says what a click or a rectangle
does to a selection.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QRectF, Qt, Signal
from AnyQt.QtGui import QColor, QFontMetrics, QPen
from AnyQt.QtWidgets import QGraphicsRectItem, QGraphicsTextItem, QWidget
from Orange.data import DiscreteVariable, Table, Variable
from Orange.widgets.utils.colorpalettes import LimitedDiscretePalette
from Orange.widgets.utils.plot import SELECT, OWPlotGUI
from Orange.widgets.visualize.utils.plotutils import InteractiveViewBox

__all__ = [
    "MAX_POINTS",
    "MISSING_COLOR",
    "MousePlot",
    "Points",
    "SelectionGraph",
    "add_to_legend",
    "cosmetic_pen",
    "density_image",
    "draw_density",
    "draw_points",
    "draw_rectangle",
    "group_colors",
    "set_labels",
    "value_colors",
]

#: Tables with at most this many rows are drawn as points.
MAX_POINTS = 20_000
#: Points and cells without a colour column.
ROWS_COLOR = QColor(0, 80, 200)
#: Rows whose value is missing: points in the colour column, a bar's part.
MISSING_COLOR = QColor(128, 128, 128)
#: A selection of one group, as in Orange's Scatter Plot.
SELECTED_COLOR = QColor(255, 190, 0)
#: Space around all points, as a share of the plot.
PADDING = 0.03


class MousePlot(pg.PlotWidget):
    """An empty plot that the mouse doesn't zoom or pan: it reports where the
    left button goes down, moves and up, in the plot's coordinates."""

    pressed = Signal(float, float, object)  #: x, y and the modifier keys
    dragged = Signal(float, float)  #: x and y, with the button down
    released = Signal()

    def __init__(self):
        super().__init__(background=None)
        self.setMouseEnabled(False, False)
        self.hideButtons()
        self._down = False

    def _position(self, event: Any) -> tuple[float, float]:
        point = self.getViewBox().mapSceneToView(self.mapToScene(event.pos()))
        return point.x(), point.y()

    def mousePressEvent(self, event: Any) -> None:
        super().mousePressEvent(event)
        on_legend = any(isinstance(item, pg.LegendItem) for item in self.items(event.pos()))
        if event.button() == Qt.MouseButton.LeftButton and not on_legend:
            self._down = True
            self.pressed.emit(*self._position(event), event.modifiers())

    def mouseMoveEvent(self, event: Any) -> None:
        super().mouseMoveEvent(event)
        if self._down:
            self.dragged.emit(*self._position(event))

    def mouseReleaseEvent(self, event: Any) -> None:
        super().mouseReleaseEvent(event)
        if self._down and event.button() == Qt.MouseButton.LeftButton:
            self._down = False
            self.released.emit()


class SelectionGraph:
    """A plot in which the mouse selects a rectangle, pans or zooms, as in
    Orange's Scatter Plot: with its view box, which calls these methods, and
    its buttons (:meth:`add_buttons`). The mouse wheel always zooms."""

    #: What dragging the mouse does; Orange's buttons set it.
    state = SELECT

    def __init__(self, on_rectangle: Callable[[QRectF], None], on_clear: Callable[[], None]):
        self._on_rectangle, self._on_clear = on_rectangle, on_clear
        self.view_box = InteractiveViewBox(self)
        self.plot = pg.PlotWidget(background=None, viewBox=self.view_box)
        self.plot.hideButtons()
        self.view_box.setDragTooltip(self._tooltip())

    @staticmethod
    def _tooltip() -> QGraphicsTextItem:
        """What the modifier keys do, shown while dragging."""
        tip = QGraphicsTextItem()
        ctrl = "Cmd" if sys.platform == "darwin" else "Ctrl"
        tip.setHtml(f"{ctrl}: Append to group, Shift: Add group, Alt: Remove")
        return tip

    def add_buttons(self, box: QWidget) -> None:
        """Add Orange's buttons Select, Pan, Zoom and Reset zoom to ``box``."""
        OWPlotGUI(SimpleNamespace(graph=self)).box_zoom_select(box)

    def show_all(self) -> None:
        """Zoom out to everything that is drawn."""
        self.view_box.autoRange(padding=PADDING)

    # Called by Orange's view box

    def select_by_rectangle(self, rectangle: QRectF) -> None:
        """The user dragged a rectangle, in the plot's coordinates."""
        self._on_rectangle(rectangle)

    def unselect_all(self) -> None:
        """The user clicked beside the points."""
        self._on_clear()

    # Called by Orange's buttons

    def zoom_button_clicked(self) -> None:
        """Dragging zooms into a rectangle."""
        self.view_box.setMouseMode(self.view_box.RectMode)

    def pan_button_clicked(self) -> None:
        """Dragging moves the plot."""
        self.view_box.setMouseMode(self.view_box.PanMode)

    def select_button_clicked(self) -> None:
        """Dragging selects a rectangle."""
        self.view_box.setMouseMode(self.view_box.RectMode)

    def reset_button_clicked(self) -> None:
        """Show everything again."""
        self.show_all()


def cosmetic_pen(
    color: QColor, width: float = 2, style: Qt.PenStyle = Qt.PenStyle.SolidLine
) -> QPen:
    """A pen that is ``width`` pixels wide at every zoom."""
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


def group_colors(n_groups: int) -> list[QColor]:
    """The colours of a selection's groups, as in Orange's Scatter Plot."""
    if n_groups <= 1:
        return [SELECTED_COLOR] * n_groups
    palette = LimitedDiscretePalette(number_of_colors=n_groups + 1)
    return [palette[i] for i in range(n_groups)]


def draw_rectangle(
    plot: pg.PlotWidget, rectangle: QRectF, pen: QPen, color: QColor | None = None
) -> QGraphicsRectItem:
    """Draw a rectangle on the plot, which it doesn't rescale: its outline, filled
    with ``color`` if given."""
    item = QGraphicsRectItem(rectangle)
    item.setPen(pen)
    if color is not None:
        item.setBrush(color)
    item.setZValue(20)
    plot.addItem(item, ignoreBounds=True)
    return item


def set_labels(plot: pg.PlotWidget, side: str, labels: list[tuple[float, str]]) -> None:
    """Show ``labels`` (each with its place) on the plot's axis at ``side``, "left" or
    "bottom", such as the names of the groups."""
    axis = plot.getAxis(side)
    axis.setTicks([labels])
    if side == "left":
        # Wide enough for the longest label (pyqtgraph hides labels that don't fit).
        metrics = QFontMetrics(axis.style["tickFont"] or plot.font())
        width = max([metrics.horizontalAdvance(text) for _, text in labels], default=0)
        axis.setWidth(width + 20)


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


class Points(NamedTuple):
    """The drawn points: where they are, in the order of the rows, and the plot's item."""

    x: np.ndarray
    y: np.ndarray
    item: pg.ScatterPlotItem  #: each point's ``data()`` is its row in the table


def draw_points(
    plot: pg.PlotWidget,
    table: Table,
    axes: tuple[Variable, Variable],
    color: Variable | None = None,
    groups: np.ndarray | None = None,
) -> Points:
    """Draw every row of ``table`` at its values of the ``axes`` (x and y), in
    the colour of its value of ``color``, with a ring if it is in one of the
    selection's ``groups`` (a number per row, 0 for none)."""
    x, y = (table.get_column(var) for var in axes)
    rows = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
    points = x[rows], y[rows]
    pen: Any = None
    if groups is not None and groups.any():
        rows = rows[np.argsort(groups[rows] > 0, kind="stable")]  # the selected ones on top
        rings = [None, *(cosmetic_pen(ring, 3) for ring in group_colors(int(groups.max())))]
        pen = [rings[group] for group in groups[rows]]
    brushes: Any = pg.mkBrush(ROWS_COLOR)
    if color is not None:
        codes = table.get_column(color)[rows]
        palette = [pg.mkBrush(c) for c in value_colors(color)]
        gray = pg.mkBrush(MISSING_COLOR)
        brushes = [palette[int(c)] if np.isfinite(c) else gray for c in codes]
    item = pg.ScatterPlotItem(x=x[rows], y=y[rows], data=rows, size=6, pen=pen, brush=brushes)
    plot.addItem(item)
    return Points(*points, item)
