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
(those of its Scatter Plot). :class:`BarGraph` also reports where a click was,
and in a :class:`LineGraph` the mouse draws a line instead of a rectangle.
:mod:`.selection` says what a click or a rectangle does to a selection.

:class:`LabelAxis` is an axis with texts, such as the names of many bars or columns.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QLineF, QPointF, QRectF, Qt, Signal
from AnyQt.QtGui import QColor, QFontMetrics, QPen
from AnyQt.QtWidgets import (
    QApplication,
    QGraphicsLineItem,
    QGraphicsRectItem,
    QGraphicsTextItem,
    QWidget,
)
from Orange.data import DiscreteVariable, Table, Variable
from Orange.widgets.utils.colorpalettes import LimitedDiscretePalette
from Orange.widgets.utils.plot import SELECT, OWPlotGUI
from Orange.widgets.visualize.utils.plotutils import AxisItem, InteractiveViewBox

__all__ = [
    "MAX_GROUPS",
    "MAX_POINTS",
    "MISSING_COLOR",
    "BarGraph",
    "LabelAxis",
    "LineGraph",
    "MousePlot",
    "Points",
    "SelectionGraph",
    "add_to_legend",
    "colored_density",
    "cosmetic_pen",
    "density_image",
    "draw_density",
    "draw_image",
    "draw_points",
    "draw_rectangle",
    "draw_selected_rectangles",
    "group_colors",
    "set_labels",
    "value_colors",
]

#: Tables with at most this many rows are drawn as points.
MAX_POINTS = 20_000
#: Orange draws a violin or a line for each value of a column, however many it has.
#: More than this take seconds, and can't be told apart.
MAX_GROUPS = 1000
#: Points and cells without a colour column.
ROWS_COLOR = QColor(0, 80, 200)
#: Rows whose value is missing: points in the colour column, a bar's part.
MISSING_COLOR = QColor(128, 128, 128)
#: A selection of one group, as in Orange's Scatter Plot.
SELECTED_COLOR = QColor(255, 190, 0)
#: Space around all points, as a share of the plot.
PADDING = 0.03
#: Longer labels of a :class:`LabelAxis` are cut off.
LABEL_LENGTH = 40
#: Pixels to the right of a plot, for the last label's end.
LABEL_MARGIN = 30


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
    view_box_class: type[InteractiveViewBox] = InteractiveViewBox
    #: What the modifier keys do, shown while dragging.
    keys = "{ctrl}: Append to group, Shift: Add group, Alt: Remove"

    def __init__(self, on_rectangle: Callable[[QRectF], None], on_clear: Callable[[], None]):
        self._on_rectangle, self._on_clear = on_rectangle, on_clear
        #: What :meth:`show_range` showed last: x and y, and the view's range then.
        self._whole: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._shown: Any = None
        self.view_box = self.view_box_class(self)
        self.plot = pg.PlotWidget(background=None, viewBox=self.view_box)
        self.plot.hideButtons()
        tip = QGraphicsTextItem()
        tip.setHtml(self.keys.format(ctrl="Cmd" if sys.platform == "darwin" else "Ctrl"))
        self.view_box.setDragTooltip(tip)

    def add_buttons(self, box: QWidget) -> None:
        """Add Orange's buttons Select, Pan, Zoom and Reset zoom to ``box``."""
        OWPlotGUI(SimpleNamespace(graph=self)).box_zoom_select(box)

    def show_range(self, x: tuple[float, float], y: tuple[float, float], new: bool) -> None:
        """Show this range, which is also what "Reset zoom" shows from now on. Unless
        the plot is ``new``, the part that the user has zoomed into stays."""
        zoomed = self._whole is not None and self.view_box.viewRange() != self._shown
        self._whole = x, y
        if new or not zoomed:
            self.show_all()

    def show_all(self) -> None:
        """Zoom out to everything that is drawn."""
        if self._whole is None:
            self.view_box.autoRange(padding=PADDING)
            return
        x, y = self._whole
        self.view_box.setRange(xRange=x, yRange=y, padding=PADDING)
        self.view_box.tag_history()  # so that a right click comes back here
        self._shown = self.view_box.viewRange()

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


class _ClickViewBox(InteractiveViewBox):
    """Orange's view box, which also says where a click was."""

    def mouseClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self.graph.clicked(self.mapSceneToView(event.scenePos()))
        else:
            super().mouseClickEvent(event)


class BarGraph(SelectionGraph):
    """A plot in which a click selects what is there, and dragging what is in a
    rectangle, without groups (:func:`~.selection.set_change`)."""

    view_box_class = _ClickViewBox
    keys = "{ctrl}: Add or remove, Shift: Add, Alt: Remove"

    def __init__(self, on_rectangle: Callable[[QRectF], None], on_click: Callable[[QPointF], None]):
        super().__init__(on_rectangle, lambda: None)
        self.clicked = on_click
        self.plot.getPlotItem().setContentsMargins(10, 10, LABEL_MARGIN, 10)


class _LineViewBox(_ClickViewBox):
    """Draws a line where the mouse is dragged to select."""

    def __init__(self, graph: LineGraph):
        super().__init__(graph)
        self.stroke = QGraphicsLineItem()
        self.stroke.setPen(cosmetic_pen(QApplication.palette().text().color(), 2))
        self.stroke.setZValue(1e9)
        self.stroke.hide()
        self.addItem(self.stroke, ignoreBounds=True)

    def mouseDragEvent(self, event: Any, axis: int | None = None) -> None:
        left = event.button() == Qt.MouseButton.LeftButton
        if self.graph.state != SELECT or axis is not None or not left:
            super().mouseDragEvent(event, axis)
            return
        event.accept()
        if not self.graph.can_select:
            return
        ends = self.mapToView(event.buttonDownPos()), self.mapToView(event.pos())
        self.stroke.setLine(QLineF(*ends))
        self.stroke.setVisible(not event.isFinish())
        self.scene().drag_tooltip.setVisible(not event.isFinish())
        if event.isFinish():
            self.graph.line_drawn(*ends)


class LineGraph(BarGraph):
    """A plot in which the mouse draws a line, to select what it crosses."""

    view_box_class = _LineViewBox

    def __init__(
        self, on_line: Callable[[QPointF, QPointF], None], on_click: Callable[[QPointF], None]
    ):
        super().__init__(lambda _: None, on_click)
        self.line_drawn = on_line
        #: Whether there is something to select.
        self.can_select = True


class LabelAxis(AxisItem):
    """A bottom axis with texts at given places, such as the names of the bars. It
    leaves out those that would overlap; zooming in shows them."""

    def __init__(self, rotate_ticks: bool = False):
        super().__init__("bottom", rotate_ticks=rotate_ticks)
        self.enableAutoSIPrefix(False)
        # How far labels may stick out: pyqtgraph measures rotated ones as if they weren't.
        self.setStyle(hideOverlappingLabels=1000 if rotate_ticks else LABEL_MARGIN)
        self._places, self._texts = np.empty(0), []

    def set_labels(self, places: Any, texts: list[str]) -> None:
        """Show ``texts`` at ``places``, in ascending order."""
        self._places = np.asarray(places, dtype=float)
        self._texts = [
            text if len(text) <= LABEL_LENGTH else f"{text[: LABEL_LENGTH - 1]}…" for text in texts
        ]
        self.picture = None
        self.update()

    def labels(self) -> list[tuple[float, str]]:
        """All the places and texts."""
        return list(zip(self._places.tolist(), self._texts, strict=True))

    def tickValues(self, low: float, high: float, size: float) -> list[tuple[float, list[float]]]:
        """The places of the labels that have room."""
        metrics = QFontMetrics(self.style["tickFont"] or self.font())
        pixels = size / ((high - low) or 1)
        shown: list[float] = []
        free = -LABEL_MARGIN  # where the last label ends
        for i in range(*np.searchsorted(self._places, (low, high + 1e-9))):
            middle = (self._places[i] - low) * pixels
            if self.style["rotateTicks"]:
                half = metrics.height() / 2
            else:
                half = metrics.horizontalAdvance(self._texts[i]) / 2 + 4
            if middle - half >= free and middle + half <= size + LABEL_MARGIN:
                shown.append(float(self._places[i]))
                free = middle + half
        return [(1, shown)]

    def tickStrings(self, values: list[float], _: float, __: float) -> list[str]:
        """The texts at the places ``values``."""
        return [self._texts[i] for i in np.searchsorted(self._places, values)]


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


def draw_selected_rectangles(
    plot: pg.PlotWidget, rectangles: list[tuple[int, QRectF]], n_groups: int
) -> None:
    """Draw the ``rectangles`` of a selection of ``n_groups`` groups, each with its group;
    dashed for those that take rows out of it (group 0)."""
    colors = [MISSING_COLOR, *group_colors(n_groups)]
    for group, rectangle in rectangles:
        style = Qt.PenStyle.SolidLine if group else Qt.PenStyle.DashLine
        draw_rectangle(plot, rectangle, cosmetic_pen(colors[group], 3 if group else 2, style))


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
    its most common group, or gray if none of its rows has one."""
    if group_counts is None or not colors:
        return colored_density(counts, np.array(ROWS_COLOR.getRgb()[:3]))
    palette = np.array([c.getRgb()[:3] for c in colors], dtype=np.ubyte)
    rgb = palette[np.argmax(group_counts, axis=0)]
    rgb[group_counts.sum(axis=0) == 0] = MISSING_COLOR.getRgb()[:3]
    return colored_density(counts, rgb)


def colored_density(counts: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """An RGBA image of a 2D histogram (x first) with one colour or one per cell, whose
    opacity grows with the logarithm of the count."""
    image = np.zeros((*counts.shape, 4), dtype=np.ubyte)
    top = np.log1p(counts.max()) or 1.0
    image[..., 3] = (np.log1p(counts) / top * 230).astype(np.ubyte)
    image[..., 3][counts > 0] = np.maximum(image[..., 3][counts > 0], 25)
    image[..., :3] = rgb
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
    draw_image(plot, image, stats["x_edges"], stats["y_edges"])
    return counts


def draw_image(plot: pg.PlotWidget, image: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:
    """Draw the ``image`` of a 2D histogram whose cells have the edges ``x`` and ``y``."""
    item = pg.ImageItem(image, axisOrder="col-major")  # image[x, y]
    item.setRect(QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
    item.setZValue(-1)
    plot.addItem(item)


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
