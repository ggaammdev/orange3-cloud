"""The picture of Cloud Distance Map: a matrix as an image, with its trees, labels and
legend around it, laid out as in Orange's Distance Map.

:class:`MapImage` draws a cell for each distance, or for the average of a block of them.
Its coordinates are those of the cells, and its size is that of the items: if the last
block has fewer of them, its cells are smaller. Where cells are smaller than a pixel, each
pixel shows the average of what is under it (:func:`averaged`), so none is left out: Qt would
skip whole rows and columns, even with its smooth transformation. The user selects a
rectangle of cells, as in Orange's widget. :class:`TreeImage` draws the top of a clustering
of any size, for which Orange's dendrogram would need all of the tree.

The classes follow Orange's (``tests/test_orange_copies.py`` names them).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QPointF, QRectF, QSizeF, Qt
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtGui import QFontMetrics, QImage, QPainter, QPainterPath, QPalette, QPen, QTransform
from AnyQt.QtWidgets import QGraphicsGridLayout, QGraphicsRectItem, QGraphicsWidget, QSizePolicy
from Orange.widgets.unsupervised.owdistancemap import GraphicsView, TextList
from Orange.widgets.visualize.utils.heatmap import GradientColorMap, GradientLegendWidget

from orangecontrib.cloud.protocol.distances import TreeTop

__all__ = ["DistanceMapView", "MapImage", "TreeImage", "averaged"]

#: The first position and the one after the last.
Range = tuple[int, int]
LEFT_BUTTON, RIGHT_BUTTON = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton


def averaged(cells: np.ndarray, side: float, n_parts: int) -> np.ndarray:
    """The averages of the rows of ``cells`` in ``n_parts`` equal parts of the ``side``, on
    which each row takes a length of 1 (the last one less, if ``side`` ends in it). A row on
    the edge of a part counts in both, by its share."""
    edges = np.linspace(0, side, n_parts + 1)
    last = np.minimum(edges.astype(int), len(cells) - 1)  # the row at each edge
    sums = np.vstack([np.zeros(cells.shape[1]), np.cumsum(cells, axis=0)])
    up_to = sums[last] + (edges - last)[:, None] * cells[last]
    return np.diff(up_to, axis=0) * (n_parts / side)


class MapImage(pg.ImageItem):
    """The matrix as an image, of which the user selects a rectangle."""

    #: The user selected other cells, or none.
    selectionChanged = Signal()

    def __init__(self, cells: np.ndarray, n_items: int, block: int):
        #: The image for cells smaller than a pixel, and its height and width in pixels.
        self._small: tuple[tuple[int, int], QImage] | None = None
        super().__init__(cells, axisOrder="row-major", autoLevels=False)
        self.n_items, self.block = n_items, block
        #: The labels of the rows and columns, for the tooltips.
        self.texts: Sequence[str] | None = None
        self.setAcceptedMouseButtons(LEFT_BUTTON | RIGHT_BUTTON)
        self.setAcceptHoverEvents(True)
        self._selected: tuple[Range, Range] | None = None  #: cells: rows and columns
        self._pressed: tuple[int, int] | None = None
        self._rectangle = QGraphicsRectItem(self)
        pen = QPen(Qt.GlobalColor.red, 2)
        pen.setCosmetic(True)
        self._rectangle.setPen(pen)
        self._rectangle.hide()

    @property
    def side(self) -> float:
        """The length of a side, in cells; the last one may count less."""
        return self.n_items / self.block

    def setImage(self, *args: Any, **kwargs: Any) -> None:
        """Draw other cells, or the same ones in other colors (pyqtgraph calls it for both)."""
        self._small = None
        super().setImage(*args, **kwargs)

    def paint(self, painter: QPainter, *args: Any) -> None:
        """Average the cells that share a pixel, and keep the edges of larger ones sharp."""
        whole = QRectF(0, 0, self.side, self.side)
        across = painter.combinedTransform().mapRect(whole)
        size = int(np.ceil(across.height())), int(np.ceil(across.width()))
        smooth = QPainter.RenderHint.SmoothPixmapTransform
        if min(across.width(), across.height()) >= self.side:
            painter.setRenderHint(smooth, False)
            super().paint(painter, *args)
        elif min(size) > 0:
            painter.setRenderHint(smooth, True)  # its pixels aren't quite those of the screen
            painter.drawImage(whole, self._small_image(size))

    def _small_image(self, size: tuple[int, int]) -> QImage:
        """The cells averaged for this height and width in pixels, in their colors."""
        if self._small is None or self._small[0] != size:
            cells = averaged(self.image, self.side, size[0])
            cells = averaged(cells.T, self.side, size[1]).T
            image = pg.ImageItem(cells, axisOrder="row-major", levels=self.levels, lut=self.lut)
            image.render()
            self._small = size, image.qimage
        return self._small[1]

    # ------------------------------------------------------------------
    # The selection

    def selected(self) -> tuple[Range, Range] | None:
        """The positions of the items in the selected rows and columns."""
        if self._selected is None:
            return None
        rows, columns = (
            (first * self.block, min(stop * self.block, self.n_items))
            for first, stop in self._selected
        )
        return rows, columns

    def select(self, selected: tuple[Range, Range] | None) -> None:
        """Select the cells with the items at these positions (``None``: nothing)."""
        if selected is not None:
            rows, columns = (
                (first // self.block, -(-stop // self.block)) for first, stop in selected
            )
            selected = rows, columns
        self._set_selected(selected)

    def _set_selected(self, selected: tuple[Range, Range] | None) -> None:
        self._selected = selected
        self._rectangle.setVisible(selected is not None)
        if selected is not None:
            (top, bottom), (left, right) = selected
            corner = QPointF(min(right, self.side), min(bottom, self.side))
            self._rectangle.setRect(QRectF(QPointF(left, top), corner))

    def _cell(self, position: QPointF) -> tuple[int, int]:
        """The cell at ``position``, or the closest one."""
        row, column = (
            min(max(int(np.floor(at)), 0), len(self.image) - 1)
            for at in (position.y(), position.x())
        )
        return row, column

    def _is_inside(self, position: QPointF) -> bool:
        return QRectF(0, 0, self.side, self.side).contains(position)

    def mousePressEvent(self, event: Any) -> None:
        event.accept()
        if event.button() == LEFT_BUTTON and self._is_inside(event.pos()):
            self._pressed = self._cell(event.pos())
            self._drag_to(event.pos())
        elif event.button() == RIGHT_BUTTON and self._selected is not None:
            self._set_selected(None)
            self.selectionChanged.emit()

    def mouseMoveEvent(self, event: Any) -> None:
        event.accept()
        if self._pressed is not None:
            self._drag_to(event.pos())

    def mouseReleaseEvent(self, event: Any) -> None:
        event.accept()
        if event.button() == LEFT_BUTTON and self._pressed is not None:
            self._drag_to(event.pos())
            self._pressed = None
            self.selectionChanged.emit()

    def _drag_to(self, position: QPointF) -> None:
        ends = zip(self._pressed, self._cell(position), strict=True)
        rows, columns = ((min(pair), max(pair) + 1) for pair in ends)
        self._set_selected((rows, columns))

    # ------------------------------------------------------------------
    # Tooltips

    def cell_text(self, row: int, column: int) -> str:
        """What a cell shows: its items, and their distance or the average."""
        distance = f"{self.image[row, column]:.3f}"
        texts = self.texts or [str(i + 1) for i in range(len(self.image))]
        if self.block == 1:
            return f"{texts[row]}, {texts[column]}: {distance}"
        sizes = [min(self.block, self.n_items - i * self.block) for i in (row, column)]
        return (
            f"{distance}: average of {sizes[0] * sizes[1]:,} distances\n"
            f"Rows: {texts[row]}\nColumns: {texts[column]}"
        )

    def hoverMoveEvent(self, event: Any) -> None:
        inside = self._is_inside(event.pos())
        self.setToolTip(self.cell_text(*self._cell(event.pos())) if inside else "")


class TreeImage(QGraphicsWidget):
    """The highest merges of a clustering, on the left or on top of the map."""

    def __init__(self, parent: Any = None, on_top: bool = False):
        super().__init__(parent)
        self._on_top = on_top
        self._path: QPainterPath | None = None
        expanding, preferred = QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        self.setSizePolicy(*((expanding, preferred) if on_top else (preferred, expanding)))

    def set_tree(self, tree: TreeTop | None) -> None:
        """Draw another tree (``None``: nothing)."""
        self.prepareGeometryChange()
        self._path = None if tree is None else _merge_lines(tree)
        self.updateGeometry()
        self.update()

    def sizeHint(self, which: Qt.SizeHint, constraint: QSizeF = QSizeF()) -> QSizeF:  # noqa: B008
        if which == Qt.SizeHint.PreferredSize and self._path is not None:
            # As high as Orange's.
            height = max(10, min(QFontMetrics(self.font()).lineSpacing() * 16, 250))
            return QSizeF(10, height) if self._on_top else QSizeF(height, 10)
        if which == Qt.SizeHint.MinimumSize:
            return QSizeF(10, 10)
        return QSizeF()

    def paint(self, painter: QPainter, option: Any, widget: Any = None) -> None:
        if self._path is None:
            return
        area = self.contentsRect()
        # The path has the items from 0 to 1, and the heights from 0 (the items) to 1.
        if self._on_top:
            place = QTransform(area.width(), 0, 0, -area.height(), area.left(), area.bottom())
        else:
            place = QTransform(0, area.height(), -area.width(), 0, area.right(), area.top())
        pen = QPen(self.palette().color(QPalette.ColorRole.WindowText), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(place.map(self._path))


def _merge_lines(tree: TreeTop) -> QPainterPath:
    """Three lines for each merge: up from one cluster, across, and down to the other."""
    highest = tree.heights.max() or 1.0
    left, right = tree.centers.T / tree.n_items
    low_left, low_right = tree.children.T / highest
    height = tree.heights / highest
    x = np.stack([left, left, right, right], axis=1).ravel()
    y = np.stack([low_left, height, height, low_right], axis=1).ravel()
    connected = np.tile(np.array([1, 1, 1, 0], dtype=np.int32), len(height))
    return pg.arrayToQPath(x, y, connect=connected)


class DistanceMapView(GraphicsView):
    """The map with everything around it."""

    def __init__(self, colors: GradientColorMap):
        super().__init__(background=None)
        self.image: MapImage | None = None
        #: What a report shows.
        self.grid_widget = pg.GraphicsWidget()
        grid = QGraphicsGridLayout()
        self.grid_widget.setLayout(grid)
        self.legend = GradientLegendWidget(0, 1, colors)
        self.legend.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.legend.setMaximumWidth(250)
        self.viewbox = pg.ViewBox(enableMouse=False, enableMenu=False)
        self.viewbox.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.viewbox.setAcceptHoverEvents(False)
        self.trees = TreeImage(self.grid_widget), TreeImage(self.grid_widget, on_top=True)
        fixed, expanding = QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding
        middle = Qt.AlignmentFlag.AlignVCenter
        self.right_labels = TextList(
            alignment=Qt.AlignmentFlag.AlignLeft | middle, sizePolicy=QSizePolicy(fixed, expanding)
        )
        self.bottom_labels = TextList(
            orientation=Qt.Orientation.Horizontal,
            alignment=Qt.AlignmentFlag.AlignRight | middle,
            sizePolicy=QSizePolicy(expanding, fixed),
        )
        for item, row, column in (
            (self.legend, 0, 1),
            (self.trees[1], 1, 1),
            (self.trees[0], 2, 0),
            (self.viewbox, 2, 1),
            (self.right_labels, 2, 2),
            (self.bottom_labels, 3, 1),
        ):
            grid.addItem(item, row, column)
        self.setCentralItem(self.grid_widget)
        self.clear_map()

    def clear_map(self) -> None:
        """Show nothing."""
        if self.image is not None:
            self.viewbox.removeItem(self.image)
            self.image = None
        self.legend.hide()
        self.set_tree(None)
        self.set_labels(None)

    def show_map(self, image: MapImage, tree: TreeTop | None) -> None:
        """Show ``image``, and ``tree`` beside and above it."""
        self.clear_map()
        self.image = image
        # The view box's y goes up.
        image.setTransform(QTransform.fromScale(1, -1))
        self.viewbox.addItem(image)
        self.viewbox.setRange(QRectF(0, -image.side, image.side, image.side), padding=0)
        self.set_tree(tree)

    def set_tree(self, tree: TreeTop | None) -> None:
        """Draw the tree (``None``: nothing) beside and above the map."""
        left, top = self.trees
        for image in self.trees:
            image.set_tree(tree)
            image.setVisible(tree is not None)
        left.setMaximumWidth(0 if tree is None else -1)
        top.setMaximumHeight(0 if tree is None else -1)

    def set_labels(self, texts: list[str] | None) -> None:
        """Write the labels (``None``: none) beside and below the map."""
        for labels in (self.right_labels, self.bottom_labels):
            labels.setItems(texts or [])
            labels.setVisible(bool(texts))
        self.right_labels.setMaximumWidth(-1 if texts else 0)
        self.bottom_labels.setMaximumHeight(-1 if texts else 0)

    def set_colors(self, colors: GradientColorMap) -> None:
        """Color the map and the legend with ``colors``, whose span is that of the map."""
        if self.image is None:
            return
        low, high = colors.span
        shades = np.arange(256) / 255.0
        self.image.setLookupTable(colors.replace(span=(0.0, 1.0)).apply(shades))
        self.image.setLevels((low, high if high > low else low + 1))
        self.legend.show()
        self.legend.setRange(low, high)
        self.legend.setColorMap(colors)
