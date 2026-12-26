"""How Cloud Self-Organizing Map draws its map: the cells, a circle or a pie chart in each cell
that has rows, the selected cells and the legend.

The view is Orange's (its ``SomView`` finds the cells that the mouse marks), with the shapes of
Orange's widget, drawn from the counts of the rows in each cell
(:mod:`~orangecontrib.cloud.protocol.self_organizing_map`).
"""

from __future__ import annotations

from collections.abc import Iterable
from html import escape

import numpy as np
from AnyQt.QtCore import QSize, Qt, Signal
from AnyQt.QtGui import QBrush, QColor, QPainter, QTransform
from AnyQt.QtWidgets import (
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
)

# Not its widget class: Orange would register it again, as our widget's module's.
from Orange.widgets.unsupervised import owsom
from Orange.widgets.utils.colorpalettes import LimitedDiscretePalette
from Orange.widgets.visualize.utils import CanvasRectangle, CanvasText
from Orange.widgets.visualize.utils.plotutils import wrap_legend_items

from orangecontrib.cloud.protocol.self_organizing_map import MapGrid
from orangecontrib.cloud.widgets.plots import cosmetic_pen

__all__ = ["MISSING_NAME", "MapView", "counts_text"]

#: How high a row of hexagons is, and how much their pointed ends stick out, in cells.
ROW_HEIGHT, POINT = 0.75**0.5, 1 / 3**0.5
GRID_COLOR, SELECTED_COLOR = QColor(224, 224, 224), QColor(128, 128, 128)
MARKED_COLOR = QColor(224, 255, 255)
ROWS_COLOR = QColor(64, 64, 64)
#: The most of the view that the legend may cover. Of more names, it has the first ones.
LEGEND_SHARE = 0.25
LEGEND_SQUARE = 8
MISSING_NAME = "(N/A)"


def counts_text(names: Iterable[str], colors: Iterable[QColor], counts: np.ndarray) -> str:
    """The tooltip of a cell: how many of its rows have each value, as in Orange."""
    total, no_break = counts.sum(), "\N{NON-BREAKING HYPHEN}"
    lines = [
        f"<tr><td><font color={color.name()}>■</font> <b>{escape(name).replace('-', no_break)}"
        f"</b>:</td><td>{n:,} ({n / total * 100:.1f}&nbsp;%)</td></tr>"
        for name, color, n in zip(names, colors, counts.tolist(), strict=False)
        if n
    ]
    return f'<table style="white-space: nowrap">{"".join(lines)}</table>'


class MapView(owsom.SomView):
    """Shows a map, and says which cells the user selects."""

    resized = Signal()

    def __init__(self):
        super().__init__(QGraphicsScene())
        self.setMinimumSize(400, 400)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.selection_mark_changed.connect(self._mark)
        #: What is drawn; ``None``: nothing.
        self.grid: MapGrid | None = None
        #: The outlines of the cells, by their numbers.
        self.cells: list[QGraphicsItem] = []
        #: The circles or pie charts in the cells.
        self.shapes: dict[int, QGraphicsItem] = {}
        #: The group of each cell (0: not selected), and the cells that the mouse marks.
        self._groups = self._marked = np.empty(0, dtype=int)
        self._shapes_group: QGraphicsItemGroup | None = None
        self._legend: QGraphicsItem | None = None
        #: What the colours mean.
        self.legend_names: list[tuple[str, QColor]] = []

    def sizeHint(self) -> QSize:
        """Large enough for the cells of a large table."""
        return QSize(700, 700)

    def clear(self) -> None:
        """Draw nothing."""
        self.scene().clear()
        self.grid, self.cells, self.shapes, self.legend_names = None, [], {}, []
        self._groups = self._marked = np.empty(0, dtype=int)
        self._shapes_group = self._legend = None

    # ------------------------------------------------------------------
    # The cells

    @property
    def _row_height(self) -> float:
        return ROW_HEIGHT if self.grid.hexagonal else 1.0

    def draw_grid(self, grid: MapGrid) -> None:
        """Draw empty cells."""
        self.clear()
        self.grid = grid
        self.set_dimensions(grid.size_x, grid.size_y, grid.hexagonal)
        pen = cosmetic_pen(GRID_COLOR)
        group = QGraphicsItemGroup()
        for x, y in np.column_stack(grid.places()).tolist():
            if grid.hexagonal:
                cell = QGraphicsPathItem(owsom._hexagon_path)
            else:
                cell = QGraphicsRectItem(-0.5, -0.5, 1, 1)
            cell.setPos(*self._place(x, y))
            cell.setPen(pen)
            group.addToGroup(cell)
            self.cells.append(cell)
        group.setZValue(-200)
        self.scene().addItem(group)
        self._groups = np.zeros(grid.n_cells, dtype=int)
        self._marked = np.zeros(grid.n_cells, dtype=bool)
        self.rescale()

    def _place(self, x: int, y: int) -> tuple[float, float]:
        return x + self.grid.hexagonal * (y % 2) / 2, y * self._row_height

    def draw_shapes(self, shapes: dict[int, QGraphicsItem]) -> None:
        """Draw a shape in each of the cells with these numbers, instead of the last ones."""
        if self._shapes_group is not None:
            self.scene().removeItem(self._shapes_group)
        self.shapes, self._shapes_group = shapes, QGraphicsItemGroup()
        x, y = (places.tolist() for places in self.grid.places())
        for number, shape in shapes.items():
            shape.setPos(*self._place(x[number], y[number]))
            self._shapes_group.addToGroup(shape)
        self.scene().addItem(self._shapes_group)

    # ------------------------------------------------------------------
    # The selection

    def _mark(self, marks: np.ndarray) -> None:
        """The user drags the mouse over cells."""
        if self.grid is not None:
            self._draw_groups(self._groups, marks[self.grid.places()])

    def draw_groups(self, groups: np.ndarray) -> None:
        """Show which cells are selected: the group of each, 0 for none."""
        self._draw_groups(groups, np.zeros(len(groups), dtype=bool))

    def _draw_groups(self, groups: np.ndarray, marked: np.ndarray) -> None:
        n_groups = int(groups.max(initial=0))
        if n_groups == self._groups.max(initial=0):
            changed = (groups != self._groups) | (marked != self._marked)
        else:  # the groups have other colours
            changed = (groups > 0) | (self._groups > 0) | (marked != self._marked)
        self._groups, self._marked = groups.copy(), marked.copy()
        palette = LimitedDiscretePalette(number_of_colors=n_groups + 1)
        brushes = [QBrush(Qt.BrushStyle.NoBrush)]
        brushes += [QBrush(palette[i].lighter(165)) for i in range(n_groups)]
        pens = [cosmetic_pen(GRID_COLOR), cosmetic_pen(SELECTED_COLOR)]
        for number in np.flatnonzero(changed).tolist():
            cell, group = self.cells[number], int(groups[number])
            if marked[number]:
                cell.setBrush(QBrush(MARKED_COLOR))
                cell.setPen(cosmetic_pen(SELECTED_COLOR, 4))
            else:
                cell.setBrush(brushes[group])
                cell.setPen(pens[group > 0])
            cell.setZValue(1 if marked[number] else group)

    # ------------------------------------------------------------------
    # The legend and the size

    def draw_legend(self, names: list[tuple[str, QColor]]) -> None:
        """Show what the colours mean, below the map."""
        self.legend_names = names
        self.rescale()

    def _make_legend(self) -> QGraphicsItem:
        """The legend, with as many names as have room."""
        most, n_names = LEGEND_SHARE * self.height(), len(self.legend_names)
        n_shown = n_names
        while True:
            names = self.legend_names[:n_shown]
            items = [self._legend_item(*name) for name in names]
            if n_shown < n_names:
                items.append(self._legend_item(f"and {n_names - n_shown:,} more", None))
            legend = wrap_legend_items(
                items, hspacing=20, vspacing=16 + LEGEND_SQUARE, max_width=self.width() - 25
            )
            height = legend.boundingRect().height()
            if height <= most or n_shown <= 1:
                return legend
            n_shown = max(1, min(n_shown - 1, int(n_shown * most / height)))

    @staticmethod
    def _legend_item(name: str, color: QColor | None) -> QGraphicsItemGroup:
        item, size = QGraphicsItemGroup(), LEGEND_SQUARE
        if color is not None:
            square = -size / 2, -size / 2, size, size
            item.addToGroup(CanvasRectangle(None, *square, Qt.GlobalColor.gray, color))
        item.addToGroup(CanvasText(None, name, size, 0, Qt.AlignmentFlag.AlignVCenter))
        return item

    def rescale(self) -> None:
        """Fit the map and its legend into the view."""
        if self._legend is not None:
            self.scene().removeItem(self._legend)
            self._legend = None
        if self.grid is None:
            return
        size_x, size_y, hexagonal = self.grid
        height, legend_height, below = self._row_height, 0.0, 1.0
        if self.legend_names:
            self._legend = legend = self._make_legend()
            legend_height, below = legend.boundingRect().height(), 1.5
            legend.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            legend.setTransform(QTransform.fromTranslate(-legend.boundingRect().width() / 2, 0))
            legend.setPos(size_x / 2, (size_y + 0.2 + 0.3 * hexagonal) * height)
            self.scene().addItem(legend)
        scale = min(
            self.width() / (size_x + 1),
            (self.height() - legend_height) / ((size_y + below) * height),
        )
        self.setTransform(QTransform.fromScale(scale, scale))
        if hexagonal:
            self.setSceneRect(
                -0.5,
                -1.5 * POINT,
                size_x,
                (size_y + below) * height + legend_height / scale - POINT,
            )
        else:
            self.setSceneRect(-0.25, -0.25, size_x - 0.5, size_y - 0.5 + legend_height / scale)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self.rescale()
