"""The heat map of Cloud Heat Map: Orange's own drawing of it (``HeatmapGridWidget``, with
its trees, labels, legends and the selection of rows), of what the machine computed.

:func:`grid_parts` puts a :class:`~orangecontrib.cloud.protocol.heat_map.HeatMap` into the
form that Orange's drawing takes, and :class:`HeatMapView` shows it, with the menu of
Orange's Heat Map (zoom, font, aspect ratio) and a tooltip for the cell under the mouse.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
from AnyQt.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from AnyQt.QtGui import QFont, QKeySequence
from AnyQt.QtWidgets import (
    QAction,
    QGraphicsSceneHelpEvent,
    QGraphicsView,
    QMenu,
    QSizePolicy,
    QToolTip,
    QWidget,
)
from Orange.clustering.hierarchical import tree_from_linkage
from Orange.widgets.utils.graphicsscene import GraphicsScene
from Orange.widgets.visualize.owheatmap import GraphicsView
from Orange.widgets.visualize.utils.heatmap import GradientColorMap, HeatmapGridWidget

from orangecontrib.cloud.protocol.heat_map import HeatMap, HeatMapPart

__all__ = ["MISSING_NAME", "HeatMapView", "grid_parts"]

#: Orange's name of the group of rows, or of columns, without a value.
MISSING_NAME = "N/A"
#: The font's size in points, as in Orange's Heat Map.
LEAST_FONT, MOST_FONT = 1, 32


def grid_parts(
    drawn: HeatMap,
    names: Sequence[str],
    row_groups: Sequence[str] | None,
    column_groups: Sequence[str] | None,
) -> HeatmapGridWidget.Parts:
    """What Orange's drawing takes: ``drawn`` with the ``names`` of its columns, and those
    of the groups that its parts are numbered by (``None``: not split)."""

    def item(kind: type, part: HeatMapPart, groups: Sequence[str] | None) -> tuple:
        title = None
        if groups is not None:
            title = MISSING_NAME if part.group is None else groups[part.group]
        tree = None if part.linkage is None else tree_from_linkage(part.linkage)
        return kind(title, part.items, tree)

    values = drawn.values
    return HeatmapGridWidget.Parts(
        rows=[item(HeatmapGridWidget.RowItem, part, row_groups) for part in drawn.rows],
        columns=[
            item(HeatmapGridWidget.ColumnItem, part, column_groups) for part in drawn.column_parts
        ],
        span=(np.nanmin(values), np.nanmax(values)),
        data=values,
        row_names=None,
        col_names=list(names),
    )


class _Scene(GraphicsScene):
    """A scene that asks for the tooltip of a cell before Orange's items show theirs."""

    def __init__(self, tooltip: Callable[[QPointF], str], parent: QWidget):
        super().__init__(parent)
        self._tooltip = tooltip

    def helpEvent(self, event: QGraphicsSceneHelpEvent) -> None:
        """Show the tooltip at the mouse."""
        text = self._tooltip(event.scenePos())
        if text:
            QToolTip.showText(event.screenPos(), text, event.widget())
            event.setAccepted(True)
        else:
            super().helpEvent(event)


class HeatMapView(GraphicsView):
    """Shows one heat map at a time. ``cell_text(row, column)`` gives the tooltip of a cell,
    by its places in the drawn values."""

    #: The user selected other rows.
    rows_selected = Signal()
    #: The user chose in the menu whether to draw square cells.
    aspect_chosen = Signal(bool)

    def __init__(self, cell_text: Callable[[int, int], str], parent: QWidget | None = None):
        super().__init__(
            verticalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOn,
            horizontalScrollBarPolicy=Qt.ScrollBarPolicy.ScrollBarAlwaysOn,
            viewportUpdateMode=QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
            widgetResizable=True,
        )
        if parent is not None:
            self.setParent(parent)
        self._cell_text = cell_text
        self.setScene(_Scene(self._tooltip_at, self))
        #: Orange's drawing, ``None`` for nothing.
        self.grid: HeatmapGridWidget | None = None
        #: The drawn rows of each group of rows, and the columns of each group of columns,
        #: in the order in which they are drawn.
        self.row_order: list[np.ndarray] = []
        self.column_order: list[np.ndarray] = []
        self.keep_aspect = False
        self._font: QFont | None = None  #: the user's, also for the next drawing
        self._add_actions()

    def _add_actions(self) -> None:
        def action(text: str, shortcut: str, change: int) -> QAction:
            added = QAction(text, self, shortcut=QKeySequence(shortcut))
            added.triggered.connect(partial(self.change_font, change))
            added.setShortcutVisibleInContextMenu(True)
            return added

        self._font_actions = [
            action("Increase Font", "ctrl+>", 1),
            action("Decrease Font", "ctrl+<", -1),
        ]
        self.addActions(self._font_actions)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_menu)

    # ------------------------------------------------------------------
    # Drawing

    def clear(self) -> None:
        """Show nothing."""
        if self.grid is not None:
            self.grid.layoutDidActivate.disconnect(self._update_rectangles)
            self.grid.selectionFinished.disconnect(self.rows_selected)
            self.grid = None
        self.row_order, self.column_order = [], []
        self.scene().clear()
        for set_rectangle in (
            self.setSceneRect, self.setHeaderSceneRect, self.setFooterSceneRect,
        ):  # fmt: skip
            set_rectangle(QRectF())

    def draw(self, parts: HeatmapGridWidget.Parts, colors: GradientColorMap) -> HeatmapGridWidget:
        """Show a heat map, and return Orange's drawing for more options. Then call
        :meth:`show_grid`."""
        self.clear()
        self.grid = grid = HeatmapGridWidget()
        grid.setColorMap(colors)
        if self._font is not None:
            grid.setFont(self._font)
        self.scene().addItem(grid)
        grid.setHeatmaps(parts)
        self.row_order = [part.normalized_indices for part in parts.rows]
        self.column_order = [part.normalized_indices for part in parts.columns]
        return grid

    def show_grid(self) -> None:
        """Lay the drawing out in the window, once it has all its options."""
        grid = self.grid
        self._apply_aspect()
        grid.layoutDidActivate.connect(self._update_rectangles)
        grid.selectionFinished.connect(self.rows_selected)
        self.setCentralWidget(grid)

    def _update_rectangles(self) -> None:
        """Keep the columns' labels in view, above and below what is scrolled."""
        rectangle = self.grid.geometry()
        self.scene().setSceneRect(rectangle)
        self.setSceneRect(rectangle)
        self.setHeaderSceneRect(self.grid.headerGeometry())
        self.setFooterSceneRect(self.grid.footerGeometry())

    def set_keep_aspect(self, keep: bool) -> None:
        """Draw square cells, or let the drawing fill the window."""
        self.keep_aspect = keep
        if self.grid is not None:
            self._apply_aspect()

    def _apply_aspect(self) -> None:
        modes, policies = Qt.AspectRatioMode, QSizePolicy.Policy
        keep, policy = self.keep_aspect, self.grid.sizePolicy()
        self.grid.setAspectRatioMode(modes.KeepAspectRatio if keep else modes.IgnoreAspectRatio)
        policy.setVerticalPolicy(policies.Fixed if keep else policies.Preferred)
        self.grid.setSizePolicy(policy)

    def change_font(self, change: int) -> None:
        """Make the names larger or smaller, by points."""
        if self.grid is None:
            return
        size = self.grid.font().pointSizeF() + change
        increase, decrease = self._font_actions
        increase.setEnabled(size <= MOST_FONT)
        decrease.setEnabled(size > LEAST_FONT)
        if size > LEAST_FONT:
            self._font = QFont()
            self._font.setPointSizeF(size)
            self.grid.setFont(self._font)

    def _show_menu(self, position: QPoint) -> None:
        if self.grid is None:
            return
        menu = QMenu(self.viewport())
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addActions(self.viewActions())
        menu.addSeparator()
        menu.addActions(self._font_actions)
        menu.addSeparator()
        aspect = QAction("Keep aspect ratio", menu, checkable=True, checked=self.keep_aspect)
        aspect.toggled.connect(self.aspect_chosen)
        menu.addAction(aspect)
        menu.popup(self.viewport().mapToGlobal(position))

    # ------------------------------------------------------------------
    # The rows

    def rows_in_order(self) -> np.ndarray:
        """All drawn rows, from the top."""
        return np.concatenate([np.empty(0, dtype=int), *self.row_order])

    def cell_at(self, position: QPointF) -> tuple[int, int] | None:
        """The row and the column of the values drawn at a position in the scene."""
        if self.grid is None:
            return None
        for i, heat_maps in enumerate(self.grid.heatmap_widget_grid):
            for j, heat_map in enumerate(heat_maps):
                row, column = heat_map.heatmapCellAt(heat_map.mapFromScene(position))
                if row >= 0:
                    return int(self.row_order[i][row]), int(self.column_order[j][column])
        return None

    def _tooltip_at(self, position: QPointF) -> str:
        cell = self.cell_at(position)
        return "" if cell is None else self._cell_text(*cell)
