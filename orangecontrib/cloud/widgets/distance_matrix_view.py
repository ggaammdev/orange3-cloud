"""The table of Cloud Distance Matrix: all rows and columns of a matrix that is on the
machine, with only the distances on the screen, and a margin, in memory.

:class:`CellsModel` has a row and a column for each item. It shows the last
:class:`~.distances_viewer.CellsPage` that it got, with the colors of Orange's Distance
Matrix, and the cells outside it are empty. :class:`MatrixView` says which page it needs
(:attr:`~MatrixView.moved` and :meth:`~MatrixView.wanted`): what is visible, and half as
much again on each side, so that small moves show at once. All columns are as wide as the
widest number or label seen, because Orange's way, a width for each column's contents,
would need them all.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtGui import QBrush, QColor, QFont, QFontMetrics
from AnyQt.QtWidgets import QHeaderView
from Orange.widgets.utils import colorpalettes
from Orange.widgets.utils.distmatrixmodel import DistMatrixView
from Orange.widgets.utils.itemdelegates import FixedFormatNumericColumnDelegate

from orangecontrib.cloud.protocol.distances import MatrixCells, MatrixInfo
from orangecontrib.cloud.widgets.distances_viewer import CellsPage
from orangecontrib.cloud.widgets.selection import Range

__all__ = ["CellsModel", "MatrixView"]

HORIZONTAL, VERTICAL = Qt.Orientation.Horizontal, Qt.Orientation.Vertical
DISPLAY = Qt.ItemDataRole.DisplayRole
BACKGROUND, FOREGROUND = Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole

#: Milliseconds from a move to asking for the page: scrolling is many small ones.
MOVE_WAIT = 40
#: The widest column for a label, in pixels. Longer ones are cut, and tooltips have them.
WIDEST_LABEL = 160


def _color_scale(low: float, high: float) -> tuple[float, np.ndarray, int, int]:
    """The span of Orange's color scale, its brushes, the one of 0, and how many there are
    from there to the span: green, or two colors if there are negative distances."""
    if low < 0:
        palette = colorpalettes.ContinuousPalettes["diverging_tritanopic_cwr_75_98_c20"]
        return max(-low, high), np.array([QBrush(color) for color in palette.qcolors]), 127, 128
    greens = [QBrush(QColor.fromHsv(120, int(i / 255 * 170), 255)) for i in range(256)]
    return high, np.array(greens), 0, 255


class CellsModel(QAbstractTableModel):
    """A row and a column for each item, with the distances of one page."""

    def __init__(self, parent: Any = None):
        super().__init__(parent)
        self.info: MatrixInfo | None = None
        self.page: CellsPage | None = None
        self.span = 0.0
        self._brushes: np.ndarray | None = None
        self._colors: np.ndarray | None = None  #: the brush of each cell
        self._header_font = QFont()
        self._header_font.setBold(True)

    def set_matrix(self, info: MatrixInfo | None) -> None:
        """Show another matrix (``None``: nothing), without its distances for now."""
        self.beginResetModel()
        self.info, self.page = info, None
        if info is not None:
            self.span, self._brushes, self._zero, self._most = _color_scale(
                info.least, info.largest
            )
        self.endResetModel()

    def set_page(self, page: CellsPage) -> None:
        """Show the distances and labels of ``page``."""
        self.page = page
        shares = np.clip(page.cells.cells / (self.span or 1.0), -1, 1)  # some may be infinite
        shares = np.nan_to_num(shares)
        self._colors = self._zero + (shares * self._most).astype(int)
        last = self.info.n_items - 1
        self.dataChanged.emit(self.index(0, 0), self.index(last, last))
        for orientation in (HORIZONTAL, VERTICAL):
            self.headerDataChanged.emit(orientation, 0, last)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() or self.info is None else self.info.n_items

    columnCount = rowCount

    def _on_page(self, row: int, column: int) -> tuple[int, int] | None:
        """The cell's place on the page, if it is there."""
        page = self.page
        if page is None or not page.covers((row, row + 1), (column, column + 1)):
            return None
        return row - page.rows[0], column - page.columns[0]

    def data(self, index: QModelIndex, role: int = DISPLAY) -> Any:
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role == FixedFormatNumericColumnDelegate.ColumnDataSpanRole:
            return 0.0, self.span
        if role not in (DISPLAY, BACKGROUND, FOREGROUND):
            return None
        row, column = index.row(), index.column()
        cell = self._on_page(row, column)
        if cell is None:
            return None
        if role == FOREGROUND:
            return QColor(Qt.GlobalColor.black)  # the background is light
        if role == BACKGROUND:
            return self._brushes[self._colors[cell]]
        if row == column and self.info.zero_diagonal:
            return None
        return float(self.page.cells.cells[cell])

    def _header(self, section: int, vertical: bool) -> tuple[str, QColor | None] | None:
        """The label of a row or column that is on the page, and its color."""
        page = self.page
        if page is None:
            return None
        if vertical:
            (first, stop), labels, colors = page.rows, page.cells.row_labels, page.row_colors
        else:
            (first, stop), labels = page.columns, page.cells.column_labels
            colors = page.column_colors
        if labels is None or not first <= section < stop:
            return None
        color = None if colors is None else colors[section - first].lighter(150)
        return labels.texts[section - first], color

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = DISPLAY) -> Any:
        if role == Qt.ItemDataRole.FontRole:
            return self._header_font
        if role not in (DISPLAY, Qt.ItemDataRole.ToolTipRole, BACKGROUND, FOREGROUND):
            return None
        header = self._header(section, orientation == VERTICAL)
        if header is None:
            return "" if role == DISPLAY else None  # else Qt shows the number
        text, color = header
        if role in (DISPLAY, Qt.ItemDataRole.ToolTipRole):
            return text
        if color is None:
            return None
        if role == BACKGROUND:
            return QBrush(color)
        return QColor(Qt.GlobalColor.black if color.value() > 128 else Qt.GlobalColor.white)


class MatrixView(DistMatrixView):
    """Orange's view of a distance matrix, for one with many rows and columns."""

    #: The view shows, or is about to show, another part of the matrix.
    moved = Signal()

    def __init__(self, parent: Any = None):
        super().__init__(parent)
        for header in (self.horizontalHeader(), self.verticalHeader()):
            header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
            header.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.setVerticalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollMode(self.ScrollMode.ScrollPerPixel)
        self._wait = QTimer(self, interval=MOVE_WAIT, singleShot=True)
        self._wait.timeout.connect(self.moved)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            bar.valueChanged.connect(self.look_again)

    def look_again(self) -> None:
        """Emit :attr:`moved` soon."""
        if not self._wait.isActive():
            self._wait.start()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.look_again()

    def visible(self) -> tuple[Range, Range]:
        """The rows and the columns that are on the screen."""
        port, n = self.viewport(), self.model().rowCount()
        row, last_row = self.rowAt(0), self.rowAt(port.height() - 1)
        column, last_column = self.columnAt(0), self.columnAt(port.width() - 1)
        rows = max(row, 0), n if last_row < 0 else last_row + 1
        return rows, (max(column, 0), n if last_column < 0 else last_column + 1)

    def wanted(self) -> tuple[Range, Range]:
        """The rows and columns of the page to ask for: the visible ones, and half as many
        on each side."""
        n = self.model().rowCount()

        def with_margin(shown: Range) -> Range:
            margin = (shown[1] - shown[0] + 1) // 2
            return max(0, shown[0] - margin), min(n, shown[1] + margin)

        rows, columns = self.visible()
        return with_margin(rows), with_margin(columns)

    # ------------------------------------------------------------------
    # Sizes

    def reset_sizes(self) -> None:
        """Make the sections fit the numbers of a new matrix."""
        size = self.sizeHintForIndex(self.model().index(0, 0))
        self.verticalHeader().setDefaultSectionSize(size.height())
        self.horizontalHeader().setDefaultSectionSize(size.width())
        self.verticalHeader().setFixedWidth(self._label_width([]))

    def show_labels(self, shown: bool) -> None:
        """Show or hide the headers with the labels, fitted to the numbers again."""
        self.reset_sizes()
        self.horizontalHeader().setVisible(shown)
        self.verticalHeader().setVisible(shown)

    def fit_labels(self, page: MatrixCells) -> None:
        """Make the sections wide enough for the labels of a page."""
        rows, columns = self.verticalHeader(), self.horizontalHeader()
        if page.row_labels is not None:
            rows.setFixedWidth(max(rows.width(), self._label_width(page.row_labels.texts)))
        if page.column_labels is not None:
            width = self._label_width(page.column_labels.texts)
            columns.setDefaultSectionSize(max(columns.defaultSectionSize(), width))

    def _label_width(self, texts: list[str]) -> int:
        font = QFont(self.font())
        font.setBold(True)
        metrics = QFontMetrics(font)
        widest = max(map(metrics.horizontalAdvance, texts), default=0)
        return min(widest, WIDEST_LABEL) + 2 * metrics.averageCharWidth() + 6
