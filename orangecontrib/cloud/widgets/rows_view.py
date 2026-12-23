"""One page of a cloud table's rows, as Cloud Data Table shows them: the model
with the page's values, and the view, in which the user selects rows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from AnyQt.QtCore import (
    QAbstractItemModel,
    QAbstractTableModel,
    QItemSelection,
    QItemSelectionModel,
    QItemSelectionRange,
    QModelIndex,
    QSignalBlocker,
    Qt,
    Signal,
)
from AnyQt.QtGui import QBrush, QColor
from AnyQt.QtWidgets import QTableView
from Orange.data import Table
from Orange.widgets.utils.itemselectionmodel import BlockSelectionModel, selection_blocks
from Orange.widgets.utils.tableview import TableView

__all__ = ["RowsModel", "RowsView"]

#: Background of the target and meta columns, as in Orange's Data Table.
CLASS_BRUSH = QBrush(QColor(160, 160, 160, 40))
META_BRUSH = QBrush(QColor(220, 220, 200, 70))

#: The characters of a text that a cell shows. Qt would lay out all of them to fit
#: the column's width, which takes seconds for a million (Cloud Group By's
#: "Concatenate" makes such texts).
MAX_SHOWN = 1_000


class RowsModel(QAbstractTableModel):
    """One page of rows: target, meta and feature columns, as Orange shows
    them; the row headers are the rows' positions in the whole table."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.page: Table | None = None
        self.page_start = 0
        self.columns: list = []
        self._values: list = []
        self._kinds: list[str] = []

    def set_page(self, page: Table | None, start: int = 0) -> None:
        """Show ``page``, whose first row is row ``start`` of the table."""
        self.beginResetModel()
        self.page, self.page_start = page, start
        if page is None:
            self.columns, self._values, self._kinds = [], [], []
        else:
            domain = page.domain
            groups = (("class", domain.class_vars), ("meta", domain.metas),
                      ("attribute", domain.attributes))  # fmt: skip
            self.columns = [var for _, variables in groups for var in variables]
            self._kinds = [kind for kind, variables in groups for _ in variables]
            self._values = [page.get_column(var) for var in self.columns]
        self.endResetModel()

    def rowCount(self, parent: QModelIndex | None = None) -> int:
        valid = parent is not None and parent.isValid()
        return 0 if valid or self.page is None else len(self.page)

    def columnCount(self, parent: QModelIndex | None = None) -> int:
        return 0 if parent is not None and parent.isValid() else len(self.columns)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        col = index.column()
        var = self.columns[col]
        if role == Qt.ItemDataRole.DisplayRole:
            text = var.str_val(self._values[col][index.row()])
            return text if len(text) <= MAX_SHOWN else f"{text[:MAX_SHOWN]}…"
        if role == Qt.ItemDataRole.TextAlignmentRole and var.is_continuous:
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.BackgroundRole:
            kind = self._kinds[col]
            return CLASS_BRUSH if kind == "class" else META_BRUSH if kind == "meta" else None
        return None

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.columns[section].name if section < len(self.columns) else None
        return f"{self.page_start + section + 1:,}"


class _SelectionModel(BlockSelectionModel):
    """Orange's selection model (full rows, or whole blocks of cells), which
    also remembers whether the last change replaced the selection."""

    #: Whether it did, as a click without Ctrl or Shift does.
    replaced = False

    def select(
        self, selection: QItemSelection | QModelIndex, flags: QItemSelectionModel.SelectionFlag
    ) -> None:
        if flags != QItemSelectionModel.SelectionFlag.NoUpdate:
            self.replaced = bool(flags & QItemSelectionModel.SelectionFlag.Clear)
        super().select(selection, flags)


class RowsView(TableView):
    """The view of a page, with the rows and columns selected in it. Its signal
    ``selectionFinished`` is only for the user's changes."""

    #: The user pressed Ctrl+A or the corner button: all rows of the table.
    allSelected = Signal()

    def setModel(self, model: QAbstractItemModel) -> None:
        super().setModel(model)
        full_rows = self.selectionBehavior() == QTableView.SelectionBehavior.SelectRows
        self.setSelectionModel(_SelectionModel(model, self, selectBlocks=not full_rows))

    def selectAll(self) -> None:
        """Instead of selecting the page, emit ``allSelected``."""
        self.allSelected.emit()

    def set_full_rows(self, full_rows: bool) -> None:
        """Select full rows, or else the cells of some columns."""
        behavior = QTableView.SelectionBehavior
        self.setSelectionBehavior(behavior.SelectRows if full_rows else behavior.SelectItems)
        self.selectionModel().setSelectBlocks(not full_rows)

    def was_replaced(self) -> bool:
        """Whether the user's last change replaced the earlier selection,
        rather than extending or reducing it."""
        return self.selectionModel().replaced

    def selected_blocks(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """The selected rows of the page, and columns, as ranges."""
        rows, columns = selection_blocks(self.selectionModel().selection())
        return list(rows), list(columns)

    def show_selection(
        self, rows: Sequence[tuple[int, int]], columns: Sequence[tuple[int, int]]
    ) -> None:
        """Select ranges of the page's rows and columns, without a signal."""
        model, selection = self.model(), QItemSelection()
        for top, bottom in rows:
            for left, right in columns:
                corners = model.index(top, left), model.index(bottom - 1, right - 1)
                selection.append(QItemSelectionRange(*corners))
        blocker = QSignalBlocker(self)
        flags = QItemSelectionModel.SelectionFlag.ClearAndSelect
        self.selectionModel().select(selection, flags)
        blocker.unblock()
