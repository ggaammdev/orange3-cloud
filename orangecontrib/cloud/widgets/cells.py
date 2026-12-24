"""What Cloud Mosaic Display and Cloud Sieve Diagram share: plots of rectangles, one for
each combination of the values of some columns, as large as its share of the rows.

The machine counts all rows (the ``contingency`` statistics) and puts numeric columns into
bins, as Orange does. The user clicks cells to select them. Their rows go on as cloud
tables: the ones with these values, or within the bins, whose limits are those of the
counts. The two widgets also rank combinations of columns (:mod:`.vizrank`).

The drawing is on a ``QGraphicsScene``, with the texts and rectangles of Orange's own
widgets. Names that don't fit are cut off or left out, where Orange's lie on top of each
other. The cells' tooltips have them all.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from AnyQt.QtCore import QSize, Qt, Signal
from AnyQt.QtGui import QFontMetricsF, QPainter
from AnyQt.QtWidgets import QGraphicsScene, QWidget
from Orange.data import DiscreteVariable, Variable
from Orange.data.filter import FilterContinuous, FilterDiscrete, IsDefined, Values
from Orange.widgets.settings import ContextSetting
from Orange.widgets.utils import get_variable_values_sorted
from Orange.widgets.visualize.utils import CanvasText, ViewWithPress
from Orange.widgets.widget import Msg

from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.tables import CONTINGENCY_BINS, StatsKind, StatsRequest
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    clicked,
)
from orangecontrib.cloud.widgets.vizrank import RankingViewer

__all__ = [
    "MAX_CELLS",
    "CellView",
    "OWCloudCellViewer",
    "ShownColumn",
    "draw_labels",
    "most_cells",
    "text_size",
]

#: More cells (times the values that colour them) than this can't be told apart, and
#: take longer than a second to draw.
MAX_CELLS = 20_000
#: Pixels that Qt leaves empty around a text, on both sides together.
TEXT_MARGIN = 8
#: Characters that a name must keep when it is cut off, "…" included.
SHORTEST_NAME = 4
#: How far apart names beside the plot must be, in heights of a line.
LINE_SHARE = 0.8

#: A cell: the names of its values or bins, in the order of the columns.
Cell = tuple[str, ...]


@dataclass(frozen=True, eq=False)
class ShownColumn:
    """A column of the plot, with the values that it shows."""

    var: Variable  #: the table's column
    #: With the values drawn and their colours: ``var`` itself, or the bins' names.
    shown: DiscreteVariable
    points: np.ndarray | None  #: where one bin ends and the next one starts

    @classmethod
    def of(cls, var: Variable, column: dict[str, Any]) -> ShownColumn:
        """``var`` as the machine counted it: its part of the ``contingency`` answer."""
        points = column["points"]
        shown = var if points is None else DiscreteVariable(var.name, column["values"])
        return cls(var, shown, points)

    @property
    def values(self) -> tuple[str, ...]:
        """The names of the values or bins."""
        return self.shown.values

    def order(self) -> list[int]:
        """The values' places in the order that Orange's Mosaic Display draws them:
        numbers by their size."""
        places = {value: i for i, value in enumerate(self.values)}
        return [places[value] for value in get_variable_values_sorted(self.shown)]

    def rows(self, value: str) -> list[Any]:
        """The conditions for the rows with this value, or in this bin."""
        if self.points is None:
            return [FilterDiscrete(self.var, [value])]
        i, conditions = self.values.index(value), []
        if i > 0:
            low = float(self.points[i - 1])
            conditions.append(FilterContinuous(self.var, FilterContinuous.GreaterEqual, low))
        if i < len(self.points):
            high = float(self.points[i])
            conditions.append(FilterContinuous(self.var, FilterContinuous.Less, high))
        return conditions or [IsDefined([self.var])]


def most_cells(variables: Iterable[Variable]) -> int:
    """How many combinations of values the columns have, or can have with bins."""
    return math.prod(len(var.values) if var.is_discrete else CONTINGENCY_BINS for var in variables)


class CellView(ViewWithPress):
    """Shows the scene, without scrolling: it is drawn again for each size."""

    resized = Signal()

    def __init__(self, scene: QGraphicsScene, parent: QWidget, handler: Any):
        super().__init__(scene, parent, handler=handler)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.resized.emit()


# --------------------------------------------------------------------------
# Texts


def _metrics(scene: QGraphicsScene) -> QFontMetricsF:
    return QFontMetricsF(scene.font())


def text_size(
    scene: QGraphicsScene, texts: Iterable[str], bold: bool = False
) -> tuple[float, float]:
    """The width of the longest of ``texts`` and the height of a line."""
    longest = max(texts, key=_metrics(scene).horizontalAdvance, default="")
    box = CanvasText(None, longest, bold=bold, show=False).boundingRect()
    return box.width() if longest else 0, box.height()


def draw_labels(
    scene: QGraphicsScene,
    labels: Iterable[tuple[str, float, float]],
    across: float,
    align: Qt.AlignmentFlag,
    longest: float | None = None,
) -> int:
    """Write the names of values along a side of the plot: each has its text, its middle
    and the room that its cells give it. ``across`` is the other coordinate. Along the top
    or bottom, names are cut off to their room; beside the plot, to ``longest``, and names
    that would lie on the last one are left out. Returns the height of the highest."""
    metrics = _metrics(scene)
    line, last, highest = LINE_SHARE * metrics.height(), -math.inf, 0
    for text, middle, room in labels:
        if longest is not None:
            if middle - last < line:
                continue
            last = middle
        width = (room if longest is None else longest + 1) - TEXT_MARGIN
        shown = metrics.elidedText(text, Qt.TextElideMode.ElideRight, max(0, width))
        if shown != text and len(shown) < SHORTEST_NAME:
            continue
        x, y = (middle, across) if longest is None else (across, middle)
        item = CanvasText(scene, shown, x, y, align, tooltip=text if shown != text else None)
        highest = max(highest, int(item.boundingRect().height()))
    return highest


# --------------------------------------------------------------------------


class OWCloudCellViewer(RankingViewer, OWCloudSelectionViewer, openclass=True):
    """Base class of the two widgets: the scene, the counts and the selected cells."""

    graph_name = "canvas"  # QGraphicsScene

    class Error(OWCloudSelectionViewer.Error):
        too_many_cells = Msg(
            "The chosen columns have {:,} combinations of values, and at most {:,} can be "
            "drawn. Choose fewer or other columns, or merge rare values with Cloud Categories."
        )

    class Warning(OWCloudSelectionViewer.Warning):
        no_columns = Msg("The table has no categorical or numeric columns.")

    #: The selected cells.
    selection: tuple[Cell, ...] = ContextSetting((), schema_only=True)

    def __init__(self):
        super().__init__()
        #: The drawn columns whose values make the cells, from the last result.
        self.columns: list[ShownColumn] = []
        #: The rows with each combination of values, the last place of each dimension for
        #: the missing ones; ``None`` without a result.
        self.counts: np.ndarray | None = None
        #: The drawn rectangles.
        self.cells: dict[Cell, Any] = {}
        self.canvas = QGraphicsScene(self)
        self.canvas_view = CellView(self.canvas, self.mainArea, self._select_nothing)
        self.canvas_view.resized.connect(self.redraw)

    def sizeHint(self) -> QSize:
        """Room for the plot beside the controls."""
        return QSize(1000, 640)

    def clear_view(self) -> None:
        super().clear_view()
        self.Error.too_many_cells.clear()
        self.Warning.no_columns.clear()
        self.selection = ()

    def first_columns(self, name: str) -> tuple[Variable | None, Variable | None]:
        """The two columns to show first of new data: the first ones that the setting
        ``name`` has to choose from, or the only one twice."""
        columns = [var for var in self._column_models[name] if isinstance(var, Variable)]
        self.Warning.no_columns(shown=not columns)
        if not columns:
            return None, None
        return columns[0], columns[min(1, len(columns) - 1)]

    def fetch_counts(self, variables: list[Variable]) -> None:
        """Have the rows with each combination of the values of ``variables`` counted, and
        draw them; or say that there would be too many cells."""
        n_cells = most_cells(variables)
        self.Error.too_many_cells(n_cells, MAX_CELLS, shown=n_cells > MAX_CELLS)
        if n_cells > MAX_CELLS:
            self.show_nothing()
            return
        domain = self.data.domain
        request = StatsRequest(
            kind=StatsKind.CONTINGENCY, columns=[domain.index(var) for var in variables]
        )

        def show(result: Any) -> None:
            answer = result.stats["stats"]
            self.counts = answer["counts"]
            self.show_columns(
                [ShownColumn.of(*c) for c in zip(variables, answer["columns"], strict=True)]
            )
            self.replot()

        self.fetch_stats({"stats": request}, show)

    def show_columns(self, columns: list[ShownColumn]) -> None:
        """Take the columns of a result, before it is drawn."""
        self.columns = columns

    def replot(self) -> None:
        """Draw the last result."""
        self.canvas.clear()
        view = self.canvas_view
        view.setSceneRect(0, 0, view.width(), view.height())
        self.cells = {}
        if self.result is None:
            return  # a saved selection waits for it
        empty = [column.var.name for column in self.columns if not column.values]
        if empty:
            self.write(f"'{empty[0]}' has no values.")
        elif not self.result.info.n_rows:
            self.write("The table has no rows.")
        else:
            self.draw()
        if self.cells:  # not in a window that is too small to draw them
            self.selection = tuple(cell for cell in self.selection if cell in self.cells)
            self.draw_selection()

    def write(self, text: str) -> None:
        """Show a text instead of cells, and select nothing."""
        self.selection = ()
        middle = self.canvas_view.width() / 2, self.canvas_view.height() / 2
        CanvasText(self.canvas, text, *middle, Qt.AlignmentFlag.AlignCenter)

    def draw(self) -> None:
        """Draw the cells of :attr:`counts` and fill :attr:`cells`. Override."""

    def draw_selection(self) -> None:
        """Show which of the drawn cells are selected. Override."""

    # ------------------------------------------------------------------
    # Selection

    def press_cell(self, cell: Cell, event: Any) -> None:
        """The mouse button went down on a cell."""
        if event.button() == Qt.MouseButton.LeftButton and self.up_to_date:
            self._select(clicked(self.selection, cell, event.modifiers()))

    def _select_nothing(self) -> None:
        if self.up_to_date:
            self._select(())

    def _select(self, cells: tuple[Cell, ...]) -> None:
        self.selection = cells
        self.draw_selection()
        self.commit.deferred()

    def _selected_rows(self) -> list[Values]:
        """The rows of each selected cell."""
        return [
            Values([
                condition
                for column, value in zip(self.columns, cell, strict=False)
                for condition in column.rows(value)
            ])
            for cell in self.selection
        ]  # fmt: skip

    def selected_table(self) -> RemoteTable | None:
        if self.result is None or not self.selection:
            return None
        return Values(self._selected_rows(), conjunction=False)(self.data)

    def annotated_table(self) -> RemoteTable | None:
        if self.result is None:
            return None
        marks = [(1, rows) for rows in self._selected_rows()]
        return annotated_rows(self.data, [annotation(marks)])

    def send_report(self) -> None:
        """Report the plot."""
        if self.result is not None:
            self.report_plot()
