"""Cloud Mosaic Display: Orange's Mosaic Display for a cloud table.

The machine counts, on all rows, how many have each combination of the values of up to
four columns and of the one that colours the cells (the ``contingency`` statistics),
numeric columns in the four bins that Orange makes. The widget draws the cells
(:mod:`.mosaic`) from these counts: coloured by how the values of a column are distributed
in each, or by how far their rows are from the number expected if the columns were
independent (Pearson residuals). "Find Informative Mosaics" ranks the combinations of
columns on the machine (:mod:`.vizrank`). The rows of the selected cells go on as cloud
tables.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor, QPen
from AnyQt.QtWidgets import QGraphicsItemGroup, QGraphicsLineItem
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils import to_html
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owmosaic import MosaicVizRank
from Orange.widgets.visualize.utils import CanvasRectangle, CanvasText
from Orange.widgets.visualize.utils.plotutils import wrap_legend_items
from Orange.widgets.visualize.utils.vizrank import RunState, VizRankDialog, VizRankMixin

from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.cells import (
    MAX_CELLS,
    OWCloudCellViewer,
    ShownColumn,
    draw_labels,
    text_size,
)
from orangecontrib.cloud.widgets.mosaic import Mosaic, Square, expected_rows
from orangecontrib.cloud.widgets.plots import MISSING_COLOR, value_colors
from orangecontrib.cloud.widgets.vizrank import JobRanking

__all__ = ["CloudMosaicRank", "OWCloudMosaicDisplay", "residual_color"]

VARIABLES = ("variable1", "variable2", "variable3", "variable4")
#: As in Orange: pixels between the mosaic and the names of values, and from these to the
#: column's name, the width of the bar with the distribution in all rows, and the widest
#: names of values beside the mosaic.
VALUE_OFFSET, NAME_OFFSET, BAR_WIDTH, MOST_LABEL_WIDTH = 3, 20, 5, 150
#: The colours for residuals from 0, 2, 4 and 8 on, below and above the expected rows.
REDS = [QColor(255, light, light) for light in (255, 200, 100, 0)]
BLUES = [QColor(light, light, 255) for light in (255, 210, 110, 0)]
RESIDUALS = ("<-8", "-8:-4", "-4:-2", "-2:2", "2:4", "4:8", ">8")


def residual_color(residual: float) -> QColor:
    """The colour of a cell for its standardized Pearson residual."""
    if not residual:
        return REDS[0]
    return (BLUES if residual > 0 else REDS)[max(0, min(int(math.log2(abs(residual))), 3))]


class CloudMosaicRank(JobRanking, MosaicVizRank):
    """ "Find Informative Mosaics", with the scores from the machine."""

    def prepare_run(self) -> None:
        self.n_skipped = 0
        VizRankDialog.prepare_run(self)  # without Orange's counts of the placeholder row

    def job_params(self) -> dict[str, Any]:
        least, end = self.attr_range()
        color = self.attr_color
        return {
            "plot": "mosaic",
            "max_cells": MAX_CELLS,
            "least": least,
            "most": end - 1,
            "color": None if color is None else self.table.domain.index(color),
            "sort": True,
        }


class OWCloudMosaicDisplay(OWCloudCellViewer, VizRankMixin(CloudMosaicRank)):
    """How many rows have each combination of the values of up to four columns."""

    name = "Cloud Mosaic Display"
    description = (
        "The combinations of the values of up to four columns of a cloud table, as cells "
        "with the size of their number of rows, counted on all rows."
    )
    icon = "icons/CloudMosaicDisplay.svg"
    category = sections.VISUALIZE
    priority = 220
    keywords = "cloud, mosaic display, contingency, residuals"

    variable1 = ContextSetting(None)
    variable2 = ContextSetting(None)
    variable3 = ContextSetting(None)
    variable4 = ContextSetting(None)
    variable_color = ContextSetting(None)
    #: "Compare with total": the distribution of the colours in all rows, in each cell.
    use_boxes = Setting(True)
    #: How many columns the ranked mosaics have: the place in the dialog's list.
    vizrank_attr_range_index = Setting(6)

    def __init__(self):
        super().__init__()
        #: The column that colours the cells, ``None`` for Pearson residuals.
        self.color: ShownColumn | None = None
        box = gui.vBox(self.controlArea, box=True)
        for name in VARIABLES:
            none = {} if name == "variable1" else {"placeholder": "(None)"}
            self.add_column_choice(box, name, self._model(**none), callback=self._column_chosen)
        box.layout().addWidget(self.vizrank_button("Find Informative Mosaics"))
        self.vizrankSelectionChanged.connect(self._show_columns_of)
        self.vizrankRunStateChanged.connect(self._ranking_changed)
        box = gui.vBox(self.controlArea, box="Interior Coloring")
        self.add_column_choice(
            box, "variable_color", self._model(placeholder="(Pearson residuals)"),
            callback=self._color_chosen,
        )  # fmt: skip
        self.bar_button = gui.checkBox(
            box, self, "use_boxes", "Compare with total", callback=self.redraw
        )
        gui.rubber(self.controlArea)
        self.add_send_button()
        self.mainArea.layout().addWidget(self.canvas_view)

    @staticmethod
    def _model(**options: Any) -> DomainModel:
        return DomainModel(DomainModel.MIXED, valid_types=DomainModel.PRIMITIVE, **options)

    # ------------------------------------------------------------------
    # The columns

    @OWCloudCellViewer.Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input: with the combinations of its columns to score."""
        super().set_data(data)
        self._prepare_ranking()

    def choose_columns(self, domain: Domain) -> None:
        self.variable1, self.variable2 = self.first_columns("variable1")
        self.variable_color = domain.class_var

    def _prepare_ranking(self) -> None:
        """Rank the combinations of all columns but the one that colours them."""
        color = self.variable_color
        columns = [var for var in self._column_models["variable1"] if var is not color]
        if self.data is None or len(columns) < 2 or self.data.ref.n_rows in (0, 1):
            self.disable_vizrank("Not enough data")
            return
        index = self.vizrank_attr_range_index
        if color is None and index == 0:  # a single column has no residuals
            index = 1
        data = self.data.transform(Domain(columns, color))
        self.init_vizrank(data, attr_color=color, attr_range_index=index)

    def _ranking_changed(self, state: int, settings: dict[str, Any]) -> None:
        if state == RunState.Running:
            self.vizrank_attr_range_index = settings["attr_range_index"]

    def shown_variables(self) -> list[Variable]:
        """The chosen columns, without the one that colours the cells."""
        return [var for var in (getattr(self, name) for name in VARIABLES) if var is not None]

    def _column_chosen(self) -> None:
        self._show_new_columns()
        self.vizrankAutoSelect.emit(self.shown_variables())

    def _show_columns_of(self, columns: tuple[Variable | None, ...]) -> None:
        """Show the combination chosen in the ranking."""
        if list(columns) != [getattr(self, name) for name in VARIABLES]:
            for name, var in zip(VARIABLES, columns, strict=True):
                setattr(self, name, var)
            self._show_new_columns()

    def _show_new_columns(self) -> None:
        self.selection = ()
        self.refresh()

    def _color_chosen(self) -> None:
        self._prepare_ranking()
        self.refresh()

    def refresh(self) -> None:
        """Have the rows with each combination of values counted."""
        self.bar_button.setEnabled(self.variable_color is not None)
        if self.data is not None and self.variable1 is not None:
            color = [] if self.variable_color is None else [self.variable_color]
            self.fetch_counts([*self.shown_variables(), *color])

    def show_columns(self, columns: list[ShownColumn]) -> None:
        *cells, last = columns if self.variable_color is not None else [*columns, None]
        self.color = last
        super().show_columns(cells)

    # ------------------------------------------------------------------
    # Drawing

    def draw(self) -> None:
        if self.color is not None and not self.color.values:
            self.write(f"'{self.color.var.name}' has no values.")
            return
        counts = self.counts if self.color is None else self.counts.sum(axis=-1)
        square = self._square()
        if square is None:
            return
        mosaic = Mosaic(counts, [column.order() for column in self.columns], square)
        draw_inside = self._draw_residual if self.color is None else self._draw_distribution
        if self.color is None:
            self._expected = expected_rows(counts)
        else:
            self._color_order = self.color.order()
            others = tuple(range(self.counts.ndim - 1))
            self._all_rows = self.counts.sum(axis=others)[self._color_order]
        for codes, edges in mosaic.cells:
            cell = tuple(c.values[i] for c, i in zip(self.columns, codes, strict=False))
            self.cells[cell] = self._rectangle(
                edges, 30, onclick=lambda _, event, cell=cell: self.press_cell(cell, event)
            )
            self.cells[cell].setToolTip(self._values_text(cell) + draw_inside(codes, edges))
        for side, parts in enumerate(mosaic.sides):
            if parts:
                self._draw_names(side, parts, square)

    def _square(self) -> Square | None:
        """The place for the mosaic beside the names and above the legend, which it draws;
        ``None``: the window is too small. The numbers are Orange's."""
        view, columns, scene = self.canvas_view, self.columns, self.canvas
        left, beside, top = 20, 20, 45
        self._label_widths = [0, 0]
        for i, column in enumerate(columns[1::2]):
            height = text_size(scene, [column.var.name], bold=True)[1]
            width = min(int(text_size(scene, column.values)[0]), MOST_LABEL_WIDTH)
            self._label_widths[i] = width
            if i == 0:
                left = beside = 5 + height + VALUE_OFFSET + width
            else:
                beside += height + VALUE_OFFSET + width - 10
        below = top + NAME_OFFSET + VALUE_OFFSET + 35
        legend = self._legend(view.width() - left, 0.3 * view.height())
        box = legend.boundingRect()
        size = min(view.width() - beside - 20, view.height() - below - box.height())
        if size < 0:
            return None
        scene.addItem(legend)
        legend.setPos(left - box.x() + max(0, (size - box.width()) / 2), below + size)
        return Square(left, left + size, top, top + size)

    def _legend(self, width: float, height: float) -> QGraphicsItemGroup:
        """What the colours mean, in lines of at most ``width``. Of many values it has as
        many as fit into ``height``."""
        black = QColor(Qt.GlobalColor.black)
        if self.color is None:
            colors = [*REDS[::-1], *BLUES[1:]]
            entries = [(name, c, black) for name, c in zip(RESIDUALS, colors, strict=True)]
        else:
            colors = value_colors(self.color.shown)
            entries = [(self.color.values[i], colors[i], colors[i]) for i in self.color.order()]
        size, n_shown = 8, min(len(entries), 500)
        while True:
            items = []
            for name, color, edge in entries[:n_shown]:
                item = QGraphicsItemGroup()
                item.addToGroup(
                    CanvasRectangle(None, -size / 2, -size / 2, size, size, edge, color)
                )
                item.addToGroup(CanvasText(None, name, size, 0, Qt.AlignmentFlag.AlignVCenter))
                items.append(item)
            if n_shown < len(entries):
                more = f"and {len(entries) - n_shown:,} more"
                items.append(CanvasText(None, more, 0, 0, Qt.AlignmentFlag.AlignVCenter))
            legend = wrap_legend_items(items, max_width=width, hspacing=20, vspacing=16 + size)
            if n_shown <= 1 or legend.boundingRect().height() <= height:
                return legend
            n_shown = n_shown * 2 // 3

    def _rectangle(
        self, edges: Square, z: int, color: QColor | None = None, **options: Any
    ) -> CanvasRectangle:
        left, right, top, bottom = edges
        colors = {} if color is None else {"pen_color": color, "brush_color": color}
        return CanvasRectangle(
            self.canvas, left, top, right - left, bottom - top, z=z, **colors, **options
        )

    def _draw_names(self, side: int, parts: list, square: Square) -> None:
        """Write a column's name and those of its values along its side of the mosaic."""
        column, align = self.columns[side], Qt.AlignmentFlag
        middle_x, middle_y = (square.left + square.right) / 2, (square.top + square.bottom) / 2
        width = self._label_widths[side // 2]
        aligned, across, name_x, name_y = (
            (align.AlignTop | align.AlignHCenter, square.bottom + VALUE_OFFSET,
             middle_x, square.bottom + VALUE_OFFSET + NAME_OFFSET),
            (align.AlignRight | align.AlignVCenter, square.left - VALUE_OFFSET,
             square.left - width - VALUE_OFFSET, middle_y),
            (align.AlignBottom | align.AlignHCenter, square.top - VALUE_OFFSET,
             middle_x, square.top - VALUE_OFFSET - NAME_OFFSET),
            (align.AlignLeft | align.AlignVCenter, square.right + VALUE_OFFSET,
             square.right + width + VALUE_OFFSET, middle_y),
        )[side]  # fmt: skip
        labels = [
            (column.values[code], (start + stop) / 2, stop - start) for code, start, stop in parts
        ]
        draw_labels(self.canvas, labels, across, aligned, longest=width if side % 2 else None)
        CanvasText(
            self.canvas, column.var.name, name_x, name_y, aligned, bold=True, vertical=side % 2 == 1
        )

    # What is in a cell: these draw it, and return its part of the tooltip.

    def _values_text(self, cell: tuple[str, ...]) -> str:
        return "".join(
            f"&nbsp;&nbsp;&nbsp;&nbsp;{to_html(column.var.name)}: <b>{to_html(value)}</b><br/>"
            for column, value in zip(self.columns, cell, strict=False)
        )

    def _draw_residual(self, codes: tuple[int, ...], edges: Square) -> str:
        """The cell's Pearson residual."""
        if len(codes) < len(self.columns) or not (rows := int(self.counts[codes])):
            return "<hr/>No rows"
        expected = float(self._expected[codes])
        residual = (rows - expected) / math.sqrt(expected)
        self._rectangle(edges, -20, residual_color(residual))
        return (
            f"<hr/>Expected instances: {expected:,.1f}<br>Actual instances: {rows:,}<br>"
            f"Standardized (Pearson) residual: {residual:.1f}"
        )

    def _draw_distribution(self, codes: tuple[int, ...], edges: Square) -> str:
        """The colours of the cell's rows, and beside them those of all rows."""
        counts = self.counts[codes] if len(codes) == len(self.columns) else np.zeros(1)
        if not counts.any():
            return "<hr/>No rows"
        order, missing = self._color_order, int(counts[-1])
        colors = value_colors(self.color.shown)
        colors = [*(colors[i] for i in order), MISSING_COLOR]
        rows = [*counts[order].tolist(), missing]
        for color, top, bottom in _shares(rows, colors, edges):
            self._rectangle(edges._replace(top=top, bottom=bottom), -20, color)
        left, right, top, bottom = edges
        if self.use_boxes and right - left > BAR_WIDTH and bottom - top > BAR_WIDTH:
            bar = edges._replace(right=left + BAR_WIDTH)
            for color, start, stop in _shares(self._all_rows.tolist(), colors, bar):
                self._rectangle(bar._replace(top=start, bottom=stop), 20, color)
            line = QGraphicsLineItem(bar.right, top, bar.right, bottom)
            line.setPen(QPen(Qt.GlobalColor.white, 2))
            line.setZValue(30)
            self.canvas.addItem(line)
        n_rows, n_all = sum(rows[:-1]), int(self._all_rows.sum())
        texts = [f"Instances: {n_rows + missing:,}<br>"]
        for i, n, total in zip(order, rows, self._all_rows.tolist(), strict=False):
            share = total / max(1, n_all)
            texts.append(
                f"<b>{to_html(self.color.values[i])}</b>: {n:,} / {100 * n / max(1, n_rows):.1f}% "
                f"(Expected {share * n_rows:,.1f} / {100 * share:.1f}%)"
            )
        if missing:
            texts.append(f"Without a value of {to_html(self.color.var.name)}: {missing:,}")
        return "<hr/>" + "<br/>".join(texts)

    def draw_selection(self) -> None:
        plain, selected = QPen(), QPen(Qt.GlobalColor.black, 3, Qt.PenStyle.DotLine)
        for cell, item in self.cells.items():
            item.setPen(selected if cell in self.selection else plain)


def _shares(
    rows: list[int], colors: list[QColor], edges: Square
) -> Iterator[tuple[QColor, float, float]]:
    """Divide the height of ``edges`` by ``rows``, from the top: each one's colour, and
    where it begins and ends."""
    height, total, done = edges.bottom - edges.top, sum(rows), 0
    for n, color in zip(rows, colors, strict=False):
        if n:
            start, done = done, done + n
            yield color, edges.top + height * start / total, edges.top + height * done / total


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudMosaicDisplay).run()
