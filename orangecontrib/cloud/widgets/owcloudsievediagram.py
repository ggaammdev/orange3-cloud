"""Cloud Sieve Diagram: Orange's Sieve Diagram for a cloud table.

The machine counts, on all rows, how many have each pair of values of two columns (the
``contingency`` statistics), numeric columns in the four bins that Orange makes. A
cell's sides are the shares of its two values, so its area says how many rows it would
have if the columns were independent. Its colour and the density of its lines say how far
the number that it has is from that. "Score Combinations" ranks all pairs of columns on
the machine (:mod:`.vizrank`). The rows of the selected cells go on as cloud tables.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QRectF, Qt
from AnyQt.QtGui import QBrush, QColor, QPainterPath, QPen
from AnyQt.QtWidgets import QSizePolicy
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting
from Orange.widgets.utils import to_html
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owsieve import SieveRank
from Orange.widgets.visualize.utils import CanvasRectangle, CanvasText
from Orange.widgets.visualize.utils.vizrank import VizRankMixin
from Orange.widgets.widget import AttributeList, Input, Msg

from orangecontrib.cloud.protocol.contingency import ChiSquare
from orangecontrib.cloud.widgets.cells import (
    MAX_CELLS,
    OWCloudCellViewer,
    draw_labels,
    text_size,
)
from orangecontrib.cloud.widgets.vizrank import JobRanking

__all__ = ["CloudSieveRank", "OWCloudSieveDiagram", "cochran_problem", "sieve_lines"]

#: The widest names of values beside the plot, in pixels.
MOST_LABEL_WIDTH = 200
#: Pixels between a cell and its rectangle.
GAP = 2


class CloudSieveRank(JobRanking, SieveRank):
    """ "Score Combinations", with the scores from the machine."""

    def job_params(self) -> dict[str, Any]:
        return {"plot": "sieve", "max_cells": MAX_CELLS}


def _number(value: float) -> str:
    """A number of rows: whole ones without decimals."""
    return f"{value:,.0f}" if value % 1 == 0 else f"{value:,.2f}"


def sieve_color(residual: float) -> QColor:
    """The colour of a cell: blue for more rows than expected, red for fewer."""
    pale = max(int(255 - 20 * abs(residual)), 55)
    if residual > 0:
        return QColor(pale, pale, 255)
    return QColor(255, pale, pale) if residual < 0 else QColor(224, 224, 224)


def sieve_lines(rectangle: QRectF, residual: float) -> QPainterPath:
    """The lines over a cell: denser for more rows than expected, sparser for fewer."""
    distance = 20 - 1.6 * min(residual, 10) if residual > 0 else 20 - 8 * max(residual, -10)
    path = QPainterPath()
    for x in np.arange(distance, rectangle.width(), distance):
        path.moveTo(rectangle.left() + x, rectangle.top())
        path.lineTo(rectangle.left() + x, rectangle.bottom())
    for y in np.arange(distance, rectangle.height(), distance):
        path.moveTo(rectangle.left(), rectangle.top() + y)
        path.lineTo(rectangle.right(), rectangle.top() + y)
    return path


def cochran_problem(expected: np.ndarray) -> str | None:
    """Why the χ² test isn't reliable for these expected numbers of rows (Cochran's rule),
    or ``None``."""
    if (expected < 1 - 1e-12).any():
        return "some expected frequencies are below 1"
    if (expected < 5 - 1e-12).sum() > 0.2 * expected.size:
        return "more than 20% of expected frequencies are below 5"
    return None


class OWCloudSieveDiagram(OWCloudCellViewer, VizRankMixin(CloudSieveRank)):
    """Observed and expected numbers of rows for the pairs of values of two columns."""

    name = "Cloud Sieve Diagram"
    description = (
        "Observed and expected numbers of rows of a cloud table for the pairs of values "
        "of two columns, counted on all rows."
    )
    icon = "icons/CloudSieveDiagram.svg"
    priority = 67
    keywords = "cloud, sieve diagram, contingency, chi square, independence"

    class Inputs(OWCloudCellViewer.Inputs):
        features = Input("Features", AttributeList, doc="The two columns to show.")

    class Warning(OWCloudCellViewer.Warning):
        cochran = Msg("Data does not meet the Cochran's rule\n{}")
        no_input_features = Msg("Features from the input signal are not present in the data")

    attr_x = ContextSetting(None)
    attr_y = ContextSetting(None)

    def __init__(self):
        super().__init__()
        self.input_features: AttributeList | None = None
        #: The numbers of the drawn plot: ``attr_y``'s values by ``attr_x``'s.
        self.chi: ChiSquare | None = None
        self.attr_box = gui.hBox(self.mainArea)
        fixed = QSizePolicy.Policy.Fixed
        for name in ("attr_x", "attr_y"):
            if name == "attr_y":
                gui.widgetLabel(self.attr_box, "\u2717", sizePolicy=(fixed, fixed))
            model = DomainModel(valid_types=DomainModel.PRIMITIVE)
            self.add_column_choice(self.attr_box, name, model, callback=self._column_chosen)
        button = self.vizrank_button("Score Combinations")
        button.setSizePolicy(fixed, fixed)
        self.attr_box.layout().addWidget(button)
        self.vizrankSelectionChanged.connect(self._show_pair)
        self.mainArea.layout().addWidget(self.canvas_view)
        gui.rubber(self.controlArea)
        self.add_send_button()

    # ------------------------------------------------------------------
    # The columns

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input: with the pairs of its columns to score."""
        super().set_data(data)
        self._prepare_ranking()

    def choose_columns(self, domain: Domain) -> None:
        self.attr_x, self.attr_y = self.first_columns("attr_x")

    def _prepare_ranking(self) -> None:
        if self.data is None:
            self.disable_vizrank("No data")
        elif len(self.data.domain.variables) < 2 or self.data.ref.n_rows in (0, 1):
            self.disable_vizrank("Not enough data")
        else:
            self.init_vizrank(self.data, list(self.data.domain.variables))

    def _column_chosen(self) -> None:
        self._show_new_pair()
        self.vizrankAutoSelect.emit([self.attr_x, self.attr_y])

    def _show_pair(self, columns: list[Variable]) -> None:
        """Show the pair chosen in the ranking."""
        if columns != [self.attr_x, self.attr_y]:
            self.attr_x, self.attr_y = columns
            self._show_new_pair()

    def _show_new_pair(self) -> None:
        self.selection = ()
        self.refresh()

    @Inputs.features
    def set_input_features(self, features: AttributeList | None) -> None:
        """Receive the Features input: the first two of them are shown."""
        self.input_features = features
        self.attr_box.setEnabled(True)
        self.refresh()

    def _use_input_features(self) -> None:
        """Show the columns from the Features input, if it has any of the table's."""
        self.Warning.no_input_features.clear()
        self.attr_box.setEnabled(True)
        if self.data is None or not self.input_features:
            return
        known = self._column_models["attr_x"]
        columns = [var for var in self.input_features if var in known]
        if not columns:
            self.Warning.no_input_features()
            return
        self.attr_box.setEnabled(False)
        shown = (columns * 2)[:2]
        if shown != [self.attr_x, self.attr_y]:
            self.attr_x, self.attr_y = shown
            self.selection = ()

    def refresh(self) -> None:
        """Have the rows with each pair of values counted."""
        self._use_input_features()
        if self.data is not None and self.attr_x is not None:
            self.fetch_counts([self.attr_x, self.attr_y])

    # ------------------------------------------------------------------
    # Drawing

    def replot(self) -> None:
        self.chi = None
        self.Warning.cochran.clear()
        super().replot()

    def draw(self) -> None:
        self.chi = chi = ChiSquare.of(self.counts[:-1, :-1].T)
        if not chi.n:
            self.write("No row has a value in both columns.")
            return
        column, row = self.columns
        view, canvas = self.canvas_view, self.canvas
        label_width = min(text_size(canvas, row.values)[0], MOST_LABEL_WIDTH)
        left, top = text_size(canvas, [self.attr_y.name])[1] + label_width, 15
        size = max(min(view.width() - left - 35, view.height() - top - 80), 10)
        # The first value of the column on the vertical axis is at the bottom.
        columns = _places(chi.column_shares, left, size)
        rows = _places(chi.row_shares[::-1], top, size)
        rows = [(len(chi.row_shares) - 1 - i, *place) for i, *place in rows]
        for x, x0, width in columns:
            for y, y0, height in rows:
                self._draw_cell(x, y, QRectF(x0, y0, width, height))
        align = Qt.AlignmentFlag
        draw_labels(
            canvas, [(row.values[y], y0 + height / 2, height) for y, y0, height in rows],
            left, align.AlignRight | align.AlignVCenter, longest=label_width,
        )  # fmt: skip
        below = top + size + draw_labels(
            canvas, [(column.values[x], x0 + width / 2, width) for x, x0, width in columns],
            top + size, align.AlignHCenter | align.AlignTop,
        )  # fmt: skip
        CanvasText(
            canvas, self.attr_y.name, 0, top + size / 2, align.AlignLeft | align.AlignVCenter,
            bold=True, vertical=True,
        )  # fmt: skip
        CanvasText(
            canvas, self.attr_x.name, left + size / 2, below, align.AlignHCenter | align.AlignTop,
            bold=True,
        )  # fmt: skip
        self._write_test(below + 30)

    def _write_test(self, bottom: float) -> None:
        """The χ² test of all cells, and Cochran's rule for it."""
        chi = self.chi
        tooltip = f"{chi.dof:,} degrees of freedom"
        text = f"χ²={chi.chisq:.2f}, p={chi.p:.3f}"
        line = CanvasText(self.canvas, text, 0, bottom, tooltip=tooltip).boundingRect().height()
        CanvasText(self.canvas, f"N = {_number(chi.n)}", 0, bottom - line)
        problem = cochran_problem(chi.expected)
        self.Warning.cochran(problem, shown=problem is not None)

    def _draw_cell(self, x: int, y: int, place: QRectF) -> None:
        cell = self.columns[0].values[x], self.columns[1].values[y]
        residual = self.chi.residuals[y, x]
        # At least a pixel of a cell that has no room for the gaps.
        width, height = (max(size - 2 * GAP, 1) for size in (place.width(), place.height()))
        rectangle = QRectF(place.left() + GAP, place.top() + GAP, width, height)
        item = CanvasRectangle(
            self.canvas, place.left() + GAP, place.top() + GAP, width, height, z=-10,
            onclick=lambda _, event: self.press_cell(cell, event),
        )  # fmt: skip
        item.setBrush(QBrush(sieve_color(residual)))
        color = Qt.GlobalColor.blue if residual > 0 else Qt.GlobalColor.red
        pen = QPen(QColor(color if residual else Qt.GlobalColor.black), 1)
        item.setPen(pen)
        item.setToolTip(self._tooltip(x, y))
        lines = sieve_lines(rectangle, residual)
        if not lines.isEmpty():
            self.canvas.addPath(lines, pen)
        self.cells[cell] = item

    def _tooltip(self, x: int, y: int) -> str:
        chi, texts = self.chi, []
        shares = (chi.column_shares[x], chi.row_shares[y])
        for column, code, share in zip(self.columns, (x, y), shares, strict=True):
            value = column.values[code]
            joined = " = " if column.points is None else " " if value[0] in "<≥" else " in "
            texts.append(
                f"<b>{to_html(column.var.name)}{joined}{to_html(value)}</b>: "
                f"{_number(round(share * chi.n))}/{_number(chi.n)} ({100 * share:.0f} %)"
            )
        numbers = [
            f"&nbsp;&nbsp;&nbsp;{name} {_number(count)} ({100 * count / chi.n:.0f} %)"
            for name, count in (("expected", chi.expected[y, x]), ("observed", chi.observed[y, x]))
        ]
        numbers = "<br/>".join(["<b>combination of values: </b>", *numbers])
        return f"{'<br/>'.join(texts)}<hr/>{numbers}"

    def draw_selection(self) -> None:
        for cell, item in self.cells.items():
            pen = item.pen()
            pen.setWidth(4 if cell in self.selection else 1)
            item.setPen(pen)

    def get_widget_name_extension(self) -> str | None:
        """The columns, for the names of saved pictures."""
        if self.data is None or self.attr_x is None:
            return None
        return f"{self.attr_x.name} vs {self.attr_y.name}"


def _places(shares: np.ndarray, start: float, size: float) -> list[tuple[int, float, float]]:
    """Where the values that some rows have are along one side: the value, where it
    begins, and how long it is."""
    lengths = shares * size
    starts = start + np.cumsum(lengths) - lengths
    return [(i, float(starts[i]), float(length)) for i, length in enumerate(lengths) if length > 0]


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSieveDiagram).run()
