"""Cloud Distributions: Orange's Distributions for a cloud table.

The machine counts the values (categorical columns) or the rows per bin
(numeric columns) on all rows, split by a categorical column if chosen, and
fits the chosen curve to all rows. The bins are those Orange's Distributions
widget offers, computed from all rows; the "Histogram Data" output has the
same form as Orange's. Bars are selected as in Orange, and their rows go on as
cloud tables: "Selected Data", and "Data" with the columns "Selected" and "Bin".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QColor
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.filter import FilterContinuous, FilterDiscrete, Values
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.annotated_data import ANNOTATED_DATA_FEATURE_NAME
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Output

from orangecontrib.cloud.protocol.recipes.selection import Mark, MarkColumn
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.plots import (
    MousePlot,
    add_to_legend,
    cosmetic_pen,
    value_colors,
)
from orangecontrib.cloud.widgets.selection import (
    BarSelection,
    OWCloudSelectionViewer,
    Range,
    annotated_rows,
    annotation,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult, column_index, first_column

__all__ = ["Bar", "OWCloudDistributions", "bars"]

#: Fitted curves: the name in the widget and the machine's ``fit``.
FITTERS = (
    ("None", None),
    ("Normal", "norm"),
    ("Beta", "beta"),
    ("Gamma", "gamma"),
    ("Rayleigh", "rayleigh"),
    ("Pareto", "pareto"),
    ("Exponential", "expon"),
    ("Kernel density", "kde"),
)
BLUE = QColor(0, 128, 255)
SELECTION_COLOR = QColor(0, 0, 255)


@dataclass
class Bar:
    """One bar: from ``x0`` to ``x1``, with a count per group."""

    x0: float
    x1: float
    freqs: np.ndarray
    desc: str
    n_rows: int  #: its rows, also those whose group is missing, never cumulative


def interval_text(var: Any, x0: float, x1: float, where: tuple[bool, bool, bool, bool]) -> str:
    """A bin's description, as Orange's Distributions writes it; ``where`` is
    (first bin, last bin, one value per bin, cumulative)."""
    first, last, unique, cumulative = where
    sx0, sx1 = var.repr_val(x0), var.repr_val(x1)
    exact = type(var) is ContinuousVariable
    resolution = 10**-var.number_of_decimals if exact else 0
    if cumulative:
        return f"{var.name} < {sx1}"
    if first and last or unique:
        return f"{var.name} = {sx0}"
    if first:
        return f"{var.name} < {sx1}"
    if last:
        return f"{var.name} ≥ {sx0}"
    if sx0 == sx1 or x1 - x0 <= resolution:
        return f"{var.name} = {sx0}"
    return f"{sx0} ≤ {var.name} < {sx1}"


def bars(var: Any, column: dict, cumulative: bool = False) -> list[Bar]:
    """The bars of the machine's ``distribution`` of ``var`` (one column of
    the answer): one per value, or one per bin, cumulative if asked."""
    counts = column.get("counts")
    if counts is None:
        return []
    counts = counts.reshape(len(counts), -1)
    n_rows = (counts.sum(axis=1) + column.get("group_missing", 0)).astype(int).tolist()
    if var.is_discrete:
        return [
            Bar(i - 0.5, i + 0.5, counts[i], value, n_rows[i]) for i, value in enumerate(var.values)
        ]
    edges = column["thresholds"]
    binnings, index = column.get("binnings"), column.get("binning")
    unique = index == 0 and binnings is not None and binnings[0].width is None
    freqs = np.cumsum(counts, axis=0) if cumulative else counts
    last = len(counts) - 1
    return [
        Bar(
            float(x0),
            float(x1),
            freqs[i],
            interval_text(var, x0, x1, (not i, i == last, unique, cumulative)),
            n_rows[i],
        )
        for i, (x0, x1) in enumerate(zip(edges, edges[1:], strict=False))
    ]


def histogram_table(bar_list: list[Bar], group: Any) -> Table:
    """The "Histogram Data" output, as Orange's Distributions makes it."""
    bin_var = DiscreteVariable("Bin", [bar.desc for bar in bar_list])
    count = ContinuousVariable("Count")
    if group is not None:
        rows = [[i, j, f] for i, bar in enumerate(bar_list) for j, f in enumerate(bar.freqs)]
        domain = Domain([bin_var, group, count])
    else:
        rows = [[i, bar.freqs[0]] for i, bar in enumerate(bar_list)]
        domain = Domain([bin_var, count])
    return Table.from_numpy(domain, np.array(rows, dtype=float).reshape(-1, len(domain)))


class OWCloudDistributions(OWCloudSelectionViewer):
    """Distribution of a column of a cloud table, computed on all rows."""

    name = "Cloud Distributions"
    description = "Distribution of a column of a cloud table, computed on all rows."
    icon = "icons/CloudDistributions.svg"
    category = sections.VISUALIZE
    priority = 120
    keywords = "cloud, distributions, histogram"

    class Outputs(OWCloudSelectionViewer.Outputs):
        histogram_data = Output("Histogram Data", Table)

    var = ContextSetting(None)
    cvar = ContextSetting(None)
    #: The selected bars' descriptions (``Bar.desc``), as Orange saves them.
    selected_bars = ContextSetting((), schema_only=True)
    #: Kept with the columns, because the bars depend on it, as in Orange.
    number_of_bins = ContextSetting(5, schema_only=True)
    fitted_distribution = Setting(0)
    kde_smoothing = Setting(10)
    stacked_columns = Setting(False)
    show_probs = Setting(False)
    cumulative_distr = Setting(False)

    def __init__(self):
        super().__init__()
        self.bars: list[Bar] = []
        self.selection = BarSelection()
        self.selection_items: list[pg.LinearRegionItem] = []
        box = gui.vBox(self.controlArea, "Variable")
        self.var_model = DomainModel(valid_types=DomainModel.PRIMITIVE, separators=False)
        self.add_column_choice(box, "var", self.var_model, callback=self._bars_changed)
        self.continuous_box = box = gui.vBox(self.controlArea, "Distribution")
        gui.comboBox(
            box, self, "fitted_distribution", label="Fitted distribution",
            orientation=Qt.Orientation.Horizontal, items=[name for name, _ in FITTERS],
            callback=self.refresh,
        )  # fmt: skip
        slider = gui.hSlider(
            box, self, "number_of_bins", label="Bin width", minValue=0, maxValue=1,
            createLabel=False, callback=self._bars_changed,
        )  # fmt: skip
        slider.setTracking(False)
        self.bin_width_label = gui.widgetLabel(slider.box)
        gui.hSlider(
            box, self, "kde_smoothing", label="Smoothing", minValue=2, maxValue=20,
            callback=self.refresh,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Columns")
        self.add_group_choice(box, "cvar", "Split by", none="(None)")
        gui.checkBox(box, self, "stacked_columns", "Stack columns", callback=self.redraw)
        gui.checkBox(box, self, "show_probs", "Show probabilities", callback=self.redraw)
        gui.checkBox(
            box, self, "cumulative_distr", "Show cumulative distribution",
            callback=self._cumulative_changed,
        )  # fmt: skip
        gui.rubber(self.controlArea)
        self.add_send_button()

        self.plot = MousePlot()
        self.plot.pressed.connect(self._plot_pressed)
        self.plot.dragged.connect(self._plot_dragged)
        self.plot.released.connect(self.commit.deferred)
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.mainArea.layout().addWidget(self.plot)

    def clear_view(self) -> None:
        super().clear_view()
        self._clear_selection()

    def choose_columns(self, domain: Domain) -> None:
        self.var = first_column(domain, self.var_model)

    def _clear_selection(self) -> None:
        self.selection.clear()
        self.selected_bars = ()

    def _bars_changed(self) -> None:
        """Another column or bin width: other bars, and none is selected."""
        self._clear_selection()
        self.refresh()

    def _cumulative_changed(self) -> None:
        self.redraw()
        self.commit.deferred()

    def refresh(self) -> None:
        if self.data is None or self.var is None:
            return
        self.continuous_box.setDisabled(not self.var.is_continuous)
        domain = self.data.domain
        request = StatsRequest(
            kind=StatsKind.DISTRIBUTION,
            columns=[domain.index(self.var)],
            group_by=column_index(domain, self.cvar),
            binning=self.number_of_bins if self.var.is_continuous else None,
            fit=FITTERS[self.fitted_distribution][1] if self.var.is_continuous else None,
            smoothing=self.kde_smoothing,
        )
        self.fetch_stats({"distribution": request}, self.show_distribution)

    def show_distribution(self, result: ViewerResult) -> None:
        """Draw the machine's distribution and send the histogram."""
        column = result.column("distribution")
        binnings = column.get("binnings")
        if binnings:
            slider = self.controls.number_of_bins
            slider.blockSignals(True)
            slider.setMaximum(len(binnings) - 1)
            self.number_of_bins = column["binning"]
            slider.blockSignals(False)
            self.bin_width_label.setText(binnings[self.number_of_bins].width_label)
        self.replot()

    @property
    def column(self) -> dict | None:
        """The shown column's distribution from the machine."""
        return None if self.result is None else self.result.column("distribution")

    # ------------------------------------------------------------------
    # Plot

    def replot(self) -> None:
        """Draw the bars and curves of the last result with the current options."""
        self.plot.clear()
        self.legend.clear()
        column, var = self.column, self.var
        self.bars = [] if column is None or var is None else bars(var, column, self._cumulative)
        self.selection_items = []
        if column is None:
            return  # what is selected comes back with the result
        # The bars are other ones for other data or settings: the selected ones
        # are those with the same description, as in Orange.
        self.selection.selected = {
            i for i, bar in enumerate(self.bars) if bar.desc in self.selected_bars
        }
        self._selection_changed()
        if self.bars:
            colors = value_colors(self.cvar) if self.cvar else [BLUE]
            self._draw_bars(colors)
            self._draw_curves(column, colors)
            self._set_axes(var)

    @property
    def _cumulative(self) -> bool:
        return self.cumulative_distr and self.var is not None and self.var.is_continuous

    def _draw_bars(self, colors: list[QColor]) -> None:
        split = self.cvar is not None and len(colors) > 1
        for bar in self.bars:
            freqs = bar.freqs.astype(float)
            if split and self.show_probs and freqs.sum():
                freqs = freqs / freqs.sum()
            if split and not self.stacked_columns:
                width = (bar.x1 - bar.x0) * 0.9 / len(freqs)
                x = bar.x0 + (bar.x1 - bar.x0) * 0.05 + width * (np.arange(len(freqs)) + 0.5)
                bottoms = np.zeros(len(freqs))
            else:
                width, x = (bar.x1 - bar.x0) * 0.95, np.full(len(freqs), (bar.x0 + bar.x1) / 2)
                bottoms = np.concatenate([[0], np.cumsum(freqs)[:-1]])
            for xi, f, b, color in zip(x, freqs, bottoms, colors, strict=False):
                self.plot.addItem(
                    pg.BarGraphItem(x=[xi], height=[f], y0=[b], width=width, brush=color)
                )
        if split:
            add_to_legend(self.legend, self.cvar, symbol="s")

    def _draw_curves(self, column: dict, colors: list[QColor]) -> None:
        curves = column.get("curves")
        if not curves or self.show_probs and self.cvar is not None:
            return
        x = column["curve_x"]
        ys = [np.zeros_like(x) if c is None else np.asarray(c["y"], dtype=float) for c in curves]
        if self._cumulative:
            ys = [np.cumsum(y) for y in ys]
        # Like Orange's, the curves have their own scale: as high as the bars.
        top = max(float(bar.freqs.max()) for bar in self.bars)
        peak = max(float(y.max()) for y in ys) or 1.0
        for y, color in zip(ys, colors if len(curves) > 1 else [QColor(0, 0, 0)], strict=False):
            self.plot.addItem(pg.PlotCurveItem(x=x, y=y * top / peak, pen=pg.mkPen(color, width=3)))

    def _set_axes(self, var: Any) -> None:
        bottom = self.plot.getAxis("bottom")
        bottom.setLabel(var.name)
        bottom.setTicks([list(enumerate(var.values))] if var.is_discrete else None)
        probs = self.show_probs and self.cvar is not None
        self.plot.getAxis("left").setLabel(
            f"Probability of '{self.cvar.name}' at given '{var.name}'" if probs else "Frequency"
        )

    # ------------------------------------------------------------------
    # Selection

    def _bar_at(self, x: float, y: float) -> int | None:
        """The bar at a point of the plot, by index."""
        for i, bar in enumerate(self.bars):
            if bar.x0 <= x <= bar.x1:
                return i if 0 <= y <= self._height(bar) else None
        return None

    def _height(self, bar: Bar) -> float:
        """How high a bar is drawn, with the bars of its groups."""
        split = self.cvar is not None
        if split and self.show_probs:
            return 1
        return float(bar.freqs.max() if split and not self.stacked_columns else bar.freqs.sum())

    def _plot_pressed(self, x: float, y: float, modifiers: Qt.KeyboardModifier) -> None:
        if not self.up_to_date:
            return
        bar = self._bar_at(x, y)
        if bar is None:
            self.selection.clear()
        else:
            self.selection.press(bar, modifiers)
        self._selection_changed()

    def _plot_dragged(self, x: float, y: float) -> None:
        bar = self._bar_at(x, y)
        if bar is not None and self.selection.last not in (None, bar):
            self.selection.drag(bar)
            self._selection_changed()

    def keyPressEvent(self, event: Any) -> None:
        """The arrow keys move or extend the selection, as in Orange."""
        arrow = event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
        if not (arrow and self.bars and self.up_to_date):
            super().keyPressEvent(event)
            return
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        self.selection.press_arrow(event.key(), shift, len(self.bars))
        self._selection_changed()
        self.commit.deferred()

    def keyReleaseEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Shift:
            self.selection.release_shift()
        super().keyReleaseEvent(event)

    def _selection_changed(self) -> None:
        """Save the selection and show it behind the bars."""
        self.selected_bars = tuple(self.bars[i].desc for i in sorted(self.selection.selected))
        for item in self.selection_items:
            self.plot.removeItem(item)
        self.selection_items = []
        for start, stop in to_ranges(sorted(self.selection.selected)):
            item = pg.LinearRegionItem(
                (self.bars[start].x0, self.bars[stop - 1].x1), movable=False,
                brush=SELECTION_COLOR.lighter(190), pen=cosmetic_pen(SELECTION_COLOR),
            )  # fmt: skip
            item.setZValue(-10)
            self.plot.addItem(item)
            self.selection_items.append(item)

    # ------------------------------------------------------------------
    # Outputs

    def send_outputs(self) -> None:
        """Send the histogram of the shown bars and the selected rows."""
        super().send_outputs()
        if self.up_to_date or self.result is None:
            histogram = histogram_table(self.bars, self.cvar) if self._has_values else None
            self.Outputs.histogram_data.send(histogram)

    @property
    def _has_values(self) -> bool:
        """Whether any row has a value (and a group) to draw."""
        return bool(self.bars) and self.column["n_valid"] > 0

    def _bars_text_and_rows(self, start: int, stop: int) -> tuple[str, Values]:
        """The description of the bars from ``start`` to before ``stop`` as one
        interval (or value), and the rows in them, as Orange gives them: a bar's
        lower end belongs to it and the upper one doesn't, except the last."""
        var, first, last = self.var, self.bars[start], self.bars[stop - 1]
        if var.is_discrete:
            return first.desc, Values([FilterDiscrete(var, [first.desc])])
        is_last = stop == len(self.bars)
        low, high = first.x0, last.x1 + is_last
        rows = Values(
            [
                FilterContinuous(var, FilterContinuous.GreaterEqual, low),
                FilterContinuous(var, FilterContinuous.Less, high),
            ]
        )
        where = (stop == 1, is_last, False, self._cumulative)
        return interval_text(var, low, high, where), rows

    def _marks(self, groups: list[Range]) -> tuple[list[str], list[Mark]]:
        """The groups' names and their rows as marks."""
        described = [self._bars_text_and_rows(start, stop) for start, stop in groups]
        names = [text for text, _ in described]
        return names, [(i, rows) for i, (_, rows) in enumerate(described, start=1)]

    def _selected_marks(self) -> tuple[list[str], list[Mark]]:
        """The groups of selected bars: each value, or the bins side by side."""
        selected = sorted(self.selection.selected)
        if self.var is not None and self.var.is_discrete:
            return self._marks([(i, i + 1) for i in selected])
        return self._marks(to_ranges(selected))

    def selected_table(self) -> Table | None:
        n_rows = sum(self.bars[i].n_rows for i in self.selection.selected)
        if not self._has_values or not n_rows:
            return None
        names, marks = self._selected_marks()
        return selected_rows(
            self.data, marks, groups=(ANNOTATED_DATA_FEATURE_NAME, names), n_rows=n_rows
        )

    def annotated_table(self) -> Table | None:
        if not self._has_values:
            return None
        columns = [annotation((1, rows) for _, rows in self._selected_marks()[1])]
        if self.var.is_continuous:
            bins = [(i, i + 1) for i in range(len(self.bars))]
            names, marks = self._marks(bins)
            columns.append(MarkColumn(tuple(marks), "Bin", tuple(names), (None, *range(len(bins)))))
        return annotated_rows(self.data, columns)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDistributions).run()
