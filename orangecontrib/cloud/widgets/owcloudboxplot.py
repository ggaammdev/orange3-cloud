"""Cloud Box Plot: Orange's Box Plot for a cloud table.

For a numeric column, the machine computes each group's count, extremes,
mean, variance and quartiles on all rows (``quantiles``); for a categorical
one, the counts per value and group (``distribution``). The widget draws
them and writes the same test (Student's t, ANOVA or χ²) that Orange's Box
Plot writes, computed from those numbers. The rows of the selected boxes (from
the first to the third quartile, ends included, or a value) go on as cloud
tables: "Selected Data", and "Data" with the column "Selected".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
import scipy.special
from AnyQt.QtCore import QRectF, Qt
from AnyQt.QtGui import QColor, QFontMetrics
from AnyQt.QtWidgets import QLabel
from Orange.data import Domain, Table
from Orange.data.filter import FilterContinuous, FilterDiscrete, IsDefined, Values
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from scipy.stats import chi2_contingency

from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets.plots import (
    MISSING_COLOR,
    MousePlot,
    cosmetic_pen,
    draw_rectangle,
    value_colors,
)
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    clicked,
)
from orangecontrib.cloud.widgets.viewer import column_index, first_column

__all__ = ["Box", "OWCloudBoxPlot", "chi_square", "compare_text"]

COMPARE_NONE, COMPARE_MEDIANS, COMPARE_MEANS = 0, 1, 2
BOX_COLOR = QColor(0x33, 0x88, 0xFF, 0xC0)
MEDIAN_COLOR = QColor(0xFF, 0xFF, 0x00)
MEAN_COLOR = QColor(0x33, 0x00, 0xFF)
#: Pixels around a box that still belong to it, as in Orange.
BOX_MARGIN = 7
#: The name of a selected box's group when the data isn't split.
NO_GROUP = ""


@dataclass
class Box:
    """One group's numbers, as Orange's Box Plot's ``BoxData``."""

    label: str
    n: int
    a_min: float
    a_max: float
    mean: float
    var: float
    q25: float
    median: float
    q75: float

    @property
    def dev(self) -> float:
        """Standard deviation."""
        return math.sqrt(self.var)


def boxes(groups: list[dict], labels: list[str]) -> list[Box]:
    """The boxes of the groups that have values, from the machine's ``quantiles``."""
    return [
        Box(label, g["n"], g["min"], g["max"], g["mean"], g["var"], g["q25"], g["median"], g["q75"])
        for g, label in zip(groups, labels, strict=False)
        if g["n"] > 0
    ]


def _ttest(d1: Box, d2: Box) -> tuple[float, float]:
    if d1.n < 2 or d2.n < 2:
        return np.nan, np.nan
    pooled_var = d1.var / d1.n + d2.var / d2.n
    if pooled_var == 0 or np.isnan(pooled_var):
        return np.nan, np.nan
    df = pooled_var**2 / ((d1.var / d1.n) ** 2 / (d1.n - 1) + (d2.var / d2.n) ** 2 / (d2.n - 1))
    t = abs(d1.mean - d2.mean) / math.sqrt(pooled_var)
    return t, 2 * (1 - scipy.special.stdtr(df, t))


def _anova(stats: list[Box]) -> tuple[float, float]:
    n = sum(s.n for s in stats)
    grand_avg = sum(s.n * s.mean for s in stats) / n
    var_between = sum(s.n * (s.mean - grand_avg) ** 2 for s in stats)
    var_within = sum(s.n * s.var for s in stats)
    df_between, df_within = len(stats) - 1, n - len(stats)
    if var_within == 0 or df_within == 0 or df_between == 0:
        return np.nan, np.nan
    f = (var_between / df_between) / (var_within / df_within)
    return f, 1 - scipy.special.fdtr(df_between, df_within, f)


def compare_text(stats: list[Box], compare: int, n_rows: int) -> str:
    """The test that Orange's Box Plot writes for a numeric column."""
    if compare == COMPARE_NONE or len(stats) < 2:
        return ""
    if any(s.n <= 1 for s in stats):
        return "At least one group has just one instance, cannot compute significance"
    if compare == COMPARE_MEDIANS:  # Orange's Box Plot writes no test for medians
        return ""
    if len(stats) == 2:
        t, p = _ttest(*stats)
        return "" if np.isnan(t) else f"Student's t: {t:.3f} (p={p:.3f}, N={n_rows})"
    f, p = _anova(stats)
    return "" if np.isnan(f) else f"ANOVA: {f:.3f} (p={p:.3f}, N={n_rows})"


def chi_square(counts: np.ndarray) -> str:
    """The χ² test that Orange's Box Plot writes for a categorical column;
    ``counts`` are per value (rows) and group (columns)."""
    observed = counts[counts.sum(axis=1) != 0, :]
    observed = observed[:, observed.sum(axis=0) != 0]
    if min(observed.shape) < 2:
        chi, p, dof = 0, 2, 0
    else:
        chi, p, dof = chi2_contingency(observed)[:3]
    return "" if np.isnan(p) else f"χ²: {chi:.2f} (p={p:.3f}, dof={dof})"


class OWCloudBoxPlot(OWCloudSelectionViewer):
    """Box plots of a column of a cloud table, computed on all rows."""

    name = "Cloud Box Plot"
    description = "Box plots of a column of a cloud table, computed on all rows."
    icon = "icons/CloudBoxPlot.svg"
    priority = 62
    keywords = "cloud, box plot, whisker"

    attribute = ContextSetting(None)
    group_var = ContextSetting(None)
    #: The selected boxes, a tuple each: the first and the third quartile and
    #: the group of a numeric column's box, the value and the group of a
    #: categorical column's; ``None`` for a missing value or group.
    selection = ContextSetting((), schema_only=True)
    compare = Setting(COMPARE_MEANS)
    stretched = Setting(True)

    def __init__(self):
        super().__init__()
        #: Boxes (numeric column) or rows of counts (categorical) shown: the
        #: group (``None``: the rows whose group is missing) and the count of
        #: each value, and last of the rows whose value is missing.
        self.boxes: list[Box] = []
        self.rows: list[tuple[str | None, np.ndarray]] = []
        self.stat_test = ""
        #: What can be selected: where it is drawn, by its entry in ``selection``.
        self.places: dict[tuple, QRectF] = {}
        box = gui.vBox(self.controlArea, "Variable")
        self.attr_model = DomainModel(valid_types=DomainModel.PRIMITIVE, separators=False)
        self.add_column_choice(box, "attribute", self.attr_model, callback=self._variables_changed)
        box = gui.vBox(self.controlArea, "Subgroups")
        self.add_group_choice(box, "group_var", callback=self._variables_changed)
        box = gui.vBox(self.controlArea, "Display")
        gui.radioButtons(
            box, self, "compare",
            btnLabels=["No comparison", "Compare medians", "Compare means"],
            callback=self.redraw,
        )  # fmt: skip
        gui.checkBox(box, self, "stretched", "Stretch bars", callback=self.redraw)
        gui.rubber(self.controlArea)
        self.add_send_button()

        self.test_label = QLabel()
        self.test_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mainArea.layout().addWidget(self.test_label)
        self.plot = MousePlot()
        self.plot.pressed.connect(self._plot_pressed)
        self.mainArea.layout().addWidget(self.plot)

    def clear_view(self) -> None:
        super().clear_view()
        self.selection = ()

    def _variables_changed(self) -> None:
        self.selection = ()
        self.refresh()

    def choose_columns(self, domain: Domain) -> None:
        self.attribute = first_column(domain, self.attr_model)

    def refresh(self) -> None:
        if self.data is None or self.attribute is None:
            return
        domain = self.data.domain
        kind = StatsKind.QUANTILES if self.attribute.is_continuous else StatsKind.DISTRIBUTION
        request = StatsRequest(
            kind=kind,
            columns=[domain.index(self.attribute)],
            group_by=column_index(domain, self.group_var),
        )
        self.fetch_stats({"stats": request}, lambda _: self.replot())

    # ------------------------------------------------------------------

    def _compute(self) -> None:
        """Boxes or rows of counts and the test, from the last result."""
        self.boxes, self.rows, self.stat_test = [], [], ""
        attr, group = self.attribute, self.group_var
        if self.result is None or attr is None:
            return
        column = self.result.column("stats")
        n_rows = self.result.info.n_rows
        if attr.is_continuous:
            labels = list(group.values) if group is not None else [""]
            self.boxes = boxes(column["groups"], labels)
            self.stat_test = compare_text(self.boxes, self.compare, n_rows)
        elif group is None:
            self.rows = [(NO_GROUP, np.append(column["counts"], column["missing"]))]
        else:
            counts = column["counts"]
            by_group = np.column_stack([counts, column["group_missing"]])
            by_group = np.vstack([by_group, column["value_missing"]]).T
            rows = zip([*group.values, None], by_group, strict=False)
            self.rows = [(label, c) for label, c in rows if c.sum() > 0]
            self.stat_test = chi_square(counts)

    def replot(self) -> None:
        """Draw the last result with the current options."""
        self._compute()
        self.plot.clear()
        self.places = {}
        self.test_label.setText(self.stat_test)
        # The first group at the top.
        top = max(len(self.boxes), len(self.rows)) - 1
        for i, box in enumerate(self.boxes):
            self._draw_box(top - i, box)
        for i, (group, counts) in enumerate(self.rows):
            self._draw_counts(top - i, group, counts)
        if self.result is not None:  # else the saved selection waits for it
            self.selection = tuple(item for item in self.selection if item in self.places)
            self._draw_selection()
        labels = [box.label for box in self.boxes] or [
            self._row_label(group, int(counts.sum())) for group, counts in self.rows
        ]
        axis = self.plot.getAxis("left")
        axis.setTicks([[(top - i, text) for i, text in enumerate(labels)]])
        # Wide enough for the longest label (pyqtgraph hides labels that don't fit).
        metrics = QFontMetrics(axis.style["tickFont"] or self.font())
        axis.setWidth(max([metrics.horizontalAdvance(text) for text in labels], default=0) + 20)
        self.plot.getAxis("bottom").setLabel(self.attribute.name if self.attribute else "")

    def _row_label(self, group: str | None, n_rows: int) -> str:
        """The label of a row of counts, e.g. "yes (1,234)"."""
        if self.group_var is None:
            return f"{n_rows:,}"
        name = f"missing '{self.group_var.name}'" if group is None else group
        return f"{name} ({n_rows:,})"

    def _draw_box(self, y: float, box: Box) -> None:
        plot = self.plot
        if box.q25 < box.q75:  # as in Orange: no box to select where they are equal
            place = QRectF(box.q25, y - 0.25, box.q75 - box.q25, 0.5)
            self.places[float(box.q25), float(box.q75), box.label] = place
        plot.addItem(pg.PlotCurveItem([box.a_min, box.a_max], [y, y], pen=pg.mkPen("k", width=1)))
        plot.addItem(
            pg.BarGraphItem(
                x0=[box.q25], x1=[box.q75], y=[y], height=0.5, brush=BOX_COLOR, pen=None
            )
        )
        for x, color, height in ((box.median, MEDIAN_COLOR, 0.5), (box.mean, MEAN_COLOR, 0.7)):
            plot.addItem(
                pg.PlotCurveItem(
                    [x, x], [y - height / 2, y + height / 2], pen=pg.mkPen(color, width=2)
                )
            )
        text = pg.TextItem(
            f"{self.attribute.str_val(box.mean)} ± {self.attribute.str_val(box.dev)}",
            anchor=(0.5, 1),
            color="k",
        )
        text.setPos(box.mean, y + 0.4)
        plot.addItem(text)

    def _draw_counts(self, y: float, group: str | None, counts: np.ndarray) -> None:
        widths = counts / counts.sum() if self.stretched else counts
        left = np.concatenate([[0], np.cumsum(widths)[:-1]])
        values = [*self.attribute.values, None]
        colors = [*value_colors(self.attribute), MISSING_COLOR]
        for x0, width, value, color in zip(left, widths, values, colors, strict=False):
            if width:
                self.places[value, group] = QRectF(x0, y - 0.3, width, 0.6)
                self.plot.addItem(
                    pg.BarGraphItem(x0=[x0], width=[width], y=[y], height=0.6, brush=color)
                )

    # ------------------------------------------------------------------
    # Selection

    def _item_at(self, x: float, y: float) -> tuple | None:
        """The box or value at a point of the plot, or close to it."""
        width, height = (BOX_MARGIN * size for size in self.plot.getViewBox().viewPixelSize())
        for margins in ((0, 0), (width, height)):
            for item, place in self.places.items():
                dx, dy = margins
                if place.adjusted(-dx, -dy, dx, dy).contains(x, y):
                    return item
        return None

    def _plot_pressed(self, x: float, y: float, modifiers: Qt.KeyboardModifier) -> None:
        if not self.up_to_date:
            return
        self.selection = clicked(self.selection, self._item_at(x, y), modifiers)
        self.replot()
        self.commit.deferred()

    def _draw_selection(self) -> None:
        pen = cosmetic_pen(QColor(0, 0, 0), 2, Qt.PenStyle.DashLine)
        for item in self.selection:
            draw_rectangle(self.plot, self.places[item], pen)

    def _conditions(self) -> list[Values]:
        """The rows of each selected box."""
        conditions = []
        for *what, group in self.selection:
            if self.attribute.is_continuous:
                rows = FilterContinuous(self.attribute, FilterContinuous.Between, *what)
            else:
                rows = self._with_value(self.attribute, *what)
            if self.group_var is None:
                conditions.append(Values([rows]))
            else:
                conditions.append(Values([rows, self._with_value(self.group_var, group)]))
        return conditions

    @staticmethod
    def _with_value(var: Any, value: str | None) -> Any:
        """The rows with a ``value`` of the categorical ``var``; ``None``: a
        missing one."""
        return IsDefined([var], negate=True) if value is None else FilterDiscrete(var, [value])

    def selected_table(self) -> Table | None:
        if self.result is None or not self.selection:
            return None
        return Values(self._conditions(), conjunction=False)(self.data)

    def annotated_table(self) -> Table | None:
        if self.result is None:
            return None
        marks = [(1, rows) for rows in self._conditions()]
        return annotated_rows(self.data, [annotation(marks)])


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudBoxPlot).run()
