"""Cloud Correspondence Analysis: a map of the values of categorical columns, from the
counts of all rows of a cloud table.

The options, the map and the output are those of Orange's Correspondence Analysis. The
machine only counts how many rows have each pair of values (the ``pair_counts``
statistics). The analysis of these counts is small and is done here, by Orange's own
function, off the GUI thread. So choosing other axes asks the machine for nothing, nor does
taking columns away, and for one more column it counts only the pairs with that one.

It differs from Orange's widget where that goes wrong: a value that no row has gets no
place on the map (Orange puts it in the middle, and far out on the last axes), and axes that
explain nothing are exactly 0, where Orange shows what rounding left of them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QItemSelectionModel, QSignalBlocker, Qt
from AnyQt.QtGui import QColor, QPalette
from AnyQt.QtWidgets import QListView, QSizePolicy
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.unsupervised import owcorrespondence
from Orange.widgets.utils.colorpalettes import LimitedDiscretePalette
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.utils.plotutils import PlotWidget
from Orange.widgets.widget import Msg, Output
from orangewidget.utils.listview import ListViewSearch

from orangecontrib.cloud.client.errors import CloudCancelled
from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.tables import (
    MAX_PAIR_VALUES,
    StatsKind,
    StatsRequest,
    TableInfo,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import OWCloudViewer, ViewerResult

__all__ = ["OWCloudCorrespondenceAnalysis", "ValueCounts", "analyze", "count_values"]

#: The most rows times pairs of columns that one request counts, which takes a few seconds:
#: between two requests, the user can cancel. But no more requests than these, because the
#: machine reads the columns for each.
COUNTED_AT_ONCE, MOST_REQUESTS = 10**10, 10
#: The most names of values in a message.
MAX_NAMES = 5


@dataclass(frozen=True, eq=False)
class ValueCounts:
    """How many rows have each two values of some columns: Orange's "Burt table"."""

    info: TableInfo  #: the counted table
    #: The columns, as indices into the domain, and how many values each has.
    columns: dict[int, int]
    counts: np.ndarray

    def places(self, columns: Sequence[int]) -> np.ndarray:
        """Where the values of ``columns`` are in :attr:`counts`."""
        ends = dict(zip(self.columns, np.cumsum(list(self.columns.values())), strict=True))
        return np.concatenate([np.arange(ends[c] - self.columns[c], ends[c]) for c in columns])

    def of(self, columns: Sequence[int], others: Sequence[int]) -> np.ndarray:
        """The counts of each value of ``columns`` with each one of ``others``."""
        return self.counts[np.ix_(self.places(columns), self.places(others))]


def count_values(
    task: CloudTask, data: RemoteTable, columns: Sequence[int], known: ValueCounts | None
) -> ValueCounts:
    """The counts for ``columns``: those that are ``known`` from before, and the others from
    the machine."""
    old = [] if known is None else [c for c in columns if c in known.columns]
    if len(old) == len(columns):
        return known
    task.set_status("Counting all rows on the machine")
    table_id = task.resolve(data)
    info = task.client.table_info(table_id)
    order = [c for c in columns if c not in old] + old
    sizes = {c: len(data.domain[c].values) for c in order}
    found = ValueCounts(info, sizes, np.zeros((sum(sizes.values()),) * 2, dtype=np.int64))
    if old:
        places = found.places(old)
        found.counts[np.ix_(places, places)] = known.of(old, old)
    n_new = len(order) - len(old)
    at_once = max(
        math.ceil(n_new / MOST_REQUESTS), COUNTED_AT_ONCE // (max(1, info.n_rows) * len(order))
    )
    for start in range(0, n_new, at_once):
        if task.is_cancelled():
            raise CloudCancelled(ErrorCode.CANCELLED, "The counting was cancelled.")
        task.set_progress(start / n_new)
        new, others = order[start : min(start + at_once, n_new)], order[start:]
        request = StatsRequest(kind=StatsKind.PAIR_COUNTS, columns=new, other_columns=others)
        counts = task.client.stats(table_id, request)["counts"]
        places, other_places = found.places(new), found.places(others)
        found.counts[np.ix_(places, other_places)] = counts
        found.counts[np.ix_(other_places, places)] = counts.T
    return found


def analyze(counts: np.ndarray, both: bool) -> tuple[np.ndarray, np.ndarray]:
    """Orange's correspondence analysis of a table of counts: the coordinates of the values
    in its rows, and if ``both`` then of those in its columns too, and the percentage of the
    inertia that each axis explains. A value without rows has missing coordinates."""
    counted = [counts.any(axis=1), counts.any(axis=0)]
    n_axes = min(np.count_nonzero(has_rows) for has_rows in counted)
    coordinates = [np.full((len(has_rows), n_axes), np.nan) for has_rows in counted]
    explained = np.zeros(n_axes)
    if n_axes:
        found = owcorrespondence.correspondence(counts[np.ix_(*counted)])
        singular_values = found.D
        # Rounding leaves about this much of a 0. The largest one can be 1.
        real = singular_values > np.finfo(float).eps * max(counts.shape)
        explained[real] = found.inertia_of_axis()[real]
        coordinates[0][counted[0]] = np.where(real, found.row_factors, 0)
        coordinates[1][counted[1]] = np.where(real, found.col_factors, 0)
    placed = np.vstack(coordinates) if both else coordinates[0]
    return placed, 100 * explained / (explained.sum() or 1)


@dataclass
class AnalysisResult(ViewerResult):
    """The analysis of some columns."""

    variables: tuple[DiscreteVariable, ...] = ()
    counts: ValueCounts | None = None
    #: The place of each value of each of the columns on each axis; NaN for a value that has
    #: no place.
    coordinates: np.ndarray | None = None
    #: The percentage of the inertia that each axis explains.
    explained: np.ndarray | None = None

    @property
    def values(self) -> list[tuple[str, str]]:
        """The column's name and the value of each row of :attr:`coordinates`."""
        return [(var.name, value) for var in self.variables for value in var.values]


class OWCloudCorrespondenceAnalysis(OWCloudViewer):
    """Correspondence analysis of the categorical columns of a cloud table, on all rows."""

    name = "Cloud Correspondence Analysis"
    description = (
        "Correspondence analysis of a cloud table's categorical columns, counted on all its rows."
    )
    icon = "icons/CloudCorrespondenceAnalysis.svg"
    category = sections.UNSUPERVISED
    priority = 3110
    keywords = "cloud, correspondence analysis, categorical, burt table, inertia"

    class Outputs:
        coordinates = Output(
            "Coordinates",
            Table,
            dynamic=False,
            doc="The place of each value on each axis: a local table.",
        )

    class Error(OWCloudViewer.Error):
        no_disc_vars = Msg("No categorical data")
        too_many_values = Msg(
            "The chosen columns have {:,} values, and at most {:,} can be analyzed. Choose "
            "fewer or other columns, or merge rare values with Cloud Categories."
        )
        no_rows = Msg("No row has values to compare in the chosen columns.")

    class Information(OWCloudViewer.Information):
        no_place = Msg("These values aren't on the map, because no row to compare has them: {}.")

    selected_vars: list[DiscreteVariable] = ContextSetting([])
    auto_commit = Setting(True)

    graph_name = "plot.plotItem"

    def __init__(self):
        super().__init__()
        self.component_x, self.component_y = 0, 1
        #: What the machine has counted for the present data.
        self.counts: ValueCounts | None = None
        #: Whether the next result shows the first two axes, not the chosen ones.
        self._first_axes = True
        #: Whether to send the next result without waiting for "Send".
        self._send_next = True

        box = gui.vBox(self.controlArea, "Variables")
        self.varlist = VariableListModel(parent=self)
        self.varview = ListViewSearch(
            selectionMode=QListView.SelectionMode.MultiSelection, uniformItemSizes=True
        )
        self.varview.setModel(self.varlist)
        self.varview.selectionModel().selectionChanged.connect(self._vars_changed)
        box.layout().addWidget(self.varview)

        box = gui.vBox(self.controlArea, "Axes")
        self.axis_x_cb, self.axis_y_cb = (
            gui.comboBox(
                box, self, name, label=label, callback=self.redraw,
                orientation=Qt.Orientation.Horizontal,
                sizePolicy=(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Preferred),
            )
            for name, label in (("component_x", "X:"), ("component_y", "Y:"))
        )  # fmt: skip
        self.infotext = gui.widgetLabel(gui.vBox(self.controlArea, "Contribution to Inertia"), "\n")
        gui.auto_send(self.buttonsArea, self, "auto_commit")

        self.plot = PlotWidget()
        self.plot.setMenuEnabled(False)
        self.mainArea.layout().addWidget(self.plot)

    # ------------------------------------------------------------------
    # The columns

    def clear_view(self) -> None:
        self.counts, self._send_next = None, True
        self.selected_vars = []
        self._list_columns(())

    def choose_columns(self, domain: Domain) -> None:
        """The first two categorical columns and axes, as in Orange."""
        self._list_columns([var for var in domain.variables if var.is_discrete])
        self.selected_vars = self.varlist[:2]
        self._first_axes = True

    def openContext(self, *args: Any) -> None:
        """Restore the user's columns, and select them in the list."""
        super().openContext(*args)
        self._select_in_list()

    def nothing_to_choose(self) -> list[str]:
        """Also the analyzed columns, if there are none."""
        return super().nothing_to_choose() + ([] if self.varlist else ["selected_vars"])

    def _list_columns(self, variables: Sequence[DiscreteVariable]) -> None:
        with QSignalBlocker(self.varview.selectionModel()):
            self.varlist[:] = variables

    def _select_in_list(self) -> None:
        view, model = self.varview, self.varview.selectionModel()
        with QSignalBlocker(model):
            model.clearSelection()
            for row, var in enumerate(self.varlist):
                if var in self.selected_vars:
                    model.select(self.varlist.index(row), QItemSelectionModel.SelectionFlag.Select)
        view.viewport().update()

    def _vars_changed(self) -> None:
        rows = sorted(index.row() for index in self.varview.selectionModel().selectedRows())
        self.selected_vars = [self.varlist[row] for row in rows]
        self.refresh()

    # ------------------------------------------------------------------
    # The analysis

    def refresh(self) -> None:
        """Analyze the chosen columns."""
        data, variables = self.data, tuple(self.selected_vars)
        self.Error.no_disc_vars(shown=data is not None and not self.varlist)
        n_values = sum(len(var.values) for var in variables)
        too_many = n_values > MAX_PAIR_VALUES
        self.Error.too_many_values(n_values, MAX_PAIR_VALUES, shown=too_many)
        if not variables or too_many:
            self.show_nothing()
            return
        columns, known = [data.domain.index(var) for var in variables], self.counts

        def work(task: CloudTask) -> AnalysisResult:
            counts = count_values(task, data, columns, known)
            task.set_status("Analyzing the counts")
            both = len(columns) == 2
            table = counts.of(columns[:1], columns[1:]) if both else counts.of(columns, columns)
            return AnalysisResult(counts.info, {}, None, variables, counts, *analyze(table, both))

        self.fetch(work, self._show)

    def _show(self, result: AnalysisResult) -> None:
        """Draw a new result, on the chosen axes if it has them, else on the first two."""
        self.counts = result.counts
        n_axes = len(result.explained)
        axes = self.component_x, self.component_y
        if self._first_axes or max(axes) >= n_axes:
            axes = 0, 1
        combos = {"component_x": self.axis_x_cb, "component_y": self.axis_y_cb}
        for (name, combo), axis in zip(combos.items(), axes, strict=True):
            combo.clear()
            combo.addItems([str(i + 1) for i in range(n_axes)])
            if n_axes:
                setattr(self, name, min(axis, n_axes - 1))
                self._first_axes = False
        self.replot()

    def replot(self) -> None:
        """Draw the values at their places on the two chosen axes."""
        self.plot.clear()
        result = self.result
        placed = None if result is None else np.isfinite(result.coordinates).all(axis=1)
        nothing = result is not None and not len(result.explained)
        self.Error.no_rows(shown=nothing)
        lost = [] if result is None or nothing else np.flatnonzero(~placed).tolist()
        self.Information.no_place(self._names(lost), shown=bool(lost))
        if result is None or nothing:
            self.infotext.setText("\n")
            for side, combo in (("bottom", self.axis_x_cb), ("left", self.axis_y_cb)):
                self.plot.getAxis(side).setLabel("")
                combo.clear()
            return
        axes = [self.component_x, self.component_y]
        points = result.coordinates[:, axes]
        shares = result.explained[axes]
        self._draw_points(points, placed)
        for side, axis, share in zip(("bottom", "left"), axes, shares, strict=True):
            self.plot.getAxis(side).setLabel(f"Component {axis + 1} ({share:.1f}%)")
        self.infotext.setText("Axis 1: {:.2f}\nAxis 2: {:.2f}".format(*shares))

    def _names(self, places: list[int]) -> str:
        """The names of the values with these places among all."""
        values = self.result.values if places else []
        names = ", ".join(" = ".join(values[i]) for i in places[:MAX_NAMES])
        more = len(places) - MAX_NAMES
        return f"{names} and {more:,} more" if more > 0 else names

    def _draw_points(self, points: np.ndarray, placed: np.ndarray) -> None:
        """Draw a point with its name for each value that has a place, in its column's
        colour."""
        variables = self.result.variables
        palette, brushes, pens = LimitedDiscretePalette(len(variables)), [], []
        for i, var in enumerate(variables):
            fill, outline = QColor(palette[i]), QColor(palette[i])
            fill.setAlpha(120)
            outline.setAlpha(200)
            brushes += [pg.mkBrush(fill)] * len(var.values)
            pens += [pg.mkPen(outline.darker(120), width=1.5)] * len(var.values)
        shown = np.flatnonzero(placed)
        points = points[shown]
        for values, set_range in zip(
            points.T, (self.plot.setXRange, self.plot.setYRange), strict=True
        ):
            margin = 0.05 * np.ptp(values)
            margin = margin if margin > 1e-10 else 1
            set_range(values.min() - margin, values.max() + margin)
        item = owcorrespondence.ScatterPlotItem(
            pos=points, size=10.1, brush=[brushes[i] for i in shown], pen=[pens[i] for i in shown]
        )
        self.plot.addItem(item)
        color, values = self.palette().color(QPalette.ColorRole.Text), self.result.values
        for i, point in zip(shown, points, strict=True):
            name = pg.TextItem(values[i][1], anchor=(0.5, 0), color=color)
            self.plot.addItem(name)
            name.setPos(*point)

    # ------------------------------------------------------------------
    # Output

    def send_results(self) -> None:
        """Send the first result for new data at once, and the others as the user wants."""
        if self._send_next:
            self.commit.now()
        else:
            self.commit.deferred()

    @gui.deferred
    def commit(self) -> None:
        """Send the coordinates."""
        # While the machine counts, the result is of the columns before.
        self._send_next = not self.up_to_date
        if self.up_to_date or self.result is None:
            self.Outputs.coordinates.send(self._table())

    def _table(self) -> Table | None:
        """The coordinates as Orange's widget gives them."""
        result = self.result
        if result is None or not len(result.explained):
            return None
        axes = range(1, len(result.explained) + 1)
        domain = Domain(
            [ContinuousVariable(f"Component {i}") for i in axes],
            metas=[StringVariable("Variable"), StringVariable("Value")],
        )
        table = Table.from_numpy(
            domain, result.coordinates, metas=np.array(result.values, dtype=object)
        )
        table.name = "Coordinates"
        return table

    def send_report(self) -> None:
        """Report the columns and the map."""
        if self.result is None:
            return
        *names, last = [var.name for var in self.result.variables]
        columns = ("Selected variable", last)
        if names:
            columns = ("Selected variables", f"{', '.join(names)} and {last}")
        self.report_items((("Data instances", self.result.info.n_rows), columns))
        self.report_plot()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudCorrespondenceAnalysis).run()
