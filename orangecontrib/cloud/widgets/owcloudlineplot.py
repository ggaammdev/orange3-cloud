"""Cloud Line Plot: Orange's Line Plot for a cloud table.

The numeric features are next to each other on the x axis. The machine computes the
mean, the lowest and highest value and the standard deviation of each group at each
feature from all rows (``quantiles``). The line of each row is drawn too when the
table is small enough to draw them all (at most :data:`~.plots.MAX_POINTS` rows,
which are then fetched whole); of a larger table, no line is drawn, never a sample.

A line that the user draws over the plot selects the rows whose lines it crosses. As
in Orange, these needn't be drawn: the machine finds the rows among all of them
(:class:`~orangecontrib.cloud.protocol.recipes.selection.Crossing`), and the plot
shows their range. They go on as cloud tables: "Selected Data", and "Data" with the
column "Selected".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np
import pyqtgraph as pg
from AnyQt.QtCore import QPointF, Qt
from AnyQt.QtGui import QColor, QPen
from AnyQt.QtWidgets import QApplication, QGraphicsPathItem
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.widgets import gui, report
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owscatterplotgraph import AxisItem
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.recipes.selection import Crossing, Mark, Stroke, row_groups
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.plots import (
    MAX_GROUPS,
    MAX_POINTS,
    MISSING_COLOR,
    LabelAxis,
    LineGraph,
    add_to_legend,
    cosmetic_pen,
    value_colors,
)
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    count_text,
    selected_rows,
    set_change,
)
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import ViewerResult, all_rows, column_index

__all__ = ["OWCloudLinePlot", "Profile", "profiles"]

#: As in Orange, only the first features are drawn.
MAX_FEATURES = 200
#: The opacity of the lines, with nothing selected and with something, of the
#: selected lines, of the ranges and of the selected rows' ranges: Orange's.
LINE_ALPHA, OTHER_LINE_ALPHA, SELECTED_LINE_ALPHA = 100, 50, 170
RANGE_ALPHA, SELECTED_RANGE_ALPHA = 25, 50
MEAN_WIDTH, SELECTED_LINE_WIDTH = 6, 3
#: With more values than the first, lines aren't smooth, which takes twice as long. With
#: more than the second, selected lines aren't thick. Thick lines are never smooth: that
#: takes most of a minute for 20,000 rows.
SMOOTH_VALUES, THICK_VALUES = 500_000, 50_000


class Profile(NamedTuple):
    """The numbers of a group at each feature, from the machine; NaN where the group
    has no value."""

    index: int  #: of the group, in the column's values; 0 without a column
    color: QColor
    mean: np.ndarray
    low: np.ndarray
    high: np.ndarray
    deviation: np.ndarray


def profiles(
    columns: Mapping[int, dict[str, Any]], features: Sequence[int], var: DiscreteVariable | None
) -> list[Profile]:
    """The profiles of the groups, the values of ``var`` or all rows without one, that
    have a value of any of the ``features``."""
    found = []
    groups = zip(*(columns[feature]["groups"] for feature in features), strict=True)
    for index, (color, numbers) in enumerate(
        zip(value_colors(var) or [MISSING_COLOR], groups, strict=False)
    ):
        if any(at_feature["n"] for at_feature in numbers):
            mean, low, high, variance = np.array(
                [[n.get(key, np.nan) for n in numbers] for key in ("mean", "min", "max", "var")]
            )
            found.append(Profile(index, color, mean, low, high, np.sqrt(variance)))
    return found


def _translucent(color: QColor, alpha: int) -> QColor:
    return QColor(color.red(), color.green(), color.blue(), alpha)


class OWCloudLinePlot(OWCloudSelectionViewer):
    """The numeric features of a cloud table as lines, per group of rows."""

    name = "Cloud Line Plot"
    description = (
        "Means, ranges and lines of the rows over the numeric features of a cloud table, "
        "per group, computed on all rows."
    )
    icon = "icons/CloudLinePlot.svg"
    category = sections.VISUALIZE
    priority = 180
    keywords = "cloud line plot, profiles, time series, parallel coordinates"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Error(OWCloudSelectionViewer.Error):
        not_enough_attrs = Msg("Need at least one numeric feature.")

    class Warning(OWCloudSelectionViewer.Warning):
        no_display_option = Msg("No display option is selected.")

    class Information(OWCloudSelectionViewer.Information):
        too_many_features = Msg(f"Data has too many features. Only first {MAX_FEATURES} are shown.")

    # Orange's Line Plot's settings, except for the selection.
    group_var = ContextSetting(None)
    show_profiles = Setting(False)
    show_range = Setting(True)
    show_mean = Setting(True)
    show_error = Setting(False)
    #: The names of the features, to know them again, and the lines that the user drew
    #: over them; ``()`` for no selection.
    selection: tuple[tuple[str, ...], tuple[Stroke, ...]] | tuple[()] = ContextSetting(
        (), schema_only=True
    )

    graph_name = "plot.plotItem"

    def __init__(self):
        super().__init__()
        #: The columns that are drawn.
        self.features: list[Variable] = []
        #: The drawn groups: of all rows, and of the selected ones.
        self.profiles: list[Profile] = []
        self.selected_profiles: list[Profile] = []
        #: The rows of a small table, once their lines were drawn, with the name of the
        #: column of groups that they have.
        self._rows: tuple[str | None, Table] | None = None
        #: The choices that the last result is for, and those that the machine was asked for.
        self._plot_of: Any = None
        self._asked_for: Any = None
        #: The table drawn last: a new one is shown whole.
        self._drawn: Table | None = None
        self._add_controls()

        self.graph = LineGraph(self._line_drawn, self._clicked)
        self.graph.add_buttons(self.buttonsArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, count_text(0))
        self.add_send_button()
        self.plot = self.graph.plot
        self.feature_axis = LabelAxis()
        self.plot.setAxisItems({"left": AxisItem("left"), "bottom": self.feature_axis})
        self.legend = self.plot.addLegend(offset=(-10, 10))
        self.mainArea.layout().addWidget(self.plot)
        self._update_controls()

    def _add_controls(self) -> None:
        box = gui.vBox(self.controlArea, "Display")
        gui.checkBox(
            box, self, "show_profiles", "Lines", tooltip="Plot a line for each row",
            callback=self._lines_changed,
        )  # fmt: skip
        self.lines_label = gui.widgetLabel(
            box, f"No lines: the table has more than {MAX_POINTS:,} rows."
        )
        for name, label, tooltip in (
            ("show_range", "Range", "Plot the range from the lowest to the highest value"),
            ("show_mean", "Mean", "Plot mean curve"),
            ("show_error", "Error bars", "Show standard deviation"),
        ):
            gui.checkBox(box, self, name, label, tooltip=tooltip, callback=self._display_changed)
        box = gui.vBox(self.controlArea, "Group by")
        self.add_group_choice(box, "group_var")
        gui.rubber(self.controlArea)

    # ------------------------------------------------------------------
    # The data

    def clear_view(self) -> None:
        super().clear_view()
        self.Error.not_enough_attrs.clear()
        self.Information.too_many_features.clear()
        self.features, self.selection, self._rows = [], (), None

    def choose_columns(self, domain: Domain) -> None:
        numeric = [var for var in domain.attributes if var.is_continuous]
        self.features = numeric[:MAX_FEATURES]
        self.Error.not_enough_attrs(shown=not numeric)
        self.Information.too_many_features(shown=len(numeric) > MAX_FEATURES)

    @property
    def lines_shown(self) -> bool:
        """Whether the lines of the rows are drawn: when asked for, and few enough."""
        return self.show_profiles and self._few_rows()

    def _few_rows(self) -> bool:
        return self.result is None or self.result.info.n_rows <= MAX_POINTS

    def _update_controls(self) -> None:
        """Say what can't be drawn, or that nothing is."""
        few = self._few_rows()
        self.controls.show_profiles.setEnabled(few)
        self.lines_label.setHidden(few)
        shown = self.lines_shown or self.show_range or self.show_mean
        self.Warning.no_display_option(shown=self.data is not None and not shown)
        # As in Orange, without lines the range stands for them.
        self.graph.can_select = self.lines_shown or self.show_range

    def _lines_changed(self) -> None:
        if self.lines_shown and self._cached_rows() is None:
            self._update_controls()
            self.refresh()  # it needs the rows
        else:
            self._display_changed()

    def _display_changed(self) -> None:
        self._update_controls()
        self.redraw()

    # ------------------------------------------------------------------
    # The machine's numbers

    def _names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.features)

    def _cached_rows(self) -> Table | None:
        """The rows with the chosen groups, if they are here already."""
        group = self.group_var and self.group_var.name
        return self._rows[1] if self._rows is not None and self._rows[0] == group else None

    def refresh(self) -> None:
        self._update_controls()
        if self.data is None or not self.features:
            return
        if self.refuse_groups(self.group_var, MAX_GROUPS):
            return
        if self.selection and self.selection[0] != self._names():
            self.selection = ()  # a workflow's, for other data
        data, marks, domain = self.data, self._marks(), self.data.domain
        request = StatsRequest(
            kind=StatsKind.QUANTILES,
            columns=[domain.index(var) for var in self.features],
            group_by=column_index(domain, self.group_var),
        )
        selected = selected_rows(data, marks) if marks else None
        lines, rows = None, self._cached_rows()
        if self.show_profiles and rows is None:
            lines = data.transform(Domain(self.features, self.group_var))
        self._asked_for = self.data, self._names(), self.group_var, self.show_profiles
        new_plot = self.result is None or self._plot_of != self._asked_for

        def work(task: CloudTask) -> ViewerResult:
            task.set_status("Computing on all rows on the machine")
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            result = ViewerResult(info, {"all": task.client.stats(table_id, request)}, rows)
            if lines is not None and 0 < info.n_rows <= MAX_POINTS:
                task.set_status("Fetching the rows")
                result.rows = all_rows(task, task.resolve(lines), info.n_rows)
            if selected is None:
                return result
            if new_plot:  # should there be no room for the selection's table
                task.send_partial(result)
            task.set_status("Selecting the rows")
            stats = task.client.stats(task.resolve(selected), request)
            return ViewerResult(info, {**result.stats, "selected": stats}, result.rows)

        self.fetch(work, self._show)

    def on_partial_result(self, result: ViewerResult) -> None:
        """The plot without its selection."""
        self.result, self._plot_of = result, self._asked_for
        self.replot()

    def drop_results(self) -> None:
        """Without the selected rows' numbers, the plot is still right."""
        result = self.result if self._plot_of == self._asked_for else None
        super().drop_results()
        if result is not None:
            self.result = replace(result, stats={"all": result.stats["all"]})
            self.replot()

    def _show(self, result: ViewerResult) -> None:
        self._plot_of = self._asked_for
        if result.rows is not None:
            self._rows = (self.group_var and self.group_var.name, result.rows)
        if not self.n_selected:
            self.selection = ()
        self.selection_label.setText(count_text(self.n_selected))
        self._update_controls()
        self.replot()

    @property
    def n_selected(self) -> int:
        """How many rows are selected, as the machine counted them."""
        stats = self.result.stats if self.result is not None else {}
        return stats["selected"]["n_rows"] if "selected" in stats else 0

    # ------------------------------------------------------------------
    # Plot

    def replot(self) -> None:
        """Draw the last result with the current options."""
        self.plot.clear()
        self.legend.clear()
        self.profiles, self.selected_profiles = [], []
        self.legend.setVisible(self.result is not None and self.group_var is not None)
        if self.result is None:
            self.feature_axis.set_labels([], [])
            return
        x = np.arange(1, len(self.features) + 1)
        self.feature_axis.set_labels(x, list(self._names()))
        self.plot.getAxis("left").use_time(all(var.is_time for var in self.features))
        features = [self.data.domain.index(var) for var in self.features]
        self.profiles, self.selected_profiles = (
            profiles(self.result.stats[name]["columns"], features, self.group_var)
            if name in self.result.stats
            else []
            for name in ("all", "selected")
        )
        if self.show_range:
            for shown, alpha in (
                (self.profiles, RANGE_ALPHA), (self.selected_profiles, SELECTED_RANGE_ALPHA)
            ):  # fmt: skip
                for profile in shown:
                    self._draw_range(x, profile, alpha)
        if self.lines_shown and self.result.rows is not None:
            self._draw_lines(self.result.rows)
        for profile in self.profiles:
            self._draw_mean(x, profile)
        add_to_legend(self.legend, self.group_var, size=10, symbol="s")
        self._show_all()

    def _show_all(self) -> None:
        """Zoom out to what is drawn, unless the user zoomed into a part."""
        drawn = [[0, 0]] if not self.profiles else []
        for profile in self.profiles:
            if self.show_range or self.lines_shown:
                drawn.append((profile.low, profile.high))
            if self.show_mean:
                drawn.append((profile.mean, profile.mean))
            if self.show_error:
                drawn.append((profile.mean - profile.deviation, profile.mean + profile.deviation))
        values = np.concatenate([np.ravel(ends) for ends in drawn or [[0, 0]]])
        values = values[np.isfinite(values)]
        if values.size:
            ends = float(values.min()), float(values.max())
            new = self._drawn is not self.data
            self.graph.show_range((0.8, len(self.features) + 0.2), ends, new=new)
            self._drawn = self.data

    def _add(self, item: Any) -> None:
        """Add an item to the plot, whose range :meth:`_show_all` sets."""
        self.plot.addItem(item, ignoreBounds=True)

    def _draw_range(self, x: np.ndarray, profile: Profile, alpha: int) -> None:
        """The area between the lowest and the highest values."""
        known = np.isfinite(profile.low) & np.isfinite(profile.high)
        x, low, high = x[known].astype(float), profile.low[known], profile.high[known]
        outline = np.concatenate([x, x[::-1]]), np.concatenate([low, high[::-1]])
        area = QGraphicsPathItem(pg.arrayToQPath(*outline))
        area.setPen(QPen(Qt.PenStyle.NoPen))
        area.setBrush(_translucent(profile.color, alpha))
        self._add(area)

    def _draw_mean(self, x: np.ndarray, profile: Profile) -> None:
        """The means and the error bars around them. As in Orange, a curve goes on over a
        feature of which the group has no value."""
        known = np.isfinite(profile.mean)
        x, mean = x[known], profile.mean[known]
        color = profile.color.darker(110)
        if self.show_mean:
            self._add(pg.PlotCurveItem(x, mean, pen=cosmetic_pen(color, MEAN_WIDTH)))
        if self.show_error:
            deviation = np.nan_to_num(profile.deviation[known])
            self._add(
                pg.ErrorBarItem(
                    x=x, y=mean, top=deviation, bottom=deviation, beam=0.02,
                    pen=cosmetic_pen(color.darker(130), 1),
                )
            )  # fmt: skip

    def _draw_lines(self, rows: Table) -> None:
        """A line for each row that is in a group, the selected ones on top of the
        others, and thicker unless there are very many."""
        # A column at a time, because the table may be sparse.
        values = np.column_stack([rows.get_column(name) for name in self._names()])
        selected = row_groups(rows, self._marks()) > 0
        codes = np.zeros(len(rows))
        if self.group_var is not None:
            codes = rows.get_column(self.group_var.name)
        n_values = np.count_nonzero(selected) * len(self.features)
        width = SELECTED_LINE_WIDTH if n_values <= THICK_VALUES else 1
        alpha = OTHER_LINE_ALPHA if selected.any() else LINE_ALPHA
        for part, pen_width, opacity in (
            (np.ones(len(rows), dtype=bool), 1, alpha),
            (selected, width, SELECTED_LINE_ALPHA),
        ):
            smooth = pen_width == 1 and values.size <= SMOOTH_VALUES
            for profile in self.profiles:
                color = _translucent(profile.color, opacity)
                self._draw_group(values[part & (codes == profile.index)], color, pen_width, smooth)

    def _draw_group(self, values: np.ndarray, color: QColor, width: int, smooth: bool) -> None:
        """The lines of the rows of a group. Where a value is missing between two others,
        a dashed line joins these."""
        rows, columns = np.nonzero(np.isfinite(values))
        same_row = rows[1:] == rows[:-1]
        next_column = np.diff(columns) == 1
        for joined, style in (
            (same_row & next_column, Qt.PenStyle.SolidLine),
            (same_row & ~next_column, Qt.PenStyle.DashLine),
        ):
            if joined.any():
                to_next, to_last = np.append(joined, False), np.append(False, joined)
                # Only points with a line: Qt can crash on a path with many others.
                points = to_next | to_last
                x, y = columns[points] + 1, values[rows[points], columns[points]]
                pen = cosmetic_pen(color, width, style)
                self._add(
                    pg.PlotCurveItem(x, y, connect=to_next[points], pen=pen, antialias=smooth)
                )

    # ------------------------------------------------------------------
    # Selection

    def _line_drawn(self, start: QPointF, end: QPointF) -> None:
        """The user drew a line over the plot."""
        change = set_change(QApplication.keyboardModifiers())
        stroke = (change, start.x(), start.y(), end.x(), end.y())
        earlier = self.selection[1] if self.selection and change != "replace" else ()
        self._select((*earlier, stroke))

    def _clicked(self, _: QPointF) -> None:
        """A click selects nothing. With a modifier key, it changes nothing."""
        if self.selection and set_change(QApplication.keyboardModifiers()) == "replace":
            self._select(())

    def _select(self, strokes: tuple[Stroke, ...]) -> None:
        """Select the rows whose lines ``strokes`` cross: the machine finds them."""
        if self.result is not None:
            self.selection = (self._names(), strokes) if strokes else ()
            self.refresh()

    def _marks(self) -> list[Mark]:
        return [(1, Crossing(*self.selection))] if self.selection else []

    def selected_table(self) -> Table | None:
        if not self.n_selected:
            return None
        return selected_rows(self.data, self._marks(), n_rows=self.n_selected)

    def annotated_table(self) -> Table | None:
        if self.result is None or not self.result.info.n_rows:
            return None
        return annotated_rows(self.data, [annotation(self._marks())])

    def send_report(self) -> None:
        """Report the plot and its groups, as Orange's Line Plot does."""
        if self.data is None:
            return
        self.report_plot()
        caption = report.render_items_vert((("Group by", self.group_var),))
        if caption:
            self.report_caption(caption)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudLinePlot).run()
