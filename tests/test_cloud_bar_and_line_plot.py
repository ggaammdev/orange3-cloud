"""Cloud Bar Plot and Cloud Line Plot: the bars, means, ranges, lines and outputs are
those of Orange's widgets on the same table and settings. A table with more rows than
can be drawn gets no bars, and no lines but the same means, ranges and selections.
"""

from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from AnyQt.QtCore import QPointF, QRectF, Qt
from AnyQt.QtGui import QPainterPath
from AnyQt.QtWidgets import QToolTip
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.data.filter import FilterContinuous, Values
from Orange.widgets.visualize.owbarplot import OWBarPlot
from Orange.widgets.visualize.owlineplot import OWLinePlot
from pyqtgraph import PlotCurveItem
from step_widgets import StepWidgetTest
from test_selections import drag, on_plot, pressing

from orangecontrib.cloud.client.errors import CloudOutOfMemoryError
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.recipes.selection import SelectedRows
from orangecontrib.cloud.widgets import owcloudbarplot, owcloudlineplot
from orangecontrib.cloud.widgets.base import CloudTask
from orangecontrib.cloud.widgets.owcloudbarplot import ENUMERATION, OWCloudBarPlot
from orangecontrib.cloud.widgets.owcloudgroupby import OWCloudGroupBy
from orangecontrib.cloud.widgets.owcloudlineplot import OWCloudLinePlot
from orangecontrib.cloud.widgets.selection import ALT, CTRL, SHIFT

NO_KEY = Qt.KeyboardModifier.NoModifier


def table(n_rows=190, seed=0):
    """Numeric columns with missing values, one of them constant and one a time, and
    groups: one without rows, one with a single row, and rows without a group."""
    rng = np.random.default_rng(seed)
    group = rng.choice([0, 1, 3, np.nan], n_rows, p=[0.4, 0.3, 0.2, 0.1])
    group[7] = 4
    X = np.column_stack(
        [
            rng.normal(size=(n_rows, 3)) + np.nan_to_num(group)[:, None],
            np.full(n_rows, 2.0),
            1.7e9 + rng.integers(0, 10**7, n_rows),
        ]
    )
    X[rng.random(X.shape) < 0.1] = np.nan
    X[group == 3, 1] = np.nan  # a group without any value of a feature
    names = [ContinuousVariable(name) for name in ("a", "b", "c", "same")]
    domain = Domain(
        [*names, TimeVariable("day")],
        DiscreteVariable("group", values=("many", "some", "none", "no b", "one")),
        [
            DiscreteVariable("side", values=("left", "right")),
            StringVariable("name"),
            ContinuousVariable("size"),
        ],
    )
    metas = np.empty((n_rows, 3), dtype=object)
    metas[:, 0] = rng.choice([0.0, 1.0, np.nan], n_rows)
    metas[:, 1] = rng.choice(["", "first", "a second & longer name"], n_rows)
    metas[:, 2] = rng.exponential(size=n_rows).round(2)
    return Table.from_numpy(domain, X, group, metas)


class PlotTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def wait(self, w):
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w), self.messages(w)

    def assert_same_outputs(self, w, orange):
        """Orange's Selected Data has the rows in the order of a Python set."""
        selected, annotated = self.outputs(w)
        assert (selected is None) == (not orange.selection)
        if selected is not None:
            self.assert_same(selected, self.local[sorted(orange.selection)])
            assert selected.ref.n_rows == len(orange.selection)
        self.assert_same(annotated, self.get_output("Data", widget=orange))

    def window(self, w):
        w.resize(900, 560)
        w.show()
        self.process_events()
        return w


class TestBarPlot(PlotTest):
    __test__ = True

    def both(self, **choices):
        """The Cloud widget and Orange's with the same columns."""
        w, _ = self.run_widget(OWCloudBarPlot, self.cloud)
        orange, _ = self.run_widget(OWBarPlot, self.local)
        for widget, data in ((w, self.cloud), (orange, self.local)):
            for name, column in choices.items():
                known = column is not None and column != ENUMERATION
                setattr(widget, name, data.domain[column] if known else column)
        w.redraw()
        orange.clear_cache()
        orange.graph.reset_graph()
        assert not self.messages(w) and w.task is None
        return w, orange

    def assert_same_plot(self, w, orange):
        np.testing.assert_array_equal(w.heights, orange.get_values())
        assert w.labels() == list(orange.get_labels())
        palette = w._palette()
        assert [palette[color] for color in w.colors()] == orange.get_colors()
        # What the plot draws of them: a bar for each row that has a value.
        drawn = {x: h for item, _ in w._bars.values() for x, h in zip(*item.getData(), strict=True)}
        assert drawn == {i: h for i, h in enumerate(orange.get_values()) if np.isfinite(h)}
        for axis, name in ((w.group_axis, "group_axis"), (w.annotation_axis, None)):
            other = getattr(orange.graph, name) if name else orange.graph.getAxis("bottom")
            assert sorted(axis.labels()) == sorted(other._tickLevels[0])
            assert (axis.isVisible(), axis.labelText) == (other.isVisible(), str(other.labelText))
        lines = [] if w._group_lines is None else w._group_lines.xvals
        items = orange.graph.getPlotItem().items
        expected = [item.value() for item in items if type(item).__name__ == "InfiniteLine"]
        np.testing.assert_allclose(sorted(lines), sorted(expected))
        legend = [label.text for _, label in w.legend.items] if w.legend.isVisible() else []
        assert legend == [label.text for _, label in orange.graph.legend.items]

    def test_same_as_orange(self):
        w, orange = self.both()
        assert w.selected_var.name == orange.selected_var.name == "size"
        assert w.color_var.name == orange.color_var.name == "group"
        self.assert_same_plot(w, orange)
        for choices in (
            {"selected_var": "a", "group_var": "group", "annot_var": "name", "color_var": "side"},
            {"selected_var": "b", "group_var": "side", "color_var": None},
            {"selected_var": "same", "annot_var": ENUMERATION, "group_var": "group"},
            {"selected_var": "day", "annot_var": "side"},
        ):
            self.assert_same_plot(*self.both(**choices))
        assert self.both(selected_var="day")[0].plot.getAxis("left")._use_time

    def test_selection(self):
        w, orange = self.both(selected_var="a", group_var="group")
        self.window(w)
        self.assert_same_outputs(w, orange)  # nothing selected: all rows in Data
        bar = next(i for i, height in enumerate(w.heights) if height < 0)
        height = w.heights[bar]
        for keys, *what in (
            (NO_KEY, QPointF(bar + 0.3, height / 2)),
            (NO_KEY, QRectF(9.5, 0.1, 30, 1)),
            (SHIFT, QRectF(60, -3, 25, 2.9)),
            (CTRL, QRectF(35, -9, 40, 18)),
            (ALT, QRectF(60.9, -1, 8, 2)),
            (CTRL, QPointF(100, w.heights[100] / 2)),
            (CTRL, QPointF(bar + 0.45, height / 2)),  # beside the bar: no change
        ):
            for graph in (w.graph, orange.graph):
                with pressing(keys):
                    if isinstance(what[0], QPointF):
                        select = graph.clicked if graph is w.graph else graph.select_by_click
                    else:
                        select = graph.select_by_rectangle
                    select(what[0])
            assert np.flatnonzero(w.selected).tolist() == sorted(orange.selection) != []
            assert (
                sum(len(places) for _, places in w._bars.values()) == np.isfinite(w.heights).sum()
            )
        self.assert_same_outputs(w, orange)
        assert w.selection_label.text() == f"{len(orange.selection)} rows selected"
        # The rows stay selected with other choices, and in the saved workflow.
        w.group_var = None
        w.redraw()
        assert w._bars[True][0].getData()[0].tolist() == sorted(
            row for row in orange.selection if np.isfinite(w.heights[row])
        )
        w.annot_var = ENUMERATION
        again, _ = self.reopened(w, self.cloud)
        self.assert_same_outputs(again, orange)
        assert np.array_equal(again.selected, w.selected)
        assert again.group_var is None and again.labels()[:2] == ["1", "2"]
        other, _ = self.reopened(w, self.upload(self.local[:80]))
        assert not other.selected.any() and self.outputs(other)[0] is None
        w.graph.clicked(QPointF(0, 99))
        assert not w.selected.any() and self.outputs(w)[0] is None

    def test_mouse(self):
        """Clicks, drags and tooltips in the window, and bars narrower than a pixel."""
        w = self.window(self.both(selected_var="day", color_var="side")[0])
        drag(w.plot, [on_plot(w.plot, 3, 1e9)])
        assert np.flatnonzero(w.selected).tolist() == [3]
        drag(w.plot, [on_plot(w.plot, x, 1e9) for x in (10, 15, 20)])
        inside = np.flatnonzero(np.isfinite(w.heights[10:21])) + 10
        assert set(inside[1:-1]) <= set(np.flatnonzero(w.selected)) <= set(range(9, 22))
        position = w.plot.getViewBox().mapViewToScene(QPointF(3, 1e9))
        event = type("Help", (), {"scenePos": lambda _: position, "screenPos": lambda _: None})()
        with patch.object(QToolTip, "showText") as show:
            assert w._show_tooltip(event)
        shown = show.call_args.args[1]
        assert f"day = {self.local[3]['day']}" in shown and "<b>Features</b>" in shown
        # Narrow bars have outlines in their own colours, or white ones would hide them.
        item, colors = w._bars[False]
        assert w._narrow and item._pens[0].color() == w._palette()[colors[0]]
        w.graph.view_box.setRange(xRange=(0, 20))
        assert not w._narrow and item._sharedPen.color().getRgb() == (255, 255, 255, 255)
        # That part stays with other colours, but not with other values.
        part = w.graph.view_box.viewRange()
        w.color_var = None
        w.redraw()
        assert w.graph.view_box.viewRange() == part
        w.selected_var = w.data.domain["a"]
        w.redraw()
        (low, high), _ = w.graph.view_box.viewRange()
        assert low < 0 and high > 189
        labels = w.annotation_axis
        labels.set_labels(range(190), [f"row {i}" for i in range(190)])
        assert len(labels.tickValues(0, 189, 400)[0][1]) < 50
        assert labels.tickValues(5, 10, 400)[0][1] == [5, 6, 7, 8, 9, 10]

    def test_too_many_rows(self):
        """It refuses instead of drawing a part of the rows, and says what to do."""
        with patch.object(owcloudbarplot, "MAX_POINTS", 100):
            w, outputs = self.run_widget(OWCloudBarPlot, self.cloud)
            (message,) = self.messages(w)
            assert message.startswith("The table has 190 rows.") and "Cloud Group By" in message
            assert outputs == [None, None] and not w._bars and not w.cloud_status
            self.send_signal(w.Inputs.data, self.upload(self.local[:100]), widget=w)
            self.wait(w)
            assert len(w.heights) == 100 and self.outputs(w)[1] is not None

    def test_no_numbers(self):
        local = self.local.transform(Domain([self.local.domain["side"]]))
        w, outputs = self.run_widget(OWCloudBarPlot, self.upload(local))
        orange, expected = self.run_widget(OWBarPlot, local)
        assert self.messages(w) == self.messages(orange) != set()
        assert outputs[0] is None
        self.assert_same(outputs[1], expected[1])
        self.send_signal(w.Inputs.data, None, widget=w)
        assert not self.messages(w) and self.outputs(w) == [None, None]


def segments(curves):
    """The lines that pyqtgraph draws for curves."""
    found = set()
    for curve in curves:
        path, last = curve.getPath(), None
        for i in range(path.elementCount()):
            element = path.elementAt(i)
            point = element.x, element.y
            line = element.type == QPainterPath.ElementType.LineToElement
            if line and point != last:
                found.add((last, point))
            last = point
    return found


class TestLinePlot(PlotTest):
    __test__ = True

    def both(self, local=None, cloud=None, group="group", **settings):
        w, _ = self.run_widget(OWCloudLinePlot, cloud or self.cloud, **settings)
        orange, _ = self.run_widget(OWLinePlot, local or self.local, **settings)
        for widget in (w, orange):
            widget.group_var = group and widget.data.domain[group]
        w.refresh()
        orange._OWLinePlot__group_var_changed()
        self.wait(w)
        return w, orange

    def assert_same_plot(self, w, orange):
        """The same means, ranges, error bars and lines per group."""
        groups = orange.graph.groups
        assert [p.color.name() for p in w.profiles] == [g.color.name() for g in groups]
        for profile, group in zip(w.profiles, groups, strict=True):
            low, high = (curve.getOriginalDataset()[1] for curve in group.range.curves)
            for got, expected in (
                (profile.mean, group.mean.getData()[1]),
                (profile.low, low),
                (profile.high, high),
                (profile.deviation, group.error_bar.opts["top"]),
            ):
                np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
        names = [var.name for var in orange.graph_variables]
        assert w.feature_axis.labels() == list(enumerate(names, 1))
        ranges = {
            index: [curve.getOriginalDataset()[1] for curve in group.sel_range.curves]
            for index, group in enumerate(groups)
            if set(group.indices) & set(orange.selection or ())
        }
        of_groups = [profile.index for profile in w.profiles]
        assert [of_groups.index(p.index) for p in w.selected_profiles] == list(ranges)
        for profile, expected in zip(w.selected_profiles, ranges.values(), strict=True):
            np.testing.assert_array_equal((profile.low, profile.high), expected)
        self.assert_same_lines(w, orange)

    def assert_same_lines(self, w, orange):
        curves = [item for item in w.plot.plotItem.items if isinstance(item, PlotCurveItem)]
        by_kind = {}
        for curve in curves:
            joined = curve.opts["connect"]
            if isinstance(joined, np.ndarray):  # Qt can crash on points without a line
                assert (joined[:-1] | joined[1:]).all() and joined[0] and not joined[-1]
            pen = curve.opts["pen"]
            by_kind.setdefault((pen.width(), pen.style()), []).append(curve)
        solid, dashed = Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine
        for width, style, name in (
            (1, solid, "profiles"),
            (1, dashed, "missing_profiles"),
            (3, solid, "sel_profiles"),
            (3, dashed, "sel_missing_profiles"),
        ):
            shown = segments(by_kind.get((width, style), ()))
            if not w.lines_shown:
                assert not shown
            elif orange.selection or width == 1:
                expected = segments(getattr(group, name) for group in orange.graph.groups)
                assert shown == expected and (shown or style == dashed), name

    def stroke(self, w, orange, start, end, keys=NO_KEY):
        """Draw the same line over both plots."""
        with pressing(keys):
            w.graph.line_drawn(QPointF(*start), QPointF(*end))
            mask = orange.graph.view_box.get_selected(QPointF(*start), QPointF(*end))
            orange.selection_changed(mask)
        self.wait(w)
        assert w.n_selected == len(orange.selection)

    def test_same_as_orange(self):
        sparse = Table.from_numpy(
            Domain([ContinuousVariable(f"w{i}") for i in range(6)], self.local.domain.class_var),
            sp.random(190, 6, 0.4, "csr", random_state=1), self.local.Y,
        )  # fmt: skip
        for local, group, settings in (
            (self.local, "group", {}),
            (self.local, "group", {"show_profiles": True, "show_error": True}),
            (self.local, None, {"show_profiles": True, "show_mean": False}),
            (sparse, "group", {"show_profiles": True}),
        ):
            cloud = self.cloud if local is self.local else self.upload(local)
            w, orange = self.both(local, cloud, group, **settings)
            self.assert_same_plot(w, orange)
        # Options that only change the drawing need no answer from the machine.
        w, _ = self.both()
        w.controls.show_error.click()
        assert w.task is None and w.show_error
        w.controls.show_profiles.click()  # the rows aren't here yet
        self.wait(w)
        assert w.lines_shown and w.result.rows is not None

    def test_selection(self):
        """The same with and without the lines, whose rows the machine finds alone."""
        for most in (20_000, 100):
            with patch.object(owcloudlineplot, "MAX_POINTS", most):
                w, orange = self.both(show_profiles=True)
                assert w.lines_shown == (w.result.rows is not None) == (most == 20_000)
                assert w.controls.show_profiles.isEnabled() == w.lines_label.isHidden()
                assert w.lines_shown == w.lines_label.isHidden()
                self.assert_same_outputs(w, orange)
                for start, end, keys in (
                    ((1.2, -1), (1.3, 1), NO_KEY),
                    ((2.5, 0), (1.5, 3), NO_KEY),
                    ((3.9, 1.8), (3.1, 2.5), SHIFT),
                    ((2, 0.5), (2, 4), CTRL),  # along a feature
                    ((0.1, 5), (2.9, -2), ALT),
                    ((4.5, 1), (9, 1.71e9), CTRL),
                ):
                    self.stroke(w, orange, start, end, keys)
                self.assert_same_plot(w, orange)
                self.assert_same_outputs(w, orange)
                # Rows without a group aren't drawn, but selected, as in Orange.
                assert np.isnan(self.local.Y[orange.selection]).any()
                again, _ = self.reopened(w, self.cloud)
                assert again.selection == w.selection
                self.assert_same_outputs(again, orange)
                self.stroke(w, orange, (1.2, 50), (1.3, 60))
                assert not w.selection and not w.selected_profiles
                self.assert_same_outputs(w, orange)
        # Not over features in another order, where the lines would select something else.
        domain = self.cloud.domain
        other = Domain(domain.attributes[::-1], domain.class_var, domain.metas)
        other = self.cloud.transform(other)
        other, outputs = self.reopened(again, other)
        assert not other.selection and outputs[0] is None

    def test_mouse(self):
        w = self.window(self.both()[0])
        drag(w.plot, [on_plot(w.plot, x, y) for x, y in ((3.9, 1e8), (4.3, 5e8), (4.6, 9e8))])
        self.wait(w)
        a, b = (self.local.get_column(name) for name in ("same", "day"))
        assert w.n_selected == np.sum(np.isfinite(a) & np.isfinite(b)) > 100
        with pressing(CTRL):
            drag(w.plot, [on_plot(w.plot, 2, 1e9)])
        assert w.task is None and w.selection
        drag(w.plot, [on_plot(w.plot, 2, 1e9)])
        self.wait(w)
        assert not w.selection and self.outputs(w)[0] is None
        # Only means: there is nothing to select, as in Orange.
        w.controls.show_range.click()
        drag(w.plot, [on_plot(w.plot, x, y) for x, y in ((3.9, 1e8), (4.3, 5e8), (4.6, 9e8))])
        assert w.task is None and not w.selection

    def test_no_room_for_the_selection(self):
        """A saved selection that the machine refuses leaves the plot, and can be cleared."""
        w, orange = self.both()
        self.stroke(w, orange, (1.2, -1), (1.3, 1))

        def resolve(task, data, resolve=CloudTask.resolve):
            if any(isinstance(step, SelectedRows) for _, step in data.steps):
                raise CloudOutOfMemoryError(ErrorCode.OUT_OF_MEMORY, "Too large.")
            return resolve(task, data)

        with patch.object(CloudTask, "resolve", resolve):
            again, outputs = self.reopened(w, self.cloud)
            assert again.Error.out_of_memory.is_shown() and again.selection == w.selection
            assert len(again.profiles) == 4 and outputs == [None, None]
            again.graph.clicked(QPointF(0, 0))
            self.wait(again)
        orange.selection = None
        orange.commit.now()
        self.assert_same_outputs(again, orange)

    def test_same_as_group_by(self):
        """Cloud Group By's numbers of the same groups, computed in another way."""
        w, _ = self.both()
        group_by, _ = self.run_widget(OWCloudGroupBy, self.cloud)
        domain = self.cloud.domain
        group_by.gb_attrs = [domain["group"]]
        group_by.aggregations = {
            var: {"Mean", "Min. value", "Max. value"} for var in domain.attributes
        }
        group_by.commit.now()
        self.wait(group_by)
        rows = self.rows(self.outputs(group_by)[0])
        found = {str(row["group"]): row for row in rows}
        for profile in w.profiles:
            row = found[w.group_var.values[profile.index]]
            for name, values in (
                ("Mean", profile.mean), ("Min. value", profile.low), ("Max. value", profile.high)
            ):  # fmt: skip
                expected = [float(row[f"{var.name} - {name}"]) for var in w.features]
                np.testing.assert_allclose(values, expected, rtol=1e-12)

    def test_messages(self):
        side = Domain([self.local.domain["side"]], None, [self.local.domain["name"]])
        nothing = Values([FilterContinuous("a", FilterContinuous.Greater, 100)])
        for change in (lambda data: data.transform(side), nothing):
            w, outputs = self.run_widget(OWCloudLinePlot, change(self.cloud))
            orange, expected = self.run_widget(OWLinePlot, change(self.local))
            assert self.messages(w) == self.messages(orange)
            assert outputs == [None, None] and not w.profiles
            assert expected[0] is None and not expected[1]  # Orange 3.39: without rows
        w, _ = self.run_widget(OWCloudLinePlot, self.cloud, show_range=False, show_mean=False)
        assert self.messages(w) == {"No display option is selected."}
        w.controls.show_range.click()
        assert not self.messages(w)
        with patch.object(owcloudlineplot, "MAX_FEATURES", 3):
            w, _ = self.run_widget(OWCloudLinePlot, self.cloud)
            assert w.Information.too_many_features.is_shown() and len(w.profiles[0].mean) == 3
        with patch.object(owcloudlineplot, "MAX_GROUPS", 4):
            w, outputs = self.run_widget(OWCloudLinePlot, self.cloud)
            (message,) = self.messages(w)
            assert message.startswith("'group' has 5 values") and "at most 4 groups" in message
            assert outputs == [None, None] and not w.profiles
            w.group_var = None
            w.refresh()
            self.wait(w)
            assert len(w.profiles) == 1 and self.outputs(w)[1] is not None
