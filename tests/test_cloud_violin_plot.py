"""Cloud Violin Plot: its curves, boxes, dots, lines and outputs are those of
Orange's Violin Plot on the same table and settings, and the curves of a large
table, whose values are binned first, are as close to Orange's as its help says.
"""

from unittest.mock import patch

import numpy as np
import pytest
from AnyQt.QtCore import QPointF, Qt
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, TimeVariable
from Orange.widgets.visualize import owviolinplot as orange_module
from Orange.widgets.visualize.owviolinplot import OWViolinPlot
from step_widgets import StepWidgetTest
from test_selections import pressing

from orangecontrib.cloud.protocol.tables import STATS_KERNELS, StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.route import compute_stats
from orangecontrib.cloud.widgets import owcloudviolinplot
from orangecontrib.cloud.widgets.owcloudviolinplot import OWCloudViolinPlot
from orangecontrib.cloud.widgets.selection import SHIFT

NO_KEY = Qt.KeyboardModifier.NoModifier
#: What the help page says: at most this share of a curve's height.
PRECISION = 1e-4


def table(n_rows=600, seed=0):
    """Numeric columns, a time and a numeric meta column with missing values, and
    groups: two of different sizes, one without rows, one with a single row and one
    with the same value in each row, and rows without a group."""
    rng = np.random.default_rng(seed)
    group = rng.choice([0, 1, 4, np.nan], n_rows, p=[0.6, 0.2, 0.1, 0.1])
    group[7] = 3
    x = rng.normal(size=n_rows) + np.nan_to_num(group)
    x[group == 4] = 2.5
    price = rng.lognormal(3, 1, n_rows).round(1)
    day = 1.7e9 + rng.exponential(1e7, n_rows).round()
    size = rng.integers(0, 5, n_rows).astype(float)
    for column in (x, price, day, size):
        column[rng.random(n_rows) < 0.05] = np.nan
    x[7] = 1.25
    domain = Domain(
        [ContinuousVariable("x"), ContinuousVariable("price"), TimeVariable("day")],
        DiscreteVariable("group", values=("many", "few", "none", "one", "same")),
        [ContinuousVariable("size"), DiscreteVariable("side", values=("left", "right"))],
    )
    metas = np.column_stack([size, rng.integers(0, 2, n_rows)]).astype(object)
    return Table.from_numpy(domain, np.column_stack([x, price, day]), group, metas)


def orange_curve(values, kernel):
    """The curve that Orange's Violin Plot draws, before scaling."""
    kde, bandwidth = orange_module.fit_kernel(values, kernel)
    ends = values.min() - 2 * bandwidth, values.max() + 2 * bandwidth
    x = np.linspace(*ends, 1000)
    return x, np.exp(kde.score_samples(x.reshape(-1, 1)))


@pytest.mark.parametrize("kernel", STATS_KERNELS)
def test_binned_curves(kernel):
    """A few values that repeat, heavy tails, values with gaps, and in each column a
    group of 40 rows next to one of 20,000."""
    n, rng = 20_040, np.random.default_rng(1)
    columns = np.column_stack(
        [
            rng.normal(1e6, 1, n),
            rng.lognormal(0, 1.5, n),
            rng.standard_cauchy(n),
            rng.integers(0, 10, n),
            np.where(rng.random(n) < 0.5, 0, rng.exponential(size=n)),
        ]
    )
    group = DiscreteVariable("group", values=("huge", "tiny"))
    domain = Domain([ContinuousVariable(f"x{i}") for i in range(5)], group)
    data = Table.from_numpy(domain, columns, np.arange(n) >= 20_000)
    request = StatsRequest(
        kind=StatsKind.DENSITY, columns=list(range(5)), group_by=5, kernel=kernel
    )
    parts = slice(20_000), slice(20_000, n)
    expected = [[orange_curve(column[part], kernel) for part in parts] for column in columns.T]
    for values_up_to in (0, n):
        answer = compute_stats(data, request.model_copy(update={"values_up_to": values_up_to}))
        for i, column in answer["columns"].items():
            for got, (x, y) in zip(column["groups"], expected[i], strict=True):
                binned = not values_up_to and got["n"] > 40  # else each row counts itself
                precision = PRECISION if binned else 1e-9
                np.testing.assert_allclose(got["x"], x, rtol=1e-12, atol=1e-9)
                assert np.abs(got["y"] - y).max() < precision * y.max(), (i, got["n"])


class TestViolinPlot(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def wait(self, w):
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w)

    def both(self, var, group, **settings):
        """The Cloud widget and Orange's with the same columns and settings."""
        w, _ = self.run_widget(OWCloudViolinPlot, self.cloud, **settings)
        orange, _ = self.run_widget(OWViolinPlot, self.local, **settings)
        for widget, data in ((w, self.cloud), (orange, self.local)):
            widget.value_var = data.domain[var]
            widget.group_var = group and data.domain[group]
        w._variables_changed()
        self.wait(w)
        orange.apply_value_var_sorting()
        orange.apply_group_var_sorting()
        orange.setup_plot()
        return w, orange

    def assert_same_plot(self, w, orange):
        """The same outlines, boxes, dots and lines, at places in the same order."""
        graph = orange.graph
        items = zip(
            graph._ViolinPlot__violin_items, graph._ViolinPlot__box_items,
            graph._ViolinPlot__median_items, graph._ViolinPlot__strip_items, strict=True,
        )  # fmt: skip
        for violin, (outline, box, median, dots) in zip(w.violins, items, strict=True):
            path = outline._ViolinItem__violin_path
            points = [(path.elementAt(i).x, path.elementAt(i).y) for i in range(1000)]
            across, along = np.array(points if path.elementCount() > 1000 else [(0, 0)]).T
            if not w.vertical:
                across, along = along, across
            top = across.max() or 1
            if violin.x.size:
                np.testing.assert_allclose(violin.x, along, rtol=1e-12, atol=1e-9)
                np.testing.assert_allclose(violin.density, across, atol=1e-9 * top)
            else:
                assert not across.any()
            if violin.box:
                ends = [violin.box[name] for name in ("low", "q25", "q75", "high")]
                np.testing.assert_allclose(ends, box._BoxItem__box_plot_data, rtol=1e-12)
                assert violin.box["median"] == median.value
            # The lines and dots end on the drawn outline; Orange's on the exact curve.
            values, half = outline._ViolinItem__rug_plot_data
            np.testing.assert_array_equal(np.unique(violin.values), np.unique(values))
            np.testing.assert_allclose(violin.density_at(values), half, atol=1e-3 * top)
            np.testing.assert_array_equal(violin.values, dots._StripItem__ydata)
        assert w.order == list(graph._sorted_group_indices)
        side = "bottom" if w.vertical else "left"
        ticks, expected = (p.getAxis(side)._tickLevels for p in (w.plot, graph))
        if w.group_var is not None:
            assert [name for _, name in ticks[0]] == [name for _, name in expected[0]]

    def test_same_as_orange(self):
        for var, group, settings in (
            ("x", "group", {}),
            ("price", "group", {"kernel_index": 1, "scale_index": 1, "order_violins": True}),
            ("day", "side", {"kernel_index": 2, "scale_index": 2, "orientation_index": 0}),
            ("size", None, {"kernel_index": 1}),
        ):
            drawn = dict.fromkeys(("show_strip_plot", "show_rug_plot", "show_grid"), True)
            w, orange = self.both(var, group, **settings, **drawn)
            self.assert_same_plot(w, orange)
            value_axis = w.plot.getAxis("left" if w.vertical else "bottom")
            assert value_axis._use_time == (var == "day") and value_axis.labelText == var
        # Options that only change the drawing need no answer from the machine.
        w, orange = self.both("price", "group")
        w.controls.scale_index.activated.emit(1)
        w.controls.order_violins.click()
        orange.graph.set_scale(1)
        orange.graph.set_sort_items(True)
        assert w.task is None and w.scale_index == 1
        self.assert_same_plot(w, orange)

    def test_groups_without_a_curve(self):
        """They keep their places. Orange also draws them at 0, and in a place at least
        1 wide, which can leave nothing to see of the others."""
        w, _ = self.both("price", "group")
        assert [len(v.x) for v in w.violins] == [1000, 1000, 0, 0, 1000]
        assert w.place_width == 1.25 * max(v.width for v in w.violins) < 1
        w, _ = self.both("x", "group")
        assert [bool(v.box) for v in w.violins] == [True, True, False, True, True]
        assert w.violins[3].box["median"] == 1.25 and w.violins[4].extent == (2.5, 2.5)

    def test_order_by_relevance(self):
        settings = {"order_by_importance": True, "order_grouping_by_importance": True}
        w, orange = self.both("x", "group", **settings)
        for name, view in (("value_var", "_value_var_view"), ("group_var", "_group_var_view")):
            model = getattr(orange, view).model()
            expected = [model.index(i, 0).data() for i in range(model.rowCount())]
            combo = w.controls.__getattr__(name)
            assert [combo.itemText(i) for i in range(combo.count())] == expected
            assert combo.currentText() == getattr(orange, name).name
        assert expected[0] == "None" and w._column_models["value_var"][0].name == "x"
        w.controls.order_by_importance.click()
        self.wait(w)
        assert [v.name for v in w._column_models["value_var"]] == ["size", "x", "price", "day"]

    # Selection

    def drag(self, w, orange, group, low, high, keys=NO_KEY):
        """Drag over the same values of the same violin in both widgets."""
        place = w._places[w.order.index(group)]
        orange_place = orange.graph._sorted_group_indices[:].index(group) if w.group_var else 0
        orange_place *= orange.graph._max_item_width * (1 if w.vertical else -1)
        start, end = (w._xy(place, value) for value in (high, low))
        w.plot.pressed.emit(*start, keys)
        w.plot.dragged.emit(*end)
        w.plot.released.emit()
        self.wait(w)
        start, end = (QPointF(*w._xy(orange_place, value)) for value in (high, low))
        with pressing(keys):
            orange.graph._deselect(False)
            orange.graph._update_selection(start, end, False)
            orange.graph._update_selection(start, end, True)

    def assert_same_outputs(self, w, orange):
        for cloud, local in zip(self.outputs(w), self.outputs(orange), strict=True):
            assert (cloud is None) == (local is None)
            if cloud is not None:
                self.assert_same(cloud, local)

    def test_selection(self):
        w, orange = self.both("x", "group", orientation_index=0)
        self.assert_same_outputs(w, orange)  # nothing selected: all rows in Data
        self.drag(w, orange, 0, -0.5, 0.75)
        self.assert_same_outputs(w, orange)
        self.drag(w, orange, 1, 0, 1.5, SHIFT)
        self.drag(w, orange, 3, 1, 1.25, SHIFT)
        self.drag(w, orange, 1, 0.5, 3, SHIFT)  # instead of its first range
        assert [selected[0] for selected in w.selection] == ["many", "one", "few"]
        assert w.n_selected == len(orange.selection) > 10
        self.assert_same_outputs(w, orange)
        # It comes back with the workflow, and stays when the drawing changes.
        again, outputs = self.reopened(w, self.cloud)
        assert again.selection == w.selection and len(again._selection_items) == 3
        self.assert_same_outputs(again, orange)
        w.controls.orientation_index.buttons[1].click()
        w.controls.kernel_index.activated.emit(1)
        self.wait(w)
        orange.graph.set_orientation(Qt.Orientation.Vertical)
        self.assert_same_outputs(w, orange)
        # A range without rows, a click with Shift, and one without.
        self.drag(w, orange, 1, 50, 60)
        assert w.selection and self.outputs(w)[0] is None
        self.assert_same_outputs(w, orange)
        for keys, selected in ((SHIFT, 1), (NO_KEY, 0)):
            w.plot.pressed.emit(0, 0, keys)
            w.plot.released.emit()
            assert len(w.selection) == len(w._selection_items) == selected
        w, orange = self.both("day", None)
        self.drag(w, orange, 0, 1.7e9, 1.705e9)
        self.assert_same_outputs(w, orange)
        # With Shift too, a violin has one range. Orange draws one, but keeps all rows.
        self.drag(w, orange, 0, 1.71e9, 1.72e9, SHIFT)
        day = self.local.get_column("day")
        assert w.n_selected == np.sum((day >= 1.71e9) & (day <= 1.72e9)) < len(orange.selection)
        w.group_var = self.cloud.domain["side"]
        w._variables_changed()
        self.wait(w)
        assert not w.selection and self.outputs(w)[0] is None

    # What can't be drawn

    def test_many_rows(self):
        """Without the values there are no dots and lines, and the widget says why."""
        settings = {"show_strip_plot": True, "show_rug_plot": True}
        with patch.object(owcloudviolinplot, "MAX_POINTS", 100):
            w, _ = self.both("price", "side", **settings)
            assert not any(v.values.size for v in w.violins) and w.violins[0].x.size
            assert not w.controls.show_strip_plot.isEnabled()
            assert not w.rows_label.isHidden() and "more than" in w.rows_label.text()
        w, _ = self.both("price", "side", **settings)
        assert w.controls.show_strip_plot.isEnabled() and w.rows_label.isHidden()

    def test_messages(self):
        no_numeric = self.local.transform(Domain([self.local.domain["side"]]))
        for local in (no_numeric, self.local[:1]):
            w, outputs = self.run_widget(OWCloudViolinPlot, self.upload(local))
            orange, _ = self.run_widget(OWViolinPlot, local)
            assert self.messages(w) == self.messages(orange) != set()
            self.assert_same_outputs(w, orange)
        self.send_signal(w.Inputs.data, None, widget=w)
        assert not self.messages(w) and self.outputs(w) == [None, None]
        # Too many subgroups for a drawing; without them it is drawn again.
        with patch.object(owcloudviolinplot, "MAX_GROUPS", 4):
            w, outputs = self.run_widget(OWCloudViolinPlot, self.cloud)
            (message,) = self.messages(w)
            assert message.startswith("'group' has 5 values") and "Cloud Categories" in message
            assert outputs == [None, None] and not w.violins
            w.group_var = None
            w._variables_changed()
            self.wait(w)
            assert len(w.violins) == 1 and self.outputs(w)[1] is not None
