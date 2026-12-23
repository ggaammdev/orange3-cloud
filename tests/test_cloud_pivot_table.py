"""Cloud Pivot Table gives what Orange's Pivot Table gives on the full table: the
table shown with its totals, for every aggregation and kind of column, and the three
outputs, also for what is selected with clicks and drags. And where it gives the rows
of the selected cells and Orange's widget others, and what it refuses."""

import numpy as np
from AnyQt.QtCore import QEvent, QPointF, Qt
from AnyQt.QtGui import QMouseEvent
from AnyQt.QtWidgets import QApplication
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.data import filter as data_filter
from Orange.widgets.data.owpivot import OWPivot, Pivot
from step_widgets import TransformTest, small_table
from test_orange_copies import FOLLOWS, orange_version

from orangecontrib.cloud.protocol.recipes.pivot import (
    FUNCTIONS,
    MAX_CELLS,
    MAX_COLUMN_VALUES,
    GroupedData,
    PivotTable,
    WithoutTotals,
    possible,
)
from orangecontrib.cloud.server.ops.derive import replay
from orangecontrib.cloud.widgets.owcloudpivottable import BOXES, OWCloudPivotTable

LEFT, NOTHING = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
NO_KEY, CTRL = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALL = list(FUNCTIONS)


def test_oranges_choices():
    """The same aggregations and boxes, with the same limit of columns."""
    assert [function.name for function in Pivot.Functions] == ALL
    assert [Pivot.func_by_key[i].name for i in range(len(ALL))] == ALL
    boxes = [name for group in BOXES for column in group for name in column]
    assert boxes == [str(f) for f in OWPivot.AGGREGATIONS if isinstance(f, type(Pivot.Count))]
    assert OWPivot.MAX_VALUES == MAX_COLUMN_VALUES + 1  # it refuses so many


def shown(view):
    """What a view shows, with what can be selected, and the parts with one title."""
    model = view.model()
    places = [(i, j) for i in range(model.rowCount()) for j in range(model.columnCount())]
    items = {place: model.item(*place) for place in places}
    return {
        place: (item.text(), item.flags(), view.rowSpan(*place), view.columnSpan(*place))
        for place, item in items.items()
        if item is not None
    }


def mouse(view, *cells, keys=NO_KEY):
    """A click on a cell, or a drag from the first one over the others."""

    def send(kind, cell, button, buttons):
        position = QPointF(view.visualRect(view.model().index(*cell)).center())
        event = QMouseEvent(kind, position, view.mapToGlobal(position), button, buttons, keys)
        QApplication.sendEvent(view.viewport(), event)

    send(QEvent.Type.MouseButtonPress, cells[0], LEFT, LEFT)
    for cell in cells if len(cells) > 1 else ():  # a drag begins in the first cell
        send(QEvent.Type.MouseMove, cell, NOTHING, LEFT)
    send(QEvent.Type.MouseButtonRelease, cells[-1], LEFT, NOTHING)


class TestCloudPivotTable(TransformTest):
    __test__ = True

    def options(self, w, rows, columns, value, functions):
        """Choose them in the Cloud widget or in Orange's."""
        domain = w.data.domain
        w.row_feature, w.col_feature, w.val_feature = (
            None if name is None else domain[name] for name in (rows, columns, value)
        )
        if isinstance(w, OWCloudPivotTable):
            w.aggregations = functions
            w._options_changed()
        else:
            w.sel_agg_functions = {ALL.index(name) for name in functions}
            w._OWPivot__feature_changed()
        self.wait_until_finished(w, timeout=60000)

    def opened(self, *options):
        """Both widgets with these options."""
        widgets = []
        for cls, data in ((OWCloudPivotTable, self.cloud), (OWPivot, self.local)):
            w, _ = self.run_widget(cls, data)
            self.options(w, *options)
            w.resize(1000, 800)
            widgets.append(w)
        self.assert_widgets_same(*widgets)
        return widgets

    def assert_widgets_same(self, w, orange):
        """The same table, messages and outputs."""
        assert shown(w.table_view) == shown(orange.table_view)
        if orange_version() >= FOLLOWS:
            assert self.messages(w) == self.messages(orange)
        for table, expected in zip(self.outputs(w), self.outputs(orange), strict=True):
            assert (table is None) == (expected is None)
            if expected is None:
                continue
            self.assert_same(table, expected)
            for var, other in zip(table.domain.variables, expected.domain.variables, strict=True):
                assert getattr(var, "values", ()) == getattr(other, "values", ())
                if var.is_time:
                    assert (var.have_date, var.have_time) == (other.have_date, other.have_time)

    def test_same_as_orange(self):
        """Every aggregation for every kind of values, next to others and alone."""
        cases = [
            ("kind", "y", None, ["Count"]),
            ("kind", "y", "z", ALL),
            ("x", "kind", "x", ["Mean", "Var"]),  # with infinity
            ("day", "kind", "kind", ["Majority"]),
            ("m", "y", "y", ["Count", "Majority"]),
            ("y", None, "m", ["Sum", "Mode"]),
            ("kind", None, "tags", ALL),
            ("y", "kind", "day", ["Mean", "Min", "Max", "Mode", "Median"]),  # times
            ("y", "kind", "end", ["Count", "Sum", "Var"]),  # numbers
            ("y", "kind", "day", ALL),  # both, as texts
            ("y", "kind", "z", []),
            ("y", "y", None, ["Mean"]),
        ]
        for rows, columns, value, functions in cases:
            with self.subTest(rows=rows, columns=columns, value=value, functions=functions):
                w, _ = self.opened(rows, columns, value, functions)
                assert "From all 400 rows." in w.cloud_status

    def test_first_result(self):
        """Orange's first choices: the target, and the rows' number."""
        w, _ = self.run_widget(OWCloudPivotTable, self.cloud)
        orange, _ = self.run_widget(OWPivot, self.local)
        assert w.row_feature == orange.row_feature == self.local.domain["y"]
        assert w.val_feature == orange.val_feature and w.col_feature is None
        assert [n for n, box in w.boxes.items() if box.isChecked()] == w.aggregations == ["Count"]
        self.assert_widgets_same(w, orange)
        w.send_report()
        for name in ("Mean", "Count"):
            w.boxes[name].click()
        self.wait_until_finished(w)
        assert w.output_tables()[1][1].domain["Aggregate"].values == ("Mean",)

    def test_selections(self):
        """Filtered Data has the rows of the selected cells: single ones, rows, columns,
        totals, all of them, and drags, also with modifier keys. The table starts with
        two rows and three columns of titles."""
        clicks = {
            "a cell": [(4, 3)],
            "cells, over the title": [(2, 3), (1, 4), (5, 4)],
            "from the totals to a cell": [(8, 4), (3, 3)],
            "a row's title": [(4, 1)],
            "from a row's title": [(4, 1), (7, 3)],
            "a row's total": [(7, 5)],
            "a column's title": [(1, 4)],
            "a column's total": [(9, 3)],
            "everything": [(9, 5)],
            "an aggregation's title, which only clears": [(1, 2)],
            "the title, which does nothing": [(0, 3)],
        }
        w, orange = self.opened("kind", "y", "z", ["Count", "Mean"])
        sizes = set()
        for name, cells in clicks.items():
            for keys in (NO_KEY, CTRL, SHIFT):
                with self.subTest(click=name, keys=keys):
                    for widget in (w, orange):
                        mouse(widget.table_view, *cells, keys=keys)
                    assert w.table_view.get_selection() == orange.table_view.get_selection()
                    self.assert_same_filtered(w, orange)
                    out = self.outputs(w)[1]
                    sizes.add(0 if out is None else len(self.rows(out)))
        assert len(sizes) == 8 and {0, len(self.local)} & sizes == {0}
        w.table_view.selectAll()
        everything = self.outputs(w)[1]
        mouse(orange.table_view, (9, 5))
        self.assert_same(everything, self.outputs(orange)[1])

    def assert_same_filtered(self, w, orange):
        out, expected = self.outputs(w)[1], self.outputs(orange)[1]
        assert (out is None) == (expected is None)
        if expected is not None:
            self.assert_same(out, expected)

    def test_selection_of_numbers_and_of_one_column(self):
        """Rows that are numbers or times, and the same column for both: then a cell
        stands for the row's value, as in Orange."""
        for options in (("x", "kind", None), ("m", "y", None), ("kind", None, None)):
            with self.subTest(options=options):
                w, orange = self.opened(*options, ["Count"])
                for cells in ([(2, 2)], [(2, 3), (3, 2)], [(1, 3)], [(3, 1)]):
                    for widget in (w, orange):
                        mouse(widget.table_view, *cells)
                    self.assert_same_filtered(w, orange)

    def test_values_that_no_row_has(self):
        """Without the first category, Orange's widget filters by the wrong ones."""
        some = data_filter.Values([data_filter.FilterDiscrete("kind", ["b; c", "c;c;a"])])
        w, _ = self.run_widget(OWCloudPivotTable, some(self.cloud))
        self.options(w, "y", "kind", None, ["Count"])
        view = w.table_view
        for column, value in ((2, "b; c"), (3, "c;c;a")):
            assert view.model().item(1, column).text() == value
            mouse(view, (1, column))
            rows = self.rows(self.outputs(w)[1])
            assert {str(row["kind"]) for row in rows} == {value}
            total = view.model().item(view.model().rowCount() - 1, column).text()
            assert len(rows) == float(total)

    def test_reopened(self):
        """The same choices, table and selection, but not for other data."""
        w, _ = self.opened("kind", "y", "z", ["Mean", "Count"])
        mouse(w.table_view, (4, 3), (6, 4))
        expected = self.rows(self.outputs(w)[1])
        other, (pivot, filtered, grouped) = self.reopened(w, self.cloud)
        assert (other.row_feature, other.col_feature, other.val_feature) == (
            w.row_feature, w.col_feature, w.val_feature,
        )  # fmt: skip
        assert other.boxes["Mean"].isChecked() and not other.boxes["Sum"].isChecked()
        assert shown(other.table_view) == shown(w.table_view)
        assert other.table_view.get_selection() == w.table_view.get_selection() != set()
        np.testing.assert_array_equal(self.rows(filtered).ids.shape, expected.ids.shape)
        np.testing.assert_array_equal(self.rows(filtered).X, expected.X)
        assert pivot.ref.n_rows == 6 and grouped.ref.n_rows == 6
        part = data_filter.SameValue("y", 1)(self.cloud)
        self.send_signal(other.Inputs.data, part, widget=other)
        self.wait_until_finished(other)
        assert other.row_feature.name == "kind" and other.selection == ()
        assert self.outputs(other)[1] is None and self.outputs(other)[0] is not None

    def test_selection_after_other_aggregations(self):
        """The rows of the table are other ones then, so the selection is gone."""
        w, _ = self.opened("kind", "y", "z", ["Count"])
        mouse(w.table_view, (4, 2))
        selected = self.rows(self.outputs(w)[1])
        for name, kept in ((None, True), ("Mean", False)):
            self.send_signal(w.Inputs.data, None, widget=w)
            if name:
                w.boxes[name].click()
            self.send_signal(w.Inputs.data, self.cloud, widget=w)
            self.wait_until_finished(w, timeout=60000)
            assert bool(w.selection) == kept
            filtered = self.outputs(w)[1]
            assert (filtered is not None) == kept
            assert not kept or len(self.rows(filtered)) == len(selected)

    def test_apply(self):
        """Without "Apply automatically", changes wait for the button, and clicks on the
        table shown before do nothing meanwhile."""
        w, before = self.run_widget(OWCloudPivotTable, self.cloud, auto_commit=False)
        assert before[0] is not None
        mouse(w.table_view, (2, 2))
        assert w.selection and self.outputs(w)[1] is None
        w.commit.now()
        assert self.outputs(w)[1] is not None
        self.options(w, "kind", "y", None, ["Count"])
        mouse(w.table_view, (2, 2))
        assert w.selection == () and self.outputs(w)[0] is before[0]
        w.commit.now()
        self.wait_until_finished(w)
        assert self.outputs(w)[0].domain[0].name == "kind" and self.outputs(w)[1] is None

    def test_renamed(self):
        """Columns with the name of another one, with Orange's warning."""
        first = DiscreteVariable("Aggregate", values=("x", "(count)"))
        second = DiscreteVariable("(count)", values=("Aggregate", "Total"))
        self.local = Table.from_list(Domain([first, second]), [[0, 0], [1, 1], [1, 0]])
        self.cloud = self.upload(self.local)
        widgets = []
        for cls, data in ((OWCloudPivotTable, self.cloud), (OWPivot, self.local)):
            w, _ = self.run_widget(cls, data)
            self.options(w, "Aggregate", "(count)", None, ["Count"])
            assert w.Warning.renamed_vars.is_shown()
            widgets.append(w)
        w, orange = widgets
        assert shown(w.table_view) == shown(orange.table_view)
        assert str(w.Warning.renamed_vars).endswith("\nAggregate, (count)")
        for table, expected in zip(self.outputs(w), self.outputs(orange), strict=True):
            if expected is not None:
                self.assert_same(table, expected)

    def test_refused(self):
        """Too many values, no column for numbers, no columns and local data."""
        n = 100 * MAX_COLUMN_VALUES
        numbers = np.arange(n, dtype=float)
        values = [f"v{i}" for i in range(MAX_COLUMN_VALUES + 1)]
        domain = Domain(
            [ContinuousVariable("n"), DiscreteVariable("many", values=values)],
            DiscreteVariable("y", values=("no", "yes")),
        )
        X = np.column_stack([numbers, numbers % len(values), numbers % 2])
        local = Table.from_numpy(domain, X[:, :2], X[:, 2])
        cloud = self.upload(local)
        w, _ = self.run_widget(OWCloudPivotTable, cloud)
        orange, _ = self.run_widget(OWPivot, local)
        for widget in (w, orange):
            self.options(widget, "y", "many", None, ["Count"])
            assert widget.Warning.too_many_values.is_shown()
            assert self.outputs(widget) == [None] * 3 and not shown(widget.table_view)
        assert "'many' has 100 different values" in str(w.Warning.too_many_values)
        # The values that the data has count, not those that it could have.
        fewer = data_filter.Values([data_filter.FilterDiscrete("many", values[1:])])
        w, _ = self.run_widget(OWCloudPivotTable, fewer(cloud))
        self.options(w, "y", "many", None, ["Count"])
        assert not self.messages(w) and len(self.outputs(w)[0].domain) == 2 + MAX_COLUMN_VALUES
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.options(w, "n", "y", None, ["Count"])  # 2 * 9,900 cells
        assert not self.messages(w) and self.outputs(w)[2].ref.n_rows == 2 * n
        self.options(w, "n", "y", "n", ALL)
        assert f"{2 * n * 9:,} cells. At most {MAX_CELLS:,}" in str(w.Warning.too_many_values)
        for widget in (w, orange):
            self.options(widget, "n", None, None, ["Count"])
            assert widget.Warning.no_col_feature.is_shown()
            assert self.outputs(widget) == [None] * 3 and not shown(widget.table_view)
        self.options(w, "y", None, None, ["Count"])
        assert not self.messages(w) and self.outputs(w)[0] is not None
        texts = self.cloud.transform(Domain([], None, [self.cloud.domain["tags"]]))
        self.send_signal(w.Inputs.data, texts, widget=w)
        assert w.Warning.no_variables.is_shown() and self.outputs(w) == [None] * 3
        self.send_signal(w.Inputs.data, local, widget=w)
        assert w.Error.cloud_error.is_shown() and not w.Warning.active


# --------------------------------------------------------------------------
# The recipes, without a machine


def test_names():
    """Columns with the same names as others get numbers, as in Orange. Its widget cuts
    long names of categories off and mixes up those that are numbers."""
    long = "a category with a name of more than 32 characters"
    kind = DiscreteVariable("kind", values=("kind", "Aggregate", "Total"))
    names = DiscreteVariable("(count)", values=("1.0", "0.0", long))
    data = Table.from_list(Domain([kind, names]), [[i % 3, i % 3] for i in range(9)])
    step = PivotTable("kind", None, "(count)", ["Majority"])
    table = step(data)
    assert [var.name for var in table.domain.attributes] == [
        "kind (1)", "Aggregate (1)", "kind (2)", "Aggregate (2)", "Total", "Total (1)",
    ]  # fmt: skip
    assert [str(table[i, 2 + i]) for i in range(3)] == ["1.0", "0.0", long]
    pivot = WithoutTotals(1)(table)
    assert pivot.domain["Total"].values == (long,) and len(pivot) == 3
    grouped = GroupedData("(count)", "kind", ["kind", "(count)"], ["Count"])
    expected = Pivot(data, {Pivot.Count}, names, kind).group_table
    result = grouped(data)
    assert result.domain == grouped.domain(data.domain) == expected.domain
    assert result.domain[0].name == "(count) (1)"
    np.testing.assert_array_equal(result.X, expected.X)


def test_repeatable_without_changes():
    """The same rows and IDs each time, different ones in the two tables; the table
    itself stays as it is, and one without rows gives none."""
    data = small_table()
    before = data.copy()
    pivot = [
        ("preprocess", PivotTable("kind", "y", "x", ALL)),
        ("preprocess", WithoutTotals(9)),
    ]
    names = [var.name for var in data.domain.variables + data.domain.metas]
    grouped = [("preprocess", GroupedData("kind", "y", names, ALL))]
    ids = [data.ids]
    for steps in (pivot, grouped):
        first, second = (replay(data, steps) for _ in range(2))
        np.testing.assert_array_equal(first.X, second.X)
        np.testing.assert_array_equal(first.ids, second.ids)
        ids.append(first.ids)
    ids = np.concatenate(ids)
    assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(data.X, before.X)
    np.testing.assert_array_equal(data.metas.astype(str), before.metas.astype(str))
    assert not len(replay(data[:0], grouped))
    empty = replay(data[:0], pivot[:1])
    assert not len(empty) and len(empty.domain.attributes) == 1


def test_sparse_features_and_possible():
    iris = Table("iris")
    names = [var.name for var in iris.domain.variables]
    for step in (
        PivotTable("iris", None, "petal width", ALL),
        GroupedData("iris", None, names, ALL),
    ):
        np.testing.assert_array_equal(step(iris.to_sparse()).X, step(iris).X)
    text = StringVariable("t")
    assert [name for name in ALL if possible(name, text)] == ["Count", "Count defined"]
    assert [name for name in ALL if possible(name, None)] == ["Count"]
