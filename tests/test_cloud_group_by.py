"""Cloud Group By gives what Orange's Group by gives on the full table: every
aggregation on every kind of column that can have it, also for missing values, text,
times and infinity, with the same choices in the window. And where it gives a result
and Orange's widget a wrong one or an error, and how much memory it asks for."""

import numpy as np
import pytest
from AnyQt.QtCore import QItemSelectionModel
from Orange.data import ContinuousVariable, Domain, StringVariable, Table, TimeVariable
from Orange.widgets.data import owgroupby
from Orange.widgets.data.owgroupby import OWGroupBy
from step_widgets import TransformTest, small_table
from test_orange_copies import FOLLOWS, orange_version

from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.recipes.group_by import (
    AGGREGATIONS,
    GroupBy,
    default_aggregations,
)
from orangecontrib.cloud.server.ops.derive import check_fit_memory, replay
from orangecontrib.cloud.server.worker import OperationError
from orangecontrib.cloud.widgets.owcloudgroupby import OWCloudGroupBy
from orangecontrib.cloud.widgets.rows_view import MAX_SHOWN, RowsModel


def possible(var):
    """The aggregations that a column can have."""
    return [name for name, aggregation in AGGREGATIONS.items() if type(var) in aggregation.types]


def test_oranges_aggregations():
    """The same ones, for the same columns, with results of the same kinds."""
    assert list(AGGREGATIONS) == list(owgroupby.AGGREGATIONS)
    for ours, orange in zip(AGGREGATIONS.values(), owgroupby.AGGREGATIONS.values(), strict=True):
        assert (ours.types, ours.result) == (orange.types, orange.result_type)
    for kind, names in owgroupby.DEFAULT_AGGREGATIONS.items():
        assert default_aggregations(kind("x")) == list(names)


class TestCloudGroupBy(TransformTest):
    __test__ = True

    def assert_same(self, cloud, local):
        """To the last digit, and with the same dates or times. Orange 3.39 cuts spans
        and deviations of times off to microseconds."""
        got = self.rows(cloud)
        if orange_version() >= FOLLOWS:
            super().assert_same(cloud, local)
        else:
            assert got.domain == local.domain
            np.testing.assert_allclose(got.X, local.X, rtol=1e-12, atol=1e-6)
            np.testing.assert_array_equal(got.metas.astype(str), local.metas.astype(str))
        for var in local.domain.variables + local.domain.metas:
            if var.is_time:
                times = got.domain[var.name]
                assert (times.have_date, times.have_time) == (var.have_date, var.have_time)

    def configured(self, by, aggregations):
        def configure(w):
            w.gb_attrs = [w.data.domain[name] for name in by]
            kind = list if isinstance(w, OWCloudGroupBy) else set
            w.aggregations = {
                var: kind(aggregations(var))
                for var in w.data.domain.variables + w.data.domain.metas
            }
            w.result = owgroupby.Result()  # Orange's widget keeps the groups

        return configure

    def test_same_as_orange(self):
        """All aggregations of all columns. Orange can't compute the span of times
        for a group in which all of them are missing."""

        def without_span(var):
            return [name for name in possible(var) if not (var.is_time and name == "Span")]

        cases = [(by, without_span) for by in (["y", "day"], ["x"], ["tags", "m"], ["z", "name"])]
        cases += [(["kind"], possible), (["end"], default_aggregations), (["y"], lambda var: [])]
        for by, aggregations in cases:
            with self.subTest(by=by):
                w, _ = self.both(OWCloudGroupBy, OWGroupBy, self.configured(by, aggregations))
                assert not self.messages(w)
                assert [var.name for var in w.output.domain.metas[-len(by) :]] == by
        assert len(self.rows(w.output)) == 2 and not w.output.domain.attributes

    def test_first_result(self):
        """Orange's first choices: the target, and an aggregation of each column."""
        w, orange = self.both(OWCloudGroupBy, OWGroupBy)
        assert w.gb_attrs == orange.gb_attrs == [self.local.domain["y"]]
        assert w.aggregations == {var: list(a) for var, a in orange.aggregations.items()}
        assert not any(box.isEnabled() for box in w.boxes.values())  # no column selected

    def test_boxes(self):
        """The aggregations of one or several columns are changed as in Orange's
        window, box by box."""
        w, _ = self.run_widget(OWCloudGroupBy, self.cloud, auto_commit=False)
        orange, _ = self.run_widget(OWGroupBy, self.local, auto_commit=False)
        views = w.columns_view, orange.agg_table_view
        flags = QItemSelectionModel.SelectionFlag
        rng, seen = np.random.default_rng(0), set()
        for _ in range(40):
            rows = rng.choice(len(w.aggregations), rng.integers(1, 5), replace=False)
            for view in views:
                view.clearSelection()
                for row in rows:
                    index = view.model().index(int(row), 0)
                    view.selectionModel().select(index, flags.Select | flags.Rows)
            for name in rng.choice(list(AGGREGATIONS), 6):
                for boxes in (w.boxes, orange.agg_checkboxes):
                    boxes[name].click()
                for name, box in w.boxes.items():
                    expected = orange.agg_checkboxes[name]
                    assert box.isEnabled() == expected.isEnabled()
                    assert box.checkState() == expected.checkState()
                    seen.add(box.checkState())
            assert {var: set(names) for var, names in w.aggregations.items()} == orange.aggregations
            texts, expected = ([[v.model().index(r, c).data() for c in (0, 1)]
                                for r in range(v.model().rowCount())] for v in views)  # fmt: skip
            assert texts == expected
        assert len(seen) == 3
        w.commit.now()
        self.wait_until_finished(w)
        orange.commit.now()
        self.wait_until_finished(orange)
        assert w.output.domain == self.outputs(orange)[0].domain

    def test_reopened(self):
        """The same choices and result again; new columns get their first aggregation."""
        w, _ = self.run_widget(OWCloudGroupBy, self.cloud)
        self.configured(["y", "tags"], lambda var: ["Mode", "Count"] if var.is_discrete else [])(w)
        w.commit.now()
        self.wait_until_finished(w)
        names = [var.name for var in w.output.domain.variables + w.output.domain.metas]
        assert names == ["kind - Mode", "kind - Count", "y - Mode", "y - Count", "y", "tags"]
        other, (out,) = self.reopened(w, self.cloud)
        assert other.gb_attrs == w.gb_attrs and other.aggregations == w.aggregations
        assert out.domain == w.output.domain
        assert other.columns_model.item(4, 1).text() == "Mode, Count"
        domain = self.cloud.domain
        part = self.cloud.transform(Domain([domain["kind"], domain["z"]], domain["y"]))
        self.send_signal(other.Inputs.data, None, widget=other)
        assert other.output is None and not other.aggregations
        self.send_signal(other.Inputs.data, part, widget=other)
        self.wait_until_finished(other)
        assert [var.name for var in other.output.domain.metas] == ["y"], self.messages(other)


def numbers_table(n_rows=300):
    """Whole numbers, and others in a column that shows no decimals, as after
    their missing values were replaced by the mean."""
    rng = np.random.default_rng(0)
    columns = [rng.integers(0, 5, n_rows), rng.integers(-9, 9, n_rows), rng.normal(size=n_rows)]
    names = ("key", "whole", "imputed")
    domain = Domain([ContinuousVariable(name, number_of_decimals=0) for name in names])
    return Table.from_numpy(domain, np.column_stack(columns).astype(float))


def test_whole_numbers():
    """As Orange's: texts without decimals. But Orange cuts the others off."""
    data = numbers_table()
    names = possible(data.domain["whole"])
    result = GroupBy(["key"], {"whole": names, "imputed": ["Max. value", "Sum"]})(data)
    functions = [
        (name, a.function, a.result_type)
        for name, a in owgroupby.AGGREGATIONS.items()
        if name in names
    ]
    expected = data.groupby([data.domain["key"]]).aggregate({data.domain["whole"]: functions})
    n_columns = len(expected.domain.attributes)
    assert result.domain.attributes[:n_columns] == expected.domain.attributes
    np.testing.assert_array_equal(result.X[:, :n_columns], expected.X)
    np.testing.assert_array_equal(result.metas, expected.metas)
    assert set(result.metas[0, 0].split()) <= {str(i) for i in range(-9, 9)}
    first = data.X[data.X[:, 0] == 0, 2]
    np.testing.assert_allclose(result.X[0, n_columns:], [first.max(), first.sum()])


def test_better_than_orange():
    """What Orange's widget can't do: the span of times when a group has none,
    sparse features, and a group column with a new column's name."""
    data = small_table()
    all_missing = data[np.isnan(data.get_column("day"))]
    for table in (data, all_missing):
        spans = GroupBy(["day", "name"], {"day": ["Span"]})(table).X
        assert not np.any(spans)  # none, or the group's only day
    (spans,) = GroupBy(["y"], {"day": ["Span"]})(all_missing).X.T
    assert np.isnan(spans).all()

    dense = Table("iris")
    step = GroupBy(["iris"], {var.name: possible(var) for var in dense.domain.variables})
    np.testing.assert_array_equal(step(dense.to_sparse()).X, step(dense).X)

    again = GroupBy(["x - Mean"], {"x": ["Mean"]})
    domain = Domain([ContinuousVariable("x"), ContinuousVariable("x - Mean")])
    result = again(Table.from_numpy(domain, np.array([[1.0, 5.0], [3.0, 5.0]])))
    assert [var.name for var in result.domain.attributes] == ["x - Mean (1)"]
    assert result.X == [[2]] and result.metas == [[5]]


def test_repeatable_without_changes():
    """The result has the same rows and IDs each time, also of today's times, which
    Orange gives without their date. The table stays as it is, and an empty one
    goes through."""
    data = small_table()
    before = data.copy()
    step = GroupBy(["kind", "day"], {v.name: possible(v) for v in data.domain.variables})
    first, second = (replay(data, [("preprocess", step)]) for _ in range(2))
    np.testing.assert_array_equal(first.X, second.X)
    np.testing.assert_array_equal(first.ids, second.ids)
    assert set(first.ids) <= set(data.ids) and len(set(first.ids)) == len(first)
    np.testing.assert_array_equal(data.X, before.X)
    np.testing.assert_array_equal(data.metas.astype(str), before.metas.astype(str))
    empty = replay(data[:0], [("preprocess", step)])
    assert not len(empty) and empty.domain == first.domain

    import time

    now = float(int(time.time()))
    times = Table.from_numpy(Domain([TimeVariable("t", have_date=1, have_time=1)]), [[now], [now]])
    (row,) = GroupBy(["t"], {"t": ["Mean"]})(times)
    assert row[0] == now and row.domain[0].have_date


def test_long_texts_need_memory():
    """A text that many rows share is in "Concatenate" once for each of them. Cloud
    Data Table shows only the beginning of such texts."""
    text = "word " * 20_000
    domain = Domain([ContinuousVariable("x")], None, [StringVariable("t")])
    data = Table.from_numpy(domain, np.zeros((5_000, 1)), None, np.full((5_000, 1), text, object))
    assert array_bytes(data) < 10**6
    check_fit_memory(data, GroupBy(["x"], {"t": ["First value", "Count"]}), 10**7)
    with pytest.raises(OperationError, match=r"1 rows and 2 columns, with 0\.5 GB of texts\. Fit"):
        check_fit_memory(data, GroupBy(["x"], {"t": ["Concatenate"]}), 10**8)
    model = RowsModel()
    model.set_page(data[:1])
    assert model.index(0, 0).data() == f"{text[:MAX_SHOWN]}…"
