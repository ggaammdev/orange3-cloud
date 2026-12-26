"""Cloud Correspondence Analysis: the coordinates, the map and what the widget says are those
of Orange's Correspondence Analysis on the same table, and the machine counts right."""

from itertools import pairwise
from unittest.mock import Mock, patch

import numpy as np
import pyqtgraph as pg
import pytest
import scipy.sparse as sp
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.filter import FilterContinuous, Values
from Orange.widgets.unsupervised.owcorrespondence import (
    OWCorrespondenceAnalysis,
    burt_table,
)
from Orange.widgets.utils.itemmodels import select_rows
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import CloudCancelled
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.tables import MAX_PAIR_VALUES, StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats import pair_counts
from orangecontrib.cloud.server.ops.stats.columns import StatsError
from orangecontrib.cloud.widgets import owcloudcorrespondenceanalysis
from orangecontrib.cloud.widgets.owcloudcorrespondenceanalysis import (
    OWCloudCorrespondenceAnalysis,
    count_values,
)


def column(name, n_values):
    return DiscreteVariable(name, values=tuple(f"{name}{i}" for i in range(n_values)))


def table(n_rows=300, seed=0):
    """Categorical columns that depend on each other, all but one with missing values, one
    of them the target, and one with a single value; and a numeric column between them."""
    rng = np.random.default_rng(seed)
    a = rng.choice(3, n_rows, p=[0.5, 0.3, 0.2]).astype(float)
    b = np.where(rng.random(n_rows) < 0.6, a, rng.integers(0, 4, n_rows))
    c = np.where(rng.random(n_rows) < 0.5, 4 - b, rng.integers(0, 5, n_rows))
    y = np.where(rng.random(n_rows) < 0.7, a > 0, rng.integers(0, 2, n_rows)).astype(float)
    for values, share in ((b, 0.1), (c, 0.3), (y, 0.05)):
        values[rng.random(n_rows) < share] = np.nan
    columns = [column("a", 3), ContinuousVariable("x"), column("b", 4), column("one", 1)]
    domain = Domain([*columns, column("c", 5)], column("y", 2))
    return Table.from_numpy(
        domain, np.column_stack([a, rng.normal(size=n_rows), b, np.zeros(n_rows), c]), y
    )


def points(w):
    """The places of the points on a widget's map, and of the names, in order."""
    items = w.plot.getPlotItem().items
    places = [np.column_stack(i.getData()) for i in items if isinstance(i, pg.ScatterPlotItem)]
    names = [
        (i.toPlainText(), i.pos().x(), i.pos().y()) for i in items if isinstance(i, pg.TextItem)
    ]
    return np.vstack(places) if places else np.zeros((0, 2)), names


def colors(w):
    """The points' colours and their outlines'."""
    items = [i for i in w.plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem)]
    spots = [spot for item in items for spot in item.points()]
    return [(spot.brush().color().rgba(), spot.pen().color().rgba()) for spot in spots]


def labels(w):
    return [w.plot.getAxis(side).labelText for side in ("bottom", "left")]


class TestCloudCorrespondenceAnalysis(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def select(self, w, *names):
        """Choose these columns in a widget's list."""
        w.varview.selectionModel().clearSelection()
        select_rows(w.varview, [i for i, var in enumerate(w.varlist) if var.name in names])
        self.finish(w)

    def finish(self, w):
        self.wait_until_finished(w, timeout=60000)
        self.process_events()  # Orange's widget computes in an event

    def axis(self, w, name, axis):
        """Choose an axis."""
        combo = getattr(w.controls, name)
        combo.setCurrentIndex(axis)
        combo.activated.emit(axis)

    def orange(self):
        orange = self.create_widget(OWCorrespondenceAnalysis)
        self.send_signal(orange.Inputs.data, self.local, widget=orange)
        self.finish(orange)
        return orange

    def assert_same(self, w, orange):
        (found,), (expected,) = self.outputs(w), self.outputs(orange)
        assert found.domain == expected.domain
        assert found.metas.tolist() == expected.metas.tolist()
        np.testing.assert_allclose(found.X, expected.X, rtol=0, atol=1e-12)
        assert w.infotext.text() == orange.infotext.text()
        assert labels(w) == labels(orange)
        assert w.axis_x_cb.count() == orange.axis_x_cb.count()
        (places, names), (their_places, their_names) = points(w), points(orange)
        np.testing.assert_allclose(places, their_places, rtol=0, atol=1e-12)
        assert [name for name, *_ in names] == [name for name, *_ in their_names]
        assert colors(w) == colors(orange)
        np.testing.assert_allclose(
            [place for _, *place in names], [place for _, *place in their_names], atol=1e-12
        )
        for ours, theirs in zip(w.plot.viewRange(), orange.plot.viewRange(), strict=True):
            np.testing.assert_allclose(ours, theirs, atol=0.02)  # and some pixels

    def test_same_as_orange(self):
        w, (first,) = self.run_widget(OWCloudCorrespondenceAnalysis, self.cloud)
        orange = self.orange()
        assert first.name == "Coordinates" and len(first) == 7  # of a and b
        self.assert_same(w, orange)
        for names in ("bcy", "abcy", "c", "cy", "a", "ac"):
            self.select(w, *names)
            self.select(orange, *names)
            assert not self.messages(w) and not w.Information.active
            self.assert_same(w, orange)
            for widget in (w, orange):
                self.axis(widget, "component_x", 1)
                self.axis(widget, "component_y", 0)
            assert (w.component_x, w.component_y) == (1, 0)
            self.assert_same(w, orange)

    def test_asks_only_for_new_columns(self):
        w, _ = self.run_widget(OWCloudCorrespondenceAnalysis, self.cloud)
        asked = []
        stats = CloudClient.stats

        def ask(client, table_id, request):
            asked.append((request.columns, request.other_columns))
            return stats(client, table_id, request)

        with patch.object(CloudClient, "stats", ask):
            self.axis(w, "component_x", 1)
            self.select(w, "a", "b", "c")  # first none is selected, then all at once
            assert asked == [([4], [4, 0, 2])]
            three = self.outputs(w)[0]
            self.select(w, "c", "a")
            self.select(w, "a", "b", "c")
            assert len(asked) == 1
            np.testing.assert_array_equal(self.outputs(w)[0].X, three.X)
            # Many rows and columns: a few columns at a time.
            w.counts = None
            with patch.object(owcloudcorrespondenceanalysis, "COUNTED_AT_ONCE", 300 * 3 * 2):
                w.refresh()
                self.finish(w)
            assert asked[1:] == [([0, 2], [0, 2, 4]), ([4], [4])]
            np.testing.assert_array_equal(self.outputs(w)[0].X, three.X)
            # Cancelled in between.
            task = Mock(client=self.client)
            task.resolve = lambda data: resolve(data, self.client, self.machine_id)
            task.is_cancelled.side_effect = [False, True]
            with (
                patch.object(owcloudcorrespondenceanalysis, "COUNTED_AT_ONCE", 300 * 3 * 2),
                pytest.raises(CloudCancelled),
            ):
                count_values(task, self.cloud, [0, 2, 4], None)
            assert len(asked) == 4

    def test_values_without_rows(self):
        """They have no place, and the others the one that they have without them."""
        domain, X = self.local.domain, self.local.X.copy()
        X[X[:, 4] == 2, 4] = np.nan  # c2
        X[X[:, 2] == 3, 4] = np.nan  # no row has b3 and a value of c
        data = Table.from_numpy(domain, X, self.local.Y)
        without = DiscreteVariable("c", values=("c0", "c1", "c3", "c4"))
        X = X.copy()
        X[X[:, 4] > 2, 4] -= 1
        columns = [*domain.attributes[:4], without]
        self.local = Table.from_numpy(Domain(columns, domain.class_var), X, self.local.Y)
        orange = self.orange()
        w, _ = self.run_widget(OWCloudCorrespondenceAnalysis, self.upload(data))
        self.select(w, "a", "b", "c")
        self.select(orange, "a", "b", "c")
        (found,), (expected,) = self.outputs(w), self.outputs(orange)
        assert np.isnan(found.X[9]).all() and found.metas[9].tolist() == ["c", "c2"]
        found = found[[i for i in range(len(found)) if i != 9]]
        assert found.metas.tolist() == expected.metas.tolist()
        np.testing.assert_allclose(np.abs(found.X), np.abs(expected.X), atol=1e-12)
        assert len(points(w)[0]) == 11
        assert str(w.Information.no_place).endswith("has them: c = c2.")
        self.select(w, "b", "c")
        assert str(w.Information.no_place).endswith("has them: b = b3, c = c2.")
        found = self.outputs(w)[0]
        assert np.flatnonzero(np.isnan(found.X).any(axis=1)).tolist() == [3, 6]
        assert found.X.shape == (9, 3) and "c2" not in [name for name, *_ in points(w)[1]]

    def test_axes_that_are_gone(self):
        """The first two show again, where Orange can show one axis twice."""
        w, _ = self.run_widget(OWCloudCorrespondenceAnalysis, self.cloud)
        self.select(w, "a", "b", "c")
        self.axis(w, "component_x", 5)
        assert labels(w)[0].startswith("Component 6 (")
        self.select(w, "c", "y")
        assert (w.component_x, w.component_y) == (0, 1)
        assert [combo.currentText() for combo in (w.axis_x_cb, w.axis_y_cb)] == ["1", "2"]
        self.axis(w, "component_x", 1)
        self.send_signal(w.Inputs.data, self.cloud, widget=w)  # new data
        self.finish(w)
        assert (w.component_x, w.component_y) == (0, 1) and labels(w)[0].startswith("Component 1 (")

    def test_nothing_to_explain(self):
        """Orange gives one side of a column with one value the place 1, and 100%."""
        w, _ = self.run_widget(OWCloudCorrespondenceAnalysis, self.cloud)
        for names in (["one"], ["one", "c"], ["b", "one"]):
            self.select(w, *names)
            assert self.outputs(w)[0].X.any() == False and not self.messages(w)  # noqa: E712
            assert w.infotext.text() == "Axis 1: 0.00\nAxis 2: 0.00"
            assert (w.component_x, w.component_y) == (0, 0)

    def test_messages(self):
        w = self.create_widget(OWCloudCorrespondenceAnalysis)

        def message(data):
            self.send_signal(w.Inputs.data, data, widget=w)
            self.finish(w)
            assert self.outputs(w) == [None] and not points(w)[1] and labels(w) == ["", ""]
            return " ".join(self.messages(w))

        assert "Cloud Upload" in message(self.local)
        numbers = self.cloud.transform(Domain([self.cloud.domain["x"]]))
        assert message(numbers) == "No categorical data"
        none = Values([FilterContinuous("x", FilterContinuous.Greater, 1e9)])(self.cloud)
        assert "No row has values to compare" in message(none)
        never_both = self.local.copy()
        with never_both.unlocked():
            never_both.X[::2, 0] = never_both.X[1::2, 2] = np.nan
        assert "No row has values to compare" in message(self.upload(never_both))
        many = Domain([column("p", MAX_PAIR_VALUES - 1), column("q", 2)])
        many = self.upload(Table.from_numpy(many, np.zeros((5, 2))))
        assert "have 2,001 values, and at most 2,000 can be analyzed" in message(many)
        self.select(w, "p")
        assert not self.messages(w) and len(self.outputs(w)[0]) == MAX_PAIR_VALUES - 1
        assert "and 1,993 more" in str(w.Information.no_place)
        self.select(w)
        assert self.outputs(w) == [None] and not self.messages(w)

    def test_workflow(self):
        """The chosen columns are saved, and the output waits for "Send" if the user wants."""
        w, (first,) = self.run_widget(OWCloudCorrespondenceAnalysis, self.cloud, auto_commit=False)
        self.select(w, "b", "c", "y")
        assert len(first) == 7 and self.outputs(w)[0] is first
        w.commit.now()
        chosen = self.outputs(w)[0]
        assert len(chosen) == 11
        w.send_report()
        again, (coordinates,) = self.reopened(w, self.cloud)
        np.testing.assert_array_equal(coordinates.X, chosen.X)
        assert [i.row() for i in again.varview.selectionModel().selectedRows()] == [1, 3, 4]
        self.send_signal(w.Inputs.data, None, widget=w)
        assert self.outputs(w) == [None] and not w.varlist and not points(w)[1]


# --------------------------------------------------------------------------
# The machine's counts


def test_counts():
    """Those of Orange's Burt table, for columns with few and with many values, in several
    parts of the rows, also of a sparse table."""
    rng = np.random.default_rng(0)
    sizes = [3, 4, 1, 40, 2, 2, 5, 300, 6, 2, 2, 2]
    X = np.column_stack([rng.integers(0, n, 500) for n in sizes]).astype(float)
    X[rng.random(X.shape) < 0.2] = np.nan
    domain = Domain([column(f"v{i}", n) for i, n in enumerate(sizes)])
    data = Table.from_numpy(domain, X)
    expected = burt_table(data, domain.attributes)[1]
    with patch.object(pair_counts, "ROWS_AT_ONCE", 120):
        for rows in (data, Table.from_numpy(domain, sp.csr_matrix(X))):
            counts = pair_counts.pair_counts(rows, domain.attributes, domain.attributes)
            np.testing.assert_array_equal(counts, expected)
        some, others = domain.attributes[2:4], domain.attributes[3:9]
        counts = pair_counts.pair_counts(data, some, others)
    starts = np.cumsum([0, *sizes])
    np.testing.assert_array_equal(counts, expected[starts[2] : starts[4], starts[3] : starts[9]])
    groups = pair_counts._groups(domain.attributes)
    assert len(groups) == 5 and all(a.columns.stop == b.columns.start for a, b in pairwise(groups))


def test_refused_counts():
    data = table(20)
    many = Table.from_numpy(Domain([column("p", MAX_PAIR_VALUES + 1)]), np.zeros((3, 1)))
    for rows, columns, others, message in (
        (data, [1], [], "'x' isn't categorical"),
        (data, [0], [1], "'x' isn't categorical"),
        (data, [], [], "at least one column"),
        (many, [0], [], "have 2,001 values"),
    ):
        request = StatsRequest(kind=StatsKind.PAIR_COUNTS, columns=columns, other_columns=others)
        with pytest.raises(StatsError, match=message):
            pair_counts.pair_counts_stats(rows, request)
