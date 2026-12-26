"""Cloud Correlations: the numbers, the list and the outputs are those of Orange's
Correlations on the same table, and the machine's numbers are right for every way that it
finds them.
"""

import warnings
from functools import partial
from itertools import combinations, product
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import Qt
from Orange.data import ContinuousVariable, Domain, Table, TimeVariable
from Orange.preprocess import SklImpute
from Orange.statistics.util import FDR
from Orange.widgets import gui
from Orange.widgets.data.owcorrelations import CorrelationRank, OWCorrelations
from Orange.widgets.widget import AttributeList
from scipy.stats import pearsonr, spearmanr
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import CorrelationsParams
from orangecontrib.cloud.server.ops import correlations
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets.owcloudcorrelations import METHODS, OWCloudCorrelations
from orangecontrib.cloud.widgets.owcloudscatterplot import OWCloudScatterPlot

DISPLAY = Qt.ItemDataRole.DisplayRole


def table(n_rows=300):
    """Columns that depend on each other, with missing values, equal ones and times, two
    that never have a value in the same row, a constant one and one in the metas."""
    data = small_table(n_rows, infinity=2.0)
    rng = np.random.default_rng(1)
    x, m = data.X[:, 0], data.metas[:, 1].astype(float)
    a = rng.normal(size=n_rows) + np.nan_to_num(x)
    b = np.round(np.exp(3 * a + rng.normal(size=n_rows)), 1)
    seen = np.where(np.arange(n_rows) % 2, -a, np.nan)
    unseen = np.where(np.arange(n_rows) % 2, np.nan, a)
    a[rng.random(n_rows) < 0.1] = np.nan
    names = ["x", "day", "a", "B", "seen", "unseen", "same"]
    columns = [TimeVariable(n) if n == "day" else ContinuousVariable(n) for n in names]
    X = np.column_stack([x, data.X[:, 2], a, b, seen, unseen, np.full(n_rows, 7.0)])
    domain = Domain(
        [*columns, data.domain["kind"]], ContinuousVariable("target"), data.domain.metas
    )
    target = np.nan_to_num(m) + rng.integers(0, 3, n_rows)
    return Table.from_numpy(domain, np.column_stack([X, data.X[:, 4]]), target, data.metas)


def by_pair(found):
    """The rows of a Correlations output, by their pairs of names."""
    return {tuple(names): row for names, row in zip(found.metas.tolist(), found.X, strict=True)}


class TestCloudCorrelations(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def pair(self, **settings):
        """The Cloud widget and Orange's after they got the same table."""
        w, _ = self.run_widget(OWCloudCorrelations, self.cloud, **settings)
        assert not w.Error.active, self.messages(w)
        orange = self.create_widget(OWCorrelations, stored_settings=settings)
        self.send_signal(orange.Inputs.data, self.local, widget=orange)
        self.wait_until_finished(orange, timeout=60000)
        return w, orange

    def assert_same(self, w, orange):
        """The same list and outputs. Orange gives no corrected p-value at all if one of the
        pairs has no correlation."""
        data, features, found = self.outputs(w)
        expected = self.outputs(orange)
        assert data is self.cloud
        assert found.name == expected[2].name and found.domain == expected[2].domain
        found, theirs = by_pair(found), by_pair(expected[2])
        assert found.keys() == theirs.keys()
        rows, others = (np.array([t[pair] for pair in found]) for t in (found, theirs))
        # Older Orange sends the numbers as its list shows them, with three digits.
        digits = 1e-12 if hasattr(CorrelationRank, "CorrRole") else 5.001e-4
        np.testing.assert_allclose(rows[:, 0], others[:, 0], rtol=0, atol=digits)
        np.testing.assert_allclose(rows[:, 1], others[:, 1], atol=1e-12)
        p = rows[:, 1]
        np.testing.assert_allclose(rows[~np.isnan(p), 2], FDR(p[~np.isnan(p)]))
        if not np.isnan(p).any():
            np.testing.assert_allclose(rows[:, 2], others[:, 2], atol=1e-12)
        strength = np.nan_to_num(np.abs(rows[:, 0]), nan=-1)
        assert (np.diff(strength) <= 0).all()
        model, its = w.pairs_model, orange.vizrank.rank_table.model()
        assert model.rowCount() == its.rowCount() == len(found)
        roles = [DISPLAY, gui.TableBarItem.BarRole, gui.TableBarItem.BarColorRole]

        def shown(model):
            cells = (
                [model.index(row, column).data(DISPLAY) for column in (1, 2, 3)]
                + [model.index(row, 0).data(role) for role in roles]
                for row in range(model.rowCount())
            )
            return {(first, second): cell for first, colon, second, *cell in cells if colon == ":"}

        for pair, (text, bar, color) in shown(its).items():
            got = shown(model)[pair]
            assert got[0] == text
            if text != "N/A":
                assert got[1] == pytest.approx(bar) and got[2] == color
        assert features == expected[1]

    def test_same_as_orange(self):
        # Older Orange has no such option: it always imputes.
        ways = (True, False) if hasattr(OWCorrelations, "impute_missing") else (True,)
        for method in (0, 1):
            for impute in ways:
                w, orange = self.pair(correlation_type=method, impute_missing=impute)
                assert w.feature.name == orange.feature.name == "target"
                assert str(w.Information.removed_cons_feat).endswith("removed: same.")
                assert len(self.outputs(w)[2]) == 7
                self.assert_same(w, orange)
                for widget in (w, orange):
                    widget.controls.feature.setCurrentIndex(0)
                    widget.controls.feature.activated.emit(0)
                    self.wait_until_finished(widget, timeout=60000)
                assert w.feature is None and len(self.outputs(w)[2]) == 28
                assert w.Information.undefined.is_shown() == (not impute)
                self.assert_same(w, orange)

    def test_list(self):
        """Choosing a pair, the filter, and what a workflow saves."""
        w, (_, features, found) = self.run_widget(OWCloudCorrelations, self.cloud)
        assert [var.name for var in features] == found.metas[0].tolist()
        w.table.selectRow(3)
        chosen = self.get_output(w.Outputs.features, widget=w)
        assert [var.name for var in chosen] == found.metas[3].tolist()
        assert all(var is self.cloud.domain[var.name] for var in chosen)
        w.filter.setText("SEEN")
        model = w.pairs_model
        assert {model.index(row, 1).data(DISPLAY) for row in range(model.rowCount())} == {
            "seen", "target",
        }  # fmt: skip
        assert self.get_output(w.Outputs.features, widget=w) == chosen
        w.filter.setText("")
        assert [i.row() for i in w.table.selectionModel().selectedRows()] == [3]
        again, outputs = self.reopened(w, self.cloud)
        assert outputs[1] == chosen and again.feature.name == "target"
        assert [i.row() for i in again.table.selectionModel().selectedRows()] == [3]
        w.send_report()
        assert self.outputs(w)[2] is found
        self.send_signal(w.Inputs.data, None, widget=w)
        assert self.outputs(w) == [None] * 3 and model.rowCount() == 0

    def test_pair_of_other_correlations(self):
        """The chosen pair is one of the correlations, also if the filter hides them all."""
        w, (_, features, _) = self.run_widget(OWCloudCorrelations, self.cloud)
        other = next(name for name in "xaB" if self.cloud.domain[name] not in features)
        w.filter.setText("no such name")
        assert self.outputs(w)[1] == features  # only hidden
        combo = w.controls.feature
        combo.setCurrentIndex(combo.findText(other))
        combo.activated.emit(combo.currentIndex())
        self.wait_until_finished(w, timeout=60000)
        assert self.outputs(w)[1] is None
        w.filter.setText("")
        assert other in [var.name for var in self.outputs(w)[1]]
        assert len(w.table.selectionModel().selectedRows()) == 1

    def test_pair_in_cloud_scatter_plot(self):
        w, (_, features, _) = self.run_widget(OWCloudCorrelations, self.cloud)
        plot, _ = self.run_widget(OWCloudScatterPlot, self.cloud, {"features": features})
        assert [plot.attr_x, plot.attr_y] == features and not plot.attr_box.isEnabled()
        assert plot.points is not None
        other = AttributeList([ContinuousVariable("other")])
        self.send_signal(plot.Inputs.features, other, widget=plot)
        assert plot.Warning.no_input_features.is_shown() and plot.attr_box.isEnabled()

    def test_messages(self):
        w = self.create_widget(OWCloudCorrelations)
        domain = self.local.domain

        def message(data):
            self.send_signal(w.Inputs.data, data, widget=w)
            self.wait_until_finished(w, timeout=60000)
            if w.Error.active:
                assert self.outputs(w)[1:] == [None] * 2 and not w.pairs_model.rowCount()
            return " ".join(self.messages(w))

        def columns(*names):
            return self.cloud.transform(Domain([domain[name] for name in names]))

        assert "Cloud Upload" in message(self.local)
        needed = "At least two numeric features are needed."
        assert message(columns("a", "kind")) == message(columns("a", "same")) == needed
        assert message(self.upload(self.local[:1])) == "At least two instances are needed."
        assert not message(columns("a", "B", "x"))
        w.feature_model.set_domain(self.cloud.domain)
        w.set_data(self.cloud)
        w.feature = self.cloud.domain["same"]
        w.refresh()
        self.wait_until_finished(w, timeout=60000)
        assert "'same' has the same number in each row" in "".join(self.messages(w))

    def test_too_many_pairs(self):
        """The strongest are listed, with the numbers that they have among all pairs."""
        w, _ = self.run_widget(OWCloudCorrelations, self.cloud, impute_missing=False)
        w.controls.feature.setCurrentIndex(0)
        w.controls.feature.activated.emit(0)
        self.wait_until_finished(w, timeout=60000)
        found = by_pair(self.outputs(w)[2])
        assert not w.Information.strongest.is_shown()
        few = partial(CorrelationsParams, limit=5)
        with patch("orangecontrib.cloud.widgets.owcloudcorrelations.CorrelationsParams", few):
            w.refresh()
            self.wait_until_finished(w, timeout=60000)
        strongest = by_pair(self.outputs(w)[2])
        assert list(strongest) == list(found)[:5]
        for pair, row in strongest.items():
            np.testing.assert_array_equal(row, found[pair])
        assert "5 strongest of 28 correlations" in str(w.Information.strongest)
        assert w.Information.strongest.is_shown()


# --------------------------------------------------------------------------
# The machine's numbers


def expected(X, method, impute):
    """SciPy's correlations and p-values of each two columns, and the rows with both."""
    if impute:
        X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    function = pearsonr if method == "pearson" else spearmanr
    found = {}
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, j in combinations(range(X.shape[1]), 2):
            both = ~np.isnan(X[:, [i, j]]).any(axis=1)
            pair = X[both][:, [i, j]].T
            found[i, j] = tuple(function(*pair)) if both.sum() > 1 else (np.nan, np.nan)
    return found


def find(data, params):
    """What a job finds, without a job."""
    return correlations.find_correlations(data, params, 4, lambda *_: lambda *_: None)


def assert_right(X, data=None, p_digits=1e-9):
    """The job's numbers for all pairs and for those with the first column."""
    data = Table.from_numpy(None, X.copy()) if data is None else data
    for method, impute in product(METHODS, (True, False)):
        right = expected(X, method, impute)
        for feature in (None, 0):
            params = CorrelationsParams(method=method, impute=impute, feature=feature)
            found = find(data, params)
            pairs = [tuple(sorted(pair)) for pair in zip(found.first, found.second, strict=True)]
            assert sorted(pairs) == [pair for pair in right if feature in (None, *pair)]
            r, p = np.array([right[pair] for pair in pairs]).T
            np.testing.assert_allclose(found.correlation, r, atol=1e-12)
            np.testing.assert_allclose(found.p_value, p, atol=p_digits)
            assert found.n_undefined == np.isnan(r).sum()
            if len(X) == 2:  # to the last bit: the order of the pairs depends on it
                assert set(np.abs(found.correlation)) == {1.0}


def numbers(n_rows, seed=0):
    """Columns that depend on each other: normal, with equal values, a time, and very large
    and small ones."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 6)) @ rng.normal(size=(6, 6))
    X[:, 1] = np.round(X[:, 1])
    X[:, 2] = 1.7e9 + np.round(1e6 * X[:, 2])
    X[:, [0, 5]] *= 1e100  # the product of their sums of squares is too large
    X[:, 3] *= 1e-170
    X[:, 4] *= 1e160
    return X


def test_every_way_of_comparing():
    rng = np.random.default_rng(0)
    for n_rows in (2, 3, 4, 500):
        X = numbers(n_rows)
        assert_right(X, p_digits=1e-6)
        X[rng.random(X.shape) < 0.2] = np.nan
        X[0] = [1, 1, 2, 3, 4, 5]
        X[1] = [2, 3, 1, 4, 5, 4]
        assert_right(X, p_digits=1e-6)
    # The numbers of the rows with both values are lost beside a much larger one.
    X = np.column_stack([rng.normal(size=(400, 3)), np.arange(400) % 2])
    X[:, 1] += X[:, 0]
    X[7] = [1e12, np.nan, np.nan, np.nan]
    X[X[:, 3] == 0, 2] = np.nan  # column 3 is constant where column 2 has values
    assert_right(X)


def test_infinite_and_sparse():
    X = np.round(np.random.default_rng(0).normal(size=(200, 4)), 1)
    data = Table.from_numpy(None, X.copy())
    with data.unlocked():
        data.X[3, 1] = X[3, 1] = np.inf
    assert_right(X, data)
    with data.unlocked():
        data.X[4:6, 1] = [-np.inf, np.nan]  # these have no mean
    for method, impute in product(METHODS, (True, False)):
        found = find(data, CorrelationsParams(method=method, impute=impute))
        assert found.n_undefined == (3 if impute or method == "pearson" else 0)
    X[3, 1] = 0.5
    X = np.where(np.abs(X) < 1, 0.0, X)
    X[5:9, 2] = np.nan
    columns = [ContinuousVariable(f"w{i}", sparse=True) for i in range(4)]
    assert_right(X, Table.from_numpy(Domain(columns), sp.csr_matrix(X)))


def test_mean_that_is_a_value():
    """In ranks it counts whether the mean, for a missing value, is equal to one of the
    values: here Orange's is, and one that is added up in another way isn't, or vice versa."""
    x = np.round(np.random.default_rng(0).normal(5.8, 1, 100), 1)
    x = np.concatenate([x, np.round(11.6 - x, 1), [5.8, np.nan, np.nan]])
    data = Table.from_numpy(None, np.column_stack([x, np.arange(len(x)) ** 2 % 101]))
    with_means = SklImpute()(data).X
    assert (with_means[-1, 0] == 5.8) != (np.nanmean(x) == 5.8)
    found = find(data, CorrelationsParams(method="spearman"))
    assert found.correlation[0] == pytest.approx(spearmanr(*with_means.T)[0], abs=1e-15)


def job(data, cancel=lambda: None, **params):
    """The correlations that a job finds for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    ctx = JobContext("j", "correlations", {"data": "t"}, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        correlations.correlations(ctx)
    return store.objects[ctx.objects["correlations"].id]


def test_refused_and_cancelled():
    data = Table.from_numpy(None, numbers(50))
    assert len(job(data)) == 15
    with (
        patch.object(correlations, "make_room", lambda ctx, needed: 10**7),
        pytest.raises(
            OperationError, match="between 6 columns with 50 rows need.*one feature"
        ) as e,
    ):
        job(data)
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    for impute in (True, False):
        stops = iter([None] * 5)

        def cancel(stops=stops):
            if next(stops, JobCancelled) is JobCancelled:
                raise JobCancelled()

        with (
            patch.object(correlations, "ROWS_AT_ONCE", 1),
            pytest.raises(JobCancelled),
        ):
            job(data, cancel, method="spearman", impute=impute)
