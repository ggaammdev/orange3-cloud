"""Cloud Outliers: each method finds the outliers that Orange's does, also in its ways for
many rows; the outputs stay as long as the machine knows the outliers; and work that is too
long or too large is refused before it starts.
"""

import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtWidgets import QDoubleSpinBox, QSlider
from Orange.classification import (
    EllipticEnvelopeLearner,
    IsolationForestLearner,
    LocalOutlierFactorLearner,
    OneClassSVMLearner,
)
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets.data.owoutliers import OWOutliers
from sklearn.covariance import EllipticEnvelope
from sklearn.neighbors import NearestNeighbors
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.ops import (
    nearest_rows,
    outlier_factor,
    outlier_methods,
    outliers,
    parallel,
    prepared_rows,
    robust_covariance,
)
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import finding, owcloudoutliers
from orangecontrib.cloud.widgets.owcloudoutliers import OWCloudOutliers

SVM, COVARIANCE, LOF, FOREST = range(4)
REPLICABLE = {"isf_editor": {"cont": 10, "replicable": True}}


def table(meta="Outlier"):
    """Categories, missing values and texts, a column with a name that the widget wants for
    its own, and rows without a target value."""
    data = small_table(300, infinity=2.0)
    tags, number, _ = data.domain.metas
    domain = Domain(data.domain.attributes, data.domain.class_vars, [tags, number.renamed(meta)])
    Y = np.where(np.arange(300) % 7, data.Y, np.nan)
    return Table.from_numpy(domain, data.X, Y, data.metas[:, :2])


class TestCloudOutliers(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def orange(self, data, **settings):
        """What Orange's widget sends for the table on this computer."""
        w = self.create_widget(OWOutliers, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.wait_until_finished(w, timeout=60000)
        return self.outputs(w)

    def test_same_as_orange(self):
        local = table(meta="m")  # Orange's widget fails if a name is taken
        cloud = self.upload(local)
        for method in (SVM, LOF, FOREST):
            settings = {"outlier_method": method, **REPLICABLE}
            w, outputs = self.run_widget(OWCloudOutliers, cloud, **settings)
            assert not w.Error.active and w.Information.without_target.is_shown()
            for got, expected in zip(outputs, self.orange(local, **settings), strict=True):
                got = self.rows(got)
                names = [
                    [v.name for v in t.domain.variables + t.domain.metas] for t in (got, expected)
                ]
                assert names[0] == names[1] and len(got) == len(expected) > 0
                np.testing.assert_array_equal(got.X, expected.X)
                np.testing.assert_array_equal(got.Y, expected.Y)
                for var in expected.domain.metas:
                    values = [t.get_column(var.name) for t in (got, expected)]
                    np.testing.assert_array_equal(*values)
            assert f"{outputs[1].ref.n_rows} of 300 rows are outliers" in w.info_label.text()

    def test_covariance_and_names(self):
        """Orange's widget has random numbers here, so only the columns are compared."""
        w, (inliers, found, data) = self.run_widget(
            OWCloudOutliers, self.cloud, outlier_method=COVARIANCE
        )
        assert [v.name for v in data.domain.metas] == [
            "tags", "Outlier", "Outlier (1)", "Mahalanobis",
        ]  # fmt: skip
        rows = self.rows(data)
        is_outlier = rows.get_column("Outlier (1)") == 0
        assert is_outlier.sum() == found.ref.n_rows == 300 - inliers.ref.n_rows > 0
        distances = rows.get_column("Mahalanobis")
        assert distances[is_outlier].min() > distances[~is_outlier].max()
        np.testing.assert_array_equal(self.rows(found).X, rows.X[is_outlier])
        w, outputs = self.reopened(w, self.cloud)
        assert w.outlier_method == COVARIANCE and None not in outputs

    def test_while_the_machine_knows_them(self):
        """The outputs are made again if the machine dropped them, but not when it doesn't
        know the outliers any more, which the next run deletes."""
        w, (inliers, _, data) = self.run_widget(OWCloudOutliers, self.cloud)
        chosen = data.transform(Domain(data.domain.metas[-1:]))
        expected = self.rows(chosen).X
        for output in (data, chosen):
            self.client.delete_table(resolve(output, self.client, self.machine_id))
        np.testing.assert_array_equal(self.rows(chosen).X, expected)
        first = w.found.object_id
        w.lof_editor.controls.n_neighbors.setValue(7)
        self.wait_until_finished(w, timeout=60000)
        w.lof_editor.controls.n_neighbors.setValue(8)
        self.wait_until_finished(w, timeout=60000)
        with pytest.raises(CloudNotFoundError):
            self.client.get_object(first)
        with pytest.raises(Exception, match="Find them again with Cloud Outliers"):
            self.rows(inliers.transform(Domain(inliers.domain.attributes[:1])))

    def test_other_settings_after_apply(self):
        """What the widget says is about the run, not about what the user chooses meanwhile."""
        w, _ = self.run_widget(
            OWCloudOutliers, self.cloud, outlier_method=FOREST, auto_commit=False
        )
        w.isf_editor.cont = 1
        w.lof_editor.cont = 50
        w.commit.now()
        w.method_combo.setCurrentIndex(LOF)
        w.method_combo.activated.emit(LOF)
        assert w.task is not None
        self.wait_until_finished(w, timeout=60000)
        n = w.found.values["outliers"]  # 3 or, by chance, 4: the forest is random
        assert 0 < n < 10 and f"{n} of 300 rows" in w.info_label.text()  # about 1%, not 50%
        assert not w.Information.few_outliers.is_shown()

    def test_long_runs(self):
        """The widget says how long it takes, and the user can stop it and start it again."""
        with patch.object(finding, "LONG_RUNTIME", 0.0):
            w = self.create_widget(OWCloudOutliers, stored_settings={"outlier_method": COVARIANCE})
            self.send_signal(w.Inputs.data, self.cloud, widget=w)
            self.wait_until_finished(w, timeout=60000)
            assert self.outputs(w)[2] is not None and not w.Warning.long_runtime.is_shown()

            submitted = []
            with patch.object(OWCloudOutliers, "on_partial_result", autospec=True) as partial:
                partial.side_effect = lambda w, result: submitted.append(result)
                w.commit.now()
                self.wait_until_finished(w, timeout=60000)
            assert submitted == ["Covariance Estimator takes about a minute for 300 rows"]

            w.commit.now()
            w.on_partial_result("It takes long")
            assert "It takes long (" in str(w.Warning.long_runtime) and w.run_button.isVisibleTo(w)
            w.run_button.click()
            assert w.task is None and self.outputs(w) == [None] * 3
            assert w.Information.stopped.is_shown() and w.run_button.text() == "Start"
            w.run_button.click()
            self.wait_until_finished(w, timeout=60000)
            assert None not in self.outputs(w) and not w.Information.stopped.is_shown()

    def test_settings(self):
        """Without the values with which Orange's methods fail."""
        w = self.create_widget(OWCloudOutliers)
        for editor in (w.cov_editor, w.isf_editor):
            slider = editor.findChild(QSlider)
            assert (slider.minimum(), slider.maximum()) == (1, 50)
        assert w.cov_editor.findChild(QDoubleSpinBox).maximum() == 1
        with patch.object(owcloudoutliers, "MAX_FEATURES", 2):
            w, outputs = self.run_widget(OWCloudOutliers, self.cloud, outlier_method=COVARIANCE)
            assert w.outlier_method == LOF and w.Warning.disabled_cov.is_shown()
            assert None not in outputs


def job(data, cancel=lambda: None, **params):
    """The values and the outliers that a job finds for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    ctx = JobContext("j", "outliers", {"data": "t"}, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        values = outliers.outliers(ctx)
    return values, store.objects[ctx.objects["outliers"].id] if ctx.objects else None


def numbers(n_rows, n_columns, seed=0):
    """Rows with a target, which some don't have, some of them far from the others."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_columns)) * (1 + rng.exponential(size=(n_rows, 1)))
    y = np.where(rng.random(n_rows) < 0.1, np.nan, 1.0)
    domain = Domain(
        [ContinuousVariable(f"x{i}") for i in range(n_columns)], ContinuousVariable("y")
    )
    return Table.from_numpy(domain, X, y)


@pytest.mark.parametrize(
    "method, learner, params",
    [
        ("svm", OneClassSVMLearner, {"nu": 0.2, "gamma": 0.1}),
        (
            "covariance",
            EllipticEnvelopeLearner,
            {"contamination": 0.1, "support_fraction": 0.8, "random_state": 3},
        ),
        (
            "lof",
            LocalOutlierFactorLearner,
            {"n_neighbors": 5, "contamination": 0.2, "metric": "manhattan"},
        ),
        (
            "lof",
            LocalOutlierFactorLearner,
            {"n_neighbors": 20, "contamination": 0.1, "metric": "cosine"},
        ),
        ("isolation_forest", IsolationForestLearner, {"contamination": 0.1, "random_state": 1}),
    ],
    ids=["svm", "covariance", "manhattan", "cosine", "isolation_forest"],
)
def test_many_rows_as_orange(method, learner, params):
    """The ways for many rows find what Orange's learners do."""
    data = numbers(2500, 4)
    more = {"algorithm": "brute"} if method == "lof" else {}
    model = learner(**params, **more)(data)
    expected = model(data)
    with patch.object(outlier_factor, "FEW_ROWS", 0):
        values, found = job(data, method=method, **params)
    is_outlier = expected.get_column(model.outlier_var) == 0
    np.testing.assert_array_equal(found.is_outlier, is_outlier)
    assert values["outliers"] == is_outlier.sum() > 0
    assert values["learned_from"] == np.count_nonzero(~np.isnan(data.Y)) < 2500
    if method == "covariance":
        np.testing.assert_allclose(
            found.mahalanobis, expected.get_column(model.mahal_var), rtol=1e-6
        )


def test_random_starts_and_equal_rows():
    """Where the result depends on the random numbers, and where a row has more equal rows
    than neighbours, so that it may not be among its nearest ones."""
    X = np.random.default_rng(0).uniform(size=(1600, 25))
    for seed in (0, 1):
        search = robust_covariance.Search(X, None, seed, threads=2)
        search.keep_best([search.part(i) for i in range(search.n_parts)])
        tried = [search.on_all_rows(i) for i in range(len(search.kept.determinants))]
        expected = EllipticEnvelope(random_state=seed).fit(X)
        np.testing.assert_allclose(search.envelope(tried, 0.1).dist_, expected.dist_, rtol=1e-6)

    X = np.random.default_rng(0).integers(0, 2, (60, 2)).astype(float)
    nearest = NearestNeighbors(n_neighbors=3, algorithm="brute").fit(X)
    others = nearest_rows.without_itself(*nearest.kneighbors(X, 4), first=0)
    for found, expected in zip(others, nearest.kneighbors(), strict=True):
        np.testing.assert_array_equal(found, expected)


def test_memory_of_all_pairs():
    """scikit-learn keeps the distances that it compares in memory with some metrics."""
    checked = []
    with (
        patch.object(nearest_rows, "STORED_PAIRS", 2**20),
        patch.object(
            prepared_rows, "make_room", lambda ctx, needed: checked.append(needed) or 10**12
        ),
    ):
        job(numbers(50, 5), method="lof", metric="cosine")
        tracemalloc.start()
        job(numbers(3000, 5), method="lof", metric="cosine")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert peak < checked[-1], (peak, checked)


def test_time():
    """Refused before it starts, or only said."""
    data = numbers(2000, 3)
    values, found = job(data, method="covariance", most_seconds=0)
    assert found is None and list(values) == ["expected_seconds"]
    with (
        patch.object(parallel, "MOST_SECONDS", 0.0),
        pytest.raises(OperationError, match="Covariance Estimator would take .* Isolation Forest"),
    ):
        job(data, method="covariance")
    values, _ = job(numbers(40_000, 10), method="svm", most_seconds=0.01)
    assert values["expected_seconds"] > 1  # 20 s or so


def test_refused():
    data = numbers(50, 3)
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="larger machine") as e,
    ):
        job(data, method="lof")
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    infinite, large = data.copy(), data.copy()
    with infinite.unlocked(), large.unlocked():
        infinite.X[4, 1], large.X[4, 2] = np.inf, 1e100
    nothing = Table.from_numpy(data.domain, np.full((5, 3), np.nan), np.ones(5))
    without = data.copy()
    with without.unlocked():
        without.Y[:] = np.nan
    constant = Table.from_numpy(Domain([DiscreteVariable("c", values=("a",))]), np.zeros((5, 1)))
    names = DiscreteVariable("c", values=("a",), sparse=True), ContinuousVariable("x", sparse=True)
    sparse = Table.from_numpy(Domain(names), sp.csr_matrix(np.tile([0, np.nan], (5, 1))))
    for wrong, method, message in (
        (data[:0], "lof", "At least 1 data instance"),
        (data.transform(Domain([])), "svm", "At least 1 feature"),
        (infinite, "svm", r"infinite or very large values: x1\."),
        (large, "isolation_forest", r"infinite or very large values: x2\."),
        (nothing, "covariance", "None of the features has values"),
        (constant, "covariance", "None of the features has values"),
        (sparse, "isolation_forest", "None of the features has values"),
        (without, "svm", "None of the rows has a target value"),
        (data[data.Y == 1][:1], "lof", "needs at least 2 rows"),
        (data.to_sparse(), "covariance", "can't be used with sparse data"),
    ):
        with pytest.raises(OperationError, match=message) as e:
            job(wrong, method=method)
        assert e.value.code == ErrorCode.BAD_REQUEST
    # Orange makes these values dense, because no column is marked as sparse.
    unmarked = Table.from_numpy(data.domain, sp.csr_matrix(data.X), data.Y)
    assert job(unmarked, method="covariance")[1].n_outliers > 0


@pytest.mark.parametrize("method", ["svm", "covariance", "lof", "isolation_forest"])
def test_cancelled(method):
    """A cancelled job ends while it computes, at the next look."""
    computing = []

    def progress(ctx, fraction, status=""):
        if 0.1 < fraction < 0.95:
            computing.append(fraction)

    def cancel():
        if computing:
            raise JobCancelled()

    with (
        patch.object(JobContext, "progress", progress),
        patch.object(outlier_factor, "FEW_ROWS", 0),
        patch.object(outlier_methods, "ROWS_AT_ONCE", 100),
        patch.object(outlier_methods, "SHORT_SECONDS", 0.0),
        pytest.raises(JobCancelled),
    ):
        job(numbers(3000, 3), cancel, method=method)
    assert len(computing) == 1
