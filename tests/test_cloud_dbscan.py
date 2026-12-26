"""Cloud DBSCAN: the clusters, the core rows and the proposed distance of Orange's DBSCAN; other
distances without comparing the rows again; the ways for many rows; and what is refused.
"""

from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets.unsupervised.owdbscan import OWDBSCAN
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.ops import (
    dbscan,
    density_clusters,
    nearest_rows,
    parallel,
    prepared_rows,
)
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets.owclouddbscan import OWCloudDBSCAN

MANHATTAN, COSINE = 1, 2


def table(n_rows=300, seed=0):
    """Three groups and rows between them, with a category, missing values, a text and a column
    called "Cluster"."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 3, n_rows)
    X = rng.normal([[0, 0], [6, 1], [2, 7]])[group] + rng.normal(size=(n_rows, 2)) * 0.7
    X = np.column_stack([X * [1, 20], group == 1]).astype(float)
    X[rng.random(X.shape) < 0.03] = np.nan
    metas = np.empty((n_rows, 2), dtype=object)
    metas[:, 0], metas[:, 1] = [f"r{i}" for i in range(n_rows)], rng.integers(0, 9, n_rows) * 1.0
    domain = Domain(
        [
            ContinuousVariable("a"),
            ContinuousVariable("b"),
            DiscreteVariable("c", values=("no", "yes")),
        ],
        DiscreteVariable("y", values=("no", "yes")),
        [StringVariable("name"), ContinuousVariable("Cluster")],
    )
    return Table.from_numpy(domain, X, rng.integers(0, 2, n_rows), metas)


class TestCloudDBSCAN(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def assert_same_clusters(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain == cloud.domain and cloud.ref.n_rows == len(local)
        np.testing.assert_array_equal(got.X, local.X)
        np.testing.assert_array_equal(got.metas[:, 0], local.metas[:, 0])
        for i in (1, 2, 3):
            values = (t.metas[:, i].astype(float) for t in (got, local))
            np.testing.assert_array_equal(*values)

    def finish(self, w):
        """Wait for a run that the widget starts a moment after the last change."""
        if w._wait.isActive():
            w._wait.stop()
            w._wait.timeout.emit()
        self.wait_until_finished(w, timeout=60000)
        if w._wait.isActive():
            self.finish(w)

    def test_same_as_orange(self):
        for settings in (
            {},
            {"metric_idx": MANHATTAN, "normalize": False, "min_samples": 7},
            {"metric_idx": COSINE, "min_samples": 2},
        ):
            with self.subTest(settings):
                orange, (expected,) = self.run_widget(OWDBSCAN, self.local, **settings)
                w, (cloud,) = self.run_widget(OWCloudDBSCAN, self.cloud, **settings)
                assert not self.messages(w)
                np.testing.assert_allclose(w.eps, orange.eps, rtol=1e-7)
                ranks, distances = w._curve()
                assert len(ranks) == 300 and w.plot._line.value() == orange.cut_point
                np.testing.assert_allclose(distances, orange.k_distances, atol=1e-7)
                self.assert_same_clusters(cloud, expected)
                assert [v.name for v in cloud.domain.metas[2:]] == ["Cluster (1)", "DBSCAN Core"]
                n = len(cloud.domain.metas[2].values)
                assert n > 1 and w.info_label.text().startswith(f"{n} clusters in 300 rows")
                w.send_report()
                assert f"{n} clusters in 300 rows, " in w.report_html

    def test_other_distances(self):
        """The line in the plot and the spin box find other clusters with the same nearest
        rows. A saved workflow keeps the distance, but other data gets its own."""
        orange, _ = self.run_widget(OWDBSCAN, self.local)
        w, (first,) = self.run_widget(OWCloudDBSCAN, self.cloud)
        proposed, compared, found = w.eps, w.compared.object_id, w.found.object_id
        w.plot._line.setValue(3)
        orange._on_cut_changed(3)
        assert w.eps != proposed and self.outputs(w) == [first]
        self.finish(w)
        (second,) = self.outputs(w)
        self.assert_same_clusters(second, self.outputs(orange)[0])
        assert w.compared.object_id == compared != w.found.object_id
        w.controls.eps.setValue(0.4)
        self.finish(w)
        assert w.eps == 0.4 and w.plot._line.value() == w._rank() > 3
        assert len(self.outputs(w)[0].domain.metas[2].values) > len(second.domain.metas[2].values)
        with pytest.raises(CloudNotFoundError):  # deleted by the runs after it
            self.client.get_object(found)
        with pytest.raises(Exception, match="Find them again with Cloud DBSCAN"):
            self.rows(first.transform(Domain(first.domain.metas[-1:])))
        kept = self.outputs(w)[0]
        rows = self.rows(kept)
        self.client.delete_table(resolve(kept, self.client, self.machine_id))
        np.testing.assert_array_equal(self.rows(kept).metas.astype(str), rows.metas.astype(str))

        again, (same,) = self.reopened(w, self.cloud)
        assert again.eps == 0.4
        np.testing.assert_array_equal(self.rows(same).metas.astype(str), rows.metas.astype(str))
        self.send_signal(again.Inputs.data, self.cloud, widget=again)
        self.wait_until_finished(again, timeout=60000)
        assert again.eps == proposed

    def test_changes(self):
        """What the user changes while the rows are compared, and without automatic sending."""
        w, _ = self.run_widget(OWCloudDBSCAN, self.cloud)
        w.controls.normalize.click()
        w.controls.eps.setValue(0.7)
        assert w.task is not None and w.compared is None
        self.finish(w)
        assert w.eps == 0.7 and not w._takes_proposal
        (changed,) = self.outputs(w)
        orange, _ = self.run_widget(OWDBSCAN, self.local, normalize=False)
        orange.eps = 0.7
        orange.commit.now()
        self.assert_same_clusters(changed, self.outputs(orange)[0])

        w.commit.now()
        w.controls.eps.setValue(0.6)
        assert w.task is not None and w._wait.isActive()
        w.toggle_run()  # the Stop button, before the run for the new distance
        assert w.Information.stopped.is_shown() and w.task is None and not w._wait.isActive()
        w.controls.eps.setValue(0.7)
        self.finish(w)
        (changed,) = self.outputs(w)

        w.controls.auto_commit.click()
        w.controls.min_samples.setValue(9)
        assert w.compared is None and w.plot.x is not None and w.plot.sequences is None
        self.finish(w)
        assert w.compared.params.min_samples == 9 and self.outputs(w) == [changed]
        assert "10th" in w.plot.getAxis("left").labelText
        w.commit.now()
        self.finish(w)
        orange, _ = self.run_widget(OWDBSCAN, self.local, min_samples=9, normalize=False)
        orange.eps = 0.7
        orange.commit.now()
        self.assert_same_clusters(self.outputs(w)[0], self.outputs(orange)[0])

    def test_saved_before_the_machine_proposes_a_distance(self):
        """The workflow doesn't keep the distance of rows that were compared otherwise."""
        w, _ = self.run_widget(OWCloudDBSCAN, self.cloud)
        other = self.upload(table(200, seed=1))
        for data, change in (
            (self.cloud, w.controls.normalize.click),
            (other, lambda: self.send_signal(w.Inputs.data, other, widget=w)),
        ):
            before = w.eps
            change()
            assert w.task is not None
            again, _ = self.reopened(w, data)
            self.finish(w)
            assert again.eps == w.eps != before

    def test_large_distances(self):
        """Without normalizing, distances may be larger than Orange's limit of 1,000."""
        large = numbers(self.local.X[:, :2] * 1e4)
        orange, _ = self.run_widget(OWDBSCAN, large, normalize=False)
        w, _ = self.run_widget(OWCloudDBSCAN, self.upload(large), normalize=False)
        np.testing.assert_allclose(w.eps, orange.eps)
        assert w.eps > 1000 and w.eps_spin.value() == round(w.eps, 3)
        again, _ = self.reopened(w, w.data)
        assert again.eps == w.eps and again.found.values == w.found.values

    def test_no_features(self):
        w, (output,) = self.run_widget(OWCloudDBSCAN, self.cloud.transform(Domain([])))
        assert output is None and w.Error.no_features.is_shown()


# --------------------------------------------------------------------------
# The jobs


def run(operation, store, inputs, cancel=lambda: None, **params):
    ctx = JobContext("j", operation.__name__, inputs, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        values = operation(ctx)
    return values, {name: info.id for name, info in ctx.objects.items()}


def compared(data, **params):
    """What a ``k_distances`` job finds for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    values, objects = run(dbscan.k_distances, store, {"data": "t"}, **params)
    return store, values, objects


def clusters(data, eps, **params):
    """The clusters that both jobs find."""
    store, _, objects = compared(data, **params)
    values, objects = run(dbscan.dbscan, store, objects, eps=eps)
    return values, store.objects[objects["clusters"]]


def numbers(X):
    domain = Domain([ContinuousVariable(f"x{i}") for i in range(X.shape[1])])
    return Table.from_numpy(domain, X)


def groups(n_rows, n_columns, seed=0):
    """Long groups close to each other, among other rows."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-10, 10, (n_rows, n_columns))
    X[: n_rows // 2, 1:] = rng.normal(size=(n_rows // 2, n_columns - 1)) * 0.3
    X[: n_rows // 2, 1] += rng.integers(0, 5, n_rows // 2) * 2
    return X


@pytest.mark.parametrize("tree_columns", [40, 0], ids=["tree", "all_pairs"])
@pytest.mark.parametrize("metric", ["euclidean", "cityblock", "cosine"])
def test_many_rows_as_scikit_learn(metric, tree_columns):
    """Groups that aren't connected by the nearest rows only, equal rows and few different
    values: the same clusters with the same numbers, with a tree and without one."""
    name = "manhattan" if metric == "cityblock" else metric
    X = groups(3000, 3)
    zeros = np.vstack([X[:900] - 1, np.zeros((3, 3)), X[:200] - 1])
    few = np.random.default_rng(1).integers(0, 5, (800, 3)) * 1.0
    n_clusters = []
    with (
        patch.object(density_clusters, "FEW_ROWS", 0),
        patch.object(density_clusters, "FEW_POINTS", 50),
        patch.object(nearest_rows, "MOST_TREE_COLUMNS", tree_columns),
    ):
        for data, eps, min_samples in (
            (X, 0.03 if metric == "cosine" else 0.9, 4),
            (X, 0.002 if metric == "cosine" else 0.45, 2),
            (zeros, 0.02 if metric == "cosine" else 0.6, 10),
            (zeros, 1.0001, 3),
            (few, 0.01 if metric == "cosine" else 1.0, 12),
            (sp.csr_matrix(few), 0.03 if metric == "cosine" else 1.0, 5),
        ):
            expected = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(data)
            params = {"metric": name, "normalize": False, "min_samples": min_samples}
            values, found = clusters(numbers(data), eps, **params)
            np.testing.assert_array_equal(found.labels, expected.labels_)
            core = np.flatnonzero(found.is_core)
            np.testing.assert_array_equal(core, expected.core_sample_indices_)
            n_clusters.append(values["clusters"])
            assert values["unclustered"] == np.count_nonzero(expected.labels_ < 0)
    assert max(n_clusters) > 5


def test_large_numbers():
    """Without a tree, the distances between numbers like times, or with one very far row,
    keep their digits."""
    X = groups(3000, 3)
    for data in (X + 1e7, np.vstack([X, [[1e8, 0, 0]]])):
        expected = cKDTree(data).query(data, 6)[0][:, 5]
        with (
            patch.object(density_clusters, "FEW_ROWS", 0),
            patch.object(nearest_rows, "MOST_TREE_COLUMNS", 0),
        ):
            store, _, objects = compared(numbers(data), normalize=False)
        found = store.objects[objects["neighbors"]].row_distances(5)
        np.testing.assert_allclose(found, expected, rtol=1e-10)


@pytest.mark.parametrize("few_rows", [5000, 0])
def test_no_direction(few_rows):
    """Rows without any value, and constant features, for which rounding leaves a deviation
    that Orange divides by, have no direction for Cosine."""
    data = table()
    X, empty = np.column_stack([data.X[:, :2], np.full(300, 0.1)]), [5, 9, 10, 30, 31]
    X[empty] = np.nan
    with patch.object(density_clusters, "FEW_ROWS", few_rows):
        values, found = clusters(numbers(X), 0.01, metric="cosine")
        X = np.delete(X[:, :2], empty, axis=0)
        _, expected = clusters(numbers(X), 0.01, metric="cosine")
    np.testing.assert_array_equal(np.delete(found.labels, empty), expected.labels)
    assert (found.labels[empty] == -1).all() and not found.is_core[empty].any()
    assert values["clusters"] > 1


def test_curve():
    """Few of the distances of many rows, that look like all: never far from the next one."""
    distances = np.random.default_rng(0).pareto(1.5, 200_000)
    curve = dbscan._curve(distances)
    ranks, found = np.array(curve["ranks"]), np.array(curve["distances"])
    distances = np.sort(distances)[::-1]
    np.testing.assert_array_equal(found, distances[ranks])
    assert (ranks[0], ranks[-1]) == (0, 199_999) and len(ranks) < 3100
    assert np.diff(ranks).max() <= 201
    is_far = -np.diff(found) > (found[0] - found[-1]) / 990
    assert (np.diff(ranks)[is_far] == 1).all()
    assert curve["cut"] == 20_000 and curve["eps"] == distances[20_000]
    # As in Orange, no distance is less than 0.01.
    small = dbscan._curve(np.append(np.zeros(98), [3.0, 0.02]))
    assert (small["eps"], small["cut"], small["last"]) == (0.02, 1, 1)
    assert dbscan._curve(np.zeros(9))["eps"] == 0.01


def test_refused():
    data = table()
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="larger machine") as e,
    ):
        compared(data)
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    store, _, objects = compared(data)
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="clusters of 300 rows needs about"),
    ):
        run(dbscan.dbscan, store, objects, eps=1)
    infinite = data.copy()
    with infinite.unlocked():
        infinite.X[4, 1] = np.inf
    one = data[:3].copy()
    with one.unlocked():
        one.X[1:] = np.nan
    same = Table.from_numpy(Domain([DiscreteVariable("only", values=("x",))]), np.zeros((9, 1)))
    for wrong, message in (
        (same, "None of the features has values, or more than one category"),
        (infinite, r"infinite or very large values: b\."),
        (one, "At least two rows"),
        (data[:0], "At least 1 data instance"),
        (data.to_sparse(), "Sparse data can't be normalized"),
    ):
        with pytest.raises(OperationError, match=message) as e:
            compared(wrong)
        assert e.value.code == ErrorCode.BAD_REQUEST
    with (
        patch.object(dbscan, "MOST_CLUSTERS", 1),
        pytest.raises(OperationError, match="too many for a column"),
    ):
        clusters(data, 0.3)


@patch.object(density_clusters, "FEW_ROWS", 0)
def test_time():
    """Refused before it starts, or only said."""
    data = numbers(groups(500, 3))
    _, values, objects = compared(data, most_seconds=0)
    assert not objects and list(values) == ["rows", "expected_seconds"]
    with (
        patch.object(parallel, "MOST_SECONDS", 0.0),
        pytest.raises(OperationError, match="Comparing 500 rows with each other would take"),
    ):
        compared(data)
    with patch.object(nearest_rows, "MOST_TREE_COLUMNS", 0):
        store, _, objects = compared(data)
    values, found = run(dbscan.dbscan, store, objects, eps=1, most_seconds=0)
    assert not found and values["expected_seconds"] > 0


@patch.object(density_clusters, "FEW_ROWS", 0)
def test_cancelled():
    """Cancelled jobs end while they compute."""
    store, _, objects = compared(numbers(groups(3000, 3)), normalize=False)

    def cancel():
        raise JobCancelled()

    with (
        patch.object(density_clusters, "FEW_POINTS", 50),
        pytest.raises(JobCancelled),
    ):
        run(dbscan.dbscan, store, objects, cancel, eps=0.9)
    assert run(dbscan.dbscan, store, objects, eps=0.9)[0]["clusters"]
