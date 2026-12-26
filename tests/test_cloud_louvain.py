"""Cloud Louvain Clustering: the clusters of Orange's Louvain Clustering; another resolution
without comparing the rows again; the ways for many rows; and what is refused.
"""

import threading
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from Orange.clustering.louvain import Louvain, matrix_to_knn_graph
from Orange.data import DiscreteVariable, Domain, Table
from Orange.data.filter import FilterContinuous, Values
from Orange.widgets.unsupervised.owlouvainclustering import OWLouvainClustering
from step_widgets import StepWidgetTest
from test_cloud_dbscan import numbers, run, table

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.ops import louvain, parallel, prepared_rows
from orangecontrib.cloud.server.ops.parts import RecipeParts
from orangecontrib.cloud.server.worker import JobCancelled, OperationError, WorkerStore
from orangecontrib.cloud.widgets import finding
from orangecontrib.cloud.widgets.owcloudlouvainclustering import OWCloudLouvainClustering

MANHATTAN, COSINE = 1, 2


class TestCloudLouvainClustering(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def commit(self, w):
        w.commit.now()
        self.wait_until_finished(w, timeout=60000)
        return self.outputs(w)[0]

    def of_orange(self, **settings):
        """Orange's widget and its table."""
        w = self.create_widget(OWLouvainClustering, stored_settings=settings)
        self.send_signal(w.Inputs.data, self.local, widget=w)
        self.wait_until_stop_blocking(w)
        return self.get_output(w.Outputs.annotated_data, widget=w)

    def assert_same_clusters(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain == cloud.domain and cloud.ref.n_rows == len(local)
        np.testing.assert_array_equal(got.X, local.X)
        for i in (1, 2):
            values = (t.metas[:, i].astype(float) for t in (got, local))
            np.testing.assert_array_equal(*values)

    def test_same_as_orange(self):
        for settings in (
            {},
            {"metric_idx": MANHATTAN, "apply_pca": False, "k_neighbors": 7, "resolution": 0.5},
            {"metric_idx": COSINE, "normalize": False, "pca_components": 2, "resolution": 1.5},
        ):
            with self.subTest(settings):
                expected = self.of_orange(**settings)
                w, (cloud,) = self.run_widget(OWCloudLouvainClustering, self.cloud, **settings)
                assert not self.messages(w)
                self.assert_same_clusters(cloud, expected)
                assert cloud.domain.metas[2].name == "Cluster (1)"
                n = len(cloud.domain.metas[2].values)
                assert n > 1 and w.info_label.text() == f"{n} clusters in 300 rows"
                w.send_report()
                assert w.info_label.text() in w.report_html

    def test_another_resolution(self):
        """It uses the same graph; other settings don't. Without automatic sending, nothing
        changes before Apply."""
        w, (first,) = self.run_widget(OWCloudLouvainClustering, self.cloud, k_neighbors=8)
        graph, found = w.compared.object_id, w.found.object_id
        assert (w.components_slider.maximum(), w.neighbors_spin.maximum()) == (3, 200)
        assert not w.auto_commit and not w.Information.modified.is_shown()
        w.controls.resolution.setValue(2.5)
        assert w.resolution == 2.5
        self.wait_until_finished(w, timeout=60000)
        assert w.Information.modified.is_shown() and self.outputs(w) == [first]
        second = self.commit(w)
        assert not w.Information.modified.is_shown()
        self.assert_same_clusters(second, self.of_orange(k_neighbors=8, resolution=2.5))
        assert w.compared.object_id == graph != w.found.object_id
        w.neighbors_spin.setValue(20)
        third = self.commit(w)
        assert w.compared.object_id != graph
        for deleted in (graph, found):
            with pytest.raises(CloudNotFoundError):
                self.client.get_object(deleted)
        with pytest.raises(Exception, match="Find them again with Cloud Louvain Clustering"):
            self.rows(first.transform(Domain(first.domain.metas[-1:])))

        rows, lost = self.rows(third), w.compared.object_id
        self.client.delete_object(lost)  # as when the worker restarts
        self.assert_same_clusters(self.commit(w), rows)
        assert w.compared.object_id != lost
        third = self.outputs(w)[0]

        rows = self.rows(third)
        self.client.delete_table(resolve(third, self.client, self.machine_id))
        self.assert_same_clusters(third, rows)
        again, (same,) = self.reopened(w, self.cloud)
        assert (again.k_neighbors, again.resolution) == (20, 2.5)
        self.assert_same_clusters(same, rows)

    def test_neighbors_of_an_unknown_number_of_rows(self):
        """The limit of a small table doesn't stay for one after a filter."""
        w, _ = self.run_widget(OWCloudLouvainClustering, self.upload(self.local[:6]))
        assert w.neighbors_spin.maximum() == 5
        filtered = Values([FilterContinuous(0, FilterContinuous.IsDefined)])(self.cloud)
        assert filtered.ref.n_rows is None
        self.send_signal(w.Inputs.data, filtered, widget=w)
        assert w.neighbors_spin.maximum() == 200

    def test_long_runs(self):
        """The second job says how long it takes, too. Stop ends the run, and Start goes on
        with the graph."""
        w = self.create_widget(OWCloudLouvainClustering)
        shown, take = [], w.on_partial_result

        def on_partial_result(result):
            take(result)
            shown.append(result if isinstance(result, str) else "compared")
            if len(shown) == 2:
                assert w.Warning.long_runtime.is_shown()
                w.run_button.click()

        with (
            patch.object(finding, "LONG_RUNTIME", 0.0),
            patch.object(
                OWCloudLouvainClustering, "on_partial_result", lambda _, r: on_partial_result(r)
            ),
        ):
            self.send_signal(w.Inputs.data, self.cloud, widget=w)
            self.wait_until_finished(w, timeout=60000)
        assert shown == [
            "compared",
            "Finding the clusters of 300 rows takes about a minute",
        ]
        assert w.Information.stopped.is_shown() and self.outputs(w) == [None]
        graph = w.compared.object_id
        w.run_button.click()  # Start
        self.wait_until_finished(w, timeout=60000)
        assert w.compared.object_id == graph and self.outputs(w) != [None]
        assert not w.Warning.long_runtime.is_shown() and not w.run_button.isVisibleTo(w)

    def test_no_features(self):
        w, (output,) = self.run_widget(OWCloudLouvainClustering, self.cloud.transform(Domain([])))
        assert output is None and w.Error.no_features.is_shown()


# --------------------------------------------------------------------------
# The jobs


def graph_of(data, **params):
    """What a ``neighbor_graph`` job makes for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    values, objects = run(louvain.neighbor_graph, store, {"data": "t"}, **params)
    return store, values, objects


def clusters(data, resolution=1.0, **params):
    """The clusters that both jobs find."""
    store, _, objects = graph_of(data, **params)
    values, objects = run(louvain.louvain, store, objects, resolution=resolution)
    labels = store.objects[objects["clusters"]].labels
    assert values["clusters"] == labels.max() + 1 and values["rows"] == len(labels)
    return labels


def groups(n_rows=700, n_columns=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(6, n_columns)) * 3
    return centers[rng.integers(0, 6, n_rows)] + rng.normal(size=(n_rows, n_columns))


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_many_rows_as_orange(metric):
    """The ways for many rows give Orange's clusters, also of sparse data."""
    X = groups()
    of_orange = X / np.linalg.norm(X, axis=1)[:, None] if metric == "cosine" else X
    kind = "l1" if metric == "manhattan" else "l2"
    with patch.object(louvain, "FEW_ROWS", 0):
        for k, resolution in ((30, 1.0), (4, 0.4)):
            graph = matrix_to_knn_graph(of_orange, k_neighbors=k, metric=kind)
            expected = Louvain(resolution=resolution, random_state=0)(graph)
            order = np.argsort(np.bincount(expected))[::-1]
            numbered = np.empty(len(order), dtype=int)
            numbered[order] = np.arange(len(order))
            params = {"metric": metric, "neighbors": k, "normalize": False, "components": None}
            for data in (X, sp.csr_matrix(X)):
                found = clusters(numbers(data), resolution, **params)
                np.testing.assert_array_equal(found, numbered[expected])


def test_components_of_many_rows():
    """The exact components of all rows give the same clusters as Orange's."""
    data = numbers(groups(n_columns=8) * [1, 5, 1, 1, 30, 1, 1, 0])
    for normalize in (True, False):
        params = {"components": 4, "normalize": normalize}
        expected = clusters(data, **params)
        with patch.object(louvain, "FEW_ROWS", 0):
            np.testing.assert_array_equal(clusters(data, **params), expected)


def test_constant_feature():
    """Rounding leaves a deviation of a constant feature. Divided by it, it would be so large
    that all rows have the same direction."""
    X = groups()
    constant = np.full((len(X), 1), 0.1)
    assert constant.std() > 0
    params = {"components": None, "metric": "cosine"}
    expected = clusters(numbers(X), **params)
    found = clusters(numbers(np.hstack([X, constant])), **params)
    np.testing.assert_array_equal(found, expected)


def test_refused():
    data = numbers(groups())
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="larger machine") as e,
    ):
        graph_of(data)
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    store, _, objects = graph_of(data)
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="clusters of 700 rows needs about"),
    ):
        run(louvain.louvain, store, objects)
    zeros = data.copy()
    with zeros.unlocked():
        zeros.X[:3] = 0
    with pytest.raises(OperationError, match="for 3 of the rows") as e:
        graph_of(zeros, metric="cosine", components=None)
    assert e.value.code == ErrorCode.BAD_REQUEST
    with pytest.raises(OperationError, match="less than or equal to 200"):
        graph_of(data, neighbors=201)
    with pytest.raises(OperationError, match="At least 2 data instances"):
        graph_of(data[:1])
    only = DiscreteVariable("only", values=("x",))
    empty = Table.from_numpy(Domain([only, data.domain[0]]), np.tile([0, np.nan], (9, 1)))
    for components in (None, 1):
        with pytest.raises(OperationError, match="None of the features has values, or more"):
            graph_of(empty, components=components)
    with (
        patch.object(louvain, "MOST_CLUSTERS", 1),
        pytest.raises(OperationError, match="too many for a column"),
    ):
        clusters(data)


def test_time():
    """Refused before it starts, or only said."""
    data = numbers(groups())
    with patch.object(louvain, "FEW_ROWS", 0):
        _, values, objects = graph_of(data, most_seconds=0)
        assert not objects and values["expected_seconds"] > 0
    store, _, objects = graph_of(data)
    values, found = run(louvain.louvain, store, objects, most_seconds=0)
    assert not found and values["expected_seconds"] > 0
    with (
        patch.object(parallel, "MOST_SECONDS", 0.0),
        pytest.raises(OperationError, match="clusters of 700 rows would take"),
    ):
        run(louvain.louvain, store, objects)


@pytest.mark.parametrize("processes", [True, False])
def test_cancelled(processes):
    """A cancelled job ends the search, in a process or in a thread."""
    store, _, objects = graph_of(numbers(groups(3000)))
    ended, calls = threading.Event(), []
    in_processes = processes and RecipeParts.available()  # on Linux

    def cancel():
        calls.append(1)
        if len(calls) > 2:
            raise JobCancelled()

    def forever(graph, resolution, seed, passed):
        try:
            while True:
                passed(1)
        finally:
            ended.set()

    with (
        patch.object(RecipeParts, "available", lambda: in_processes),
        patch.object(louvain, "communities", forever),
        pytest.raises(JobCancelled),
    ):
        run(louvain.louvain, store, objects, cancel)
    assert in_processes or ended.wait(10)
