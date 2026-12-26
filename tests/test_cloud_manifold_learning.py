"""Cloud Manifold Learning: each method places the rows as Orange's widget does, also in its ways
for many rows; the widget says what is wrong with an embedding; and work that is too large or
too long is refused before it starts.
"""

import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest
from Orange.data import ContinuousVariable, Domain, Table
from Orange.projection import MDS, TSNE, Isomap, LocallyLinearEmbedding, SpectralEmbedding
from Orange.widgets.unsupervised.owmanifoldlearning import OWManifoldLearning
from scipy.spatial.distance import pdist
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.client.providers.sizes import MachineType
from orangecontrib.cloud.data import cloud_distances
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.gui.machine_size import size_hints
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import ManifoldParams
from orangecontrib.cloud.protocol.memory import embedding_memory_bytes
from orangecontrib.cloud.server.ops import graph_embeddings, manifold, parallel, smacof
from orangecontrib.cloud.server.ops.manifold_methods import TSNE as TSNEMethod
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import finding
from orangecontrib.cloud.widgets.owcloudmanifoldlearning import OWCloudManifoldLearning

TSNE_, MDS_, ISOMAP, LLE, SPECTRAL = range(5)
GROUPS = "groups of rows aren't connected"


def table(n_rows=150):
    """Categories, missing values and texts, and a column that has the name of a component."""
    data = small_table(n_rows)
    tags, number, _ = data.domain.metas
    more = [ContinuousVariable(f"w{i}") for i in range(3)]
    attributes = [*more, data.domain["z"], data.domain["kind"]]
    domain = Domain(attributes, data.domain.class_vars, [tags, number.renamed("C0")])
    X = np.random.default_rng(1).normal(size=(n_rows, 3))
    X[::9, 0] = np.nan
    X = np.column_stack([X, data.X[:, [1, 4]]])
    return Table.from_numpy(domain, X, data.Y, data.metas[:, :2])


def assert_same_places(found, expected, tolerance=1e-6):
    """The same but for the directions of the axes, which Orange draws."""
    assert found.shape == expected.shape
    signs = np.where((found * expected).sum(axis=0) < 0, -1, 1)
    size = np.abs(expected).max(axis=0)
    np.testing.assert_allclose(found * signs / size, expected / size, atol=tolerance)


class TestCloudManifoldLearning(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def orange(self, n_components=2, **settings):
        """The columns that Orange's widget adds. Before Orange 3.41, they are the features."""
        if settings["manifold_method_index"] == TSNE_:  # the widget's start is random
            params = settings["tsne_editor"]
            return TSNE(learning_rate=200, random_state=0, **params)(self.local).embedding.X
        settings["n_components"] = n_components
        w = self.create_widget(OWManifoldLearning, stored_settings=settings)
        self.send_signal(w.Inputs.data, self.local, widget=w)
        (out,) = self.outputs(w)
        old = len(out.domain.metas) == len(self.local.domain.metas)
        return out.X if old else out.metas[:, -n_components:].astype(float)

    def test_same_as_orange(self):
        """Every method, as the widget runs it."""
        n_metas = len(self.local.domain.metas)
        for method, editor, settings in (
            (TSNE_, "tsne", {"n_iter": 250, "perplexity": 20}),
            (MDS_, "mds", {}),
            (ISOMAP, "isomap", {"n_neighbors": 8}),
            (LLE, "lle", {"n_neighbors": 12}),
            (LLE, "lle", {"n_neighbors": 14, "method_index": 1}),
            (SPECTRAL, "spectral", {}),
            (SPECTRAL, "spectral", {"affinity_index": 1}),
        ):
            with self.subTest(editor, **settings):
                settings = {"manifold_method_index": method, f"{editor}_editor": settings}
                settings["n_components"] = 3 if method == SPECTRAL else 2
                w, (out,) = self.run_widget(OWCloudManifoldLearning, self.cloud, **settings)
                assert not self.messages(w), self.messages(w)
                rows = self.rows(out)
                names = [var.name for var in out.domain.metas[n_metas:]]
                assert names == ["C0 (1)", "C1 (1)", "C2 (1)"][: settings["n_components"]]
                assert rows.domain == out.domain and out.ref.n_rows == len(self.local)
                np.testing.assert_array_equal(rows.X, self.local.X)
                same = (rows.metas[:, 1] == self.local.metas[:, 1])[
                    ~np.isnan(rows.get_column("C0"))
                ]
                assert same.all()
                found = rows.metas[:, n_metas:].astype(float)
                assert_same_places(found, self.orange(**settings))
                assert "150 rows embedded with" in w.info_label.text()
                w.send_report()

    def test_while_the_machine_knows_it(self):
        """The output is made again if the machine dropped it, but not when it doesn't know the
        embedding any more, which the next run deletes."""
        w, (out,) = self.run_widget(
            OWCloudManifoldLearning, self.cloud, manifold_method_index=ISOMAP
        )
        places = out.transform(Domain(out.domain.metas[-2:]))
        expected = self.rows(places).X

        def drop():
            ids = [resolve(data, self.client, self.machine_id) for data in (out, places)]
            for table_id in ids:
                self.client.delete_table(table_id)

        drop()
        np.testing.assert_array_equal(self.rows(places).X, expected)
        drop()
        first = w.found.object_id
        for n_neighbors in (7, 8):
            w.isomap_editor.controls.n_neighbors.setValue(n_neighbors)
            self.wait_until_finished(w, timeout=60000)
        with pytest.raises(CloudNotFoundError):
            self.client.get_object(first)
        with pytest.raises(Exception, match="Compute it again with Cloud Manifold Learning"):
            self.rows(places)
        w, (again,) = self.reopened(w, self.cloud)
        assert w.manifold_method_index == ISOMAP and w.isomap_editor.n_neighbors == 8
        assert again is not None

    def test_messages(self):
        """What the user should know about an embedding, or why there is none."""
        w, (out,) = self.run_widget(
            OWCloudManifoldLearning, self.cloud, manifold_method_index=MDS_, n_components=9
        )
        assert w.Warning.less_components.is_shown() and w.act_components == 5
        assert len(out.domain.metas) == len(self.local.domain.metas) + 5
        w.auto_apply = False
        w.commit.now()
        w.controls.n_components.setValue(2)  # after Apply
        self.wait_until_finished(w, timeout=60000)
        assert w.Warning.less_components.is_shown()

        far = self.local.copy()
        with far.unlocked():
            far.X[:30, 1] += 1000
        cloud = self.upload(far)
        w, (out,) = self.run_widget(OWCloudManifoldLearning, cloud, manifold_method_index=ISOMAP)
        assert f"2 {GROUPS}" in str(w.Warning.graph_not_connected) and out is not None
        w.controls.manifold_method_index.setCurrentIndex(LLE)
        w.controls.manifold_method_index.activated.emit(LLE)
        self.wait_until_finished(w, timeout=60000)
        assert f"2 {GROUPS}" in str(w.Warning.graph_not_connected)
        w.lle_editor.controls.method_index.setCurrentIndex(2)
        w.lle_editor.controls.method_index.activated.emit(2)  # Hessian, with 5 neighbors
        self.wait_until_finished(w, timeout=60000)
        assert "there must be at least 6 neighbors" in str(w.Error.cloud_error)
        assert not w.Warning.active and self.outputs(w) == [None]

    def test_long_run(self):
        with (
            patch.object(finding, "LONG_RUNTIME", 0.0),
            patch.object(OWCloudManifoldLearning, "on_partial_result") as says,
        ):
            _, (out,) = self.run_widget(
                OWCloudManifoldLearning, self.cloud, manifold_method_index=ISOMAP
            )
        says.assert_called_once_with("Isomap takes about a minute for 150 rows")
        assert out is not None

    def test_too_large(self):
        """Refused before the job, with the name of a machine that has enough memory."""
        sizes = [
            MachineType("small", "Small", 2, 8), MachineType("large", "Large", 8, 64)
        ]  # fmt: skip
        with (
            patch.object(cloud_distances, "FREE_SHARE", 1e-9),
            patch.object(OWCloudManifoldLearning, "size_choices", lambda _: ("Cloud", sizes)),
        ):
            w, outputs = self.run_widget(
                OWCloudManifoldLearning, self.cloud, manifold_method_index=ISOMAP
            )
        text = str(w.Error.cloud_error)
        assert outputs == [None] and "Isomap of 150 rows needs about" in text, text
        assert "The smallest that fits: Small" in text
        assert size_hints().largest().label == "Cloud Manifold Learning"
        self.send_signal(w.Inputs.data, None, widget=w)
        assert id(w) not in size_hints()._needs
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert self.outputs(w) != [None]


def job(data, cancel=lambda: None, **params):
    """The values and the embedding of a job for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    ctx = JobContext("j", "manifold", {"data": "t"}, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        values = manifold.manifold(ctx)
    return values, store.objects[ctx.objects["embedding"].id] if ctx.objects else None


def numbers(X):
    return Table.from_numpy(Domain([ContinuousVariable(f"x{i}") for i in range(X.shape[1])]), X)


def blobs(n_rows, n_columns, n_blobs, distance):
    """Rows in some groups with this distance between them."""
    rng = np.random.default_rng(0)
    centers = distance * np.eye(n_columns)[np.arange(n_rows) % n_blobs]
    return numbers(rng.normal(size=(n_rows, n_columns)) + centers)


@pytest.mark.parametrize(
    "learner, given, params",
    [
        (Isomap, {"n_neighbors": 7}, {"method": "isomap"}),
        (LocallyLinearEmbedding, {"n_neighbors": 15}, {"method": "lle"}),
        (SpectralEmbedding, {}, {"method": "spectral"}),
        (SpectralEmbedding, {"affinity": "rbf"}, {"method": "spectral"}),
        (MDS, {"max_iter": 300}, {"method": "mds"}),
    ],
    ids=["isomap", "lle", "spectral", "rbf", "mds"],
)
def test_many_rows_as_orange(learner, given, params):
    """The ways for many rows find what Orange's classes do."""
    data = blobs(1500, 5, 2, 3)
    pca = {"init_type": "PCA", "n_init": 1} if learner is MDS else {}
    expected = learner(n_components=3, **given, **pca)(data).embedding_
    with (
        patch.object(graph_embeddings, "FEW_ROWS", 0),
        patch.object(graph_embeddings, "PAIRS_AT_ONCE", 2**20),
    ):
        values, found = job(data, n_components=3, **params, **given)
    assert values.get("groups", 1) == 1 and values["rows"] == 1500
    assert_same_places(found, expected, 1e-4)


def test_groups_as_orange():
    """Isomap connects rows without a connection where scikit-learn does it."""
    data = blobs(300, 4, 3, 50)
    with patch.object(graph_embeddings, "PAIRS_AT_ONCE", 20_000):  # some rows at a time
        values, found = job(data, method="isomap", n_neighbors=6)
    assert values["groups"] == 3
    assert_same_places(found, Isomap(n_components=2, n_neighbors=6)(data).embedding_)
    with (
        patch.object(graph_embeddings, "MOST_GROUPS", 2),
        pytest.raises(OperationError, match="only within 3 groups"),
    ):
        job(data, method="isomap", n_neighbors=6)


def test_random_positions_as_orange():
    """With Orange's random numbers, if they start as those of the job."""
    data = blobs(200, 4, 2, 4)
    _, found = job(data, method="mds", initialization="random", max_iter=300)
    orange = MDS(n_components=2, init_type="random", max_iter=300, random_state=0, n_init=4)
    np.testing.assert_allclose(found, orange(data).embedding_, atol=1e-6)
    params = {"metric": "chebyshev", "perplexity": 10, "learning_rate": 100}
    _, found = job(data, method="tsne", initialization="random", max_iter=20, **params)
    orange = TSNE(initialization="random", n_iter=20, random_state=0, **params)
    assert_same_places(found, orange(data).embedding.X, 1e-3)


def test_first_positions_nearly_right():
    """The search goes on for one more iteration, as in scikit-learn."""
    X = np.random.default_rng(0).normal(size=(300, 3)) * [3, 2, 0.1]
    _, found = job(numbers(X), method="mds", max_iter=300)
    orange = MDS(n_components=2, init_type="PCA", max_iter=300, n_init=1)
    assert_same_places(found, orange(numbers(X)).embedding_, 1e-9)
    X, positions = np.random.default_rng(0).normal(size=(2, 700, 3))
    _, stress, squares = smacof.Pairs(X, 2, keep=True).moved(positions, lambda: None)
    wanted, now = pdist(X), pdist(positions)  # each pair once
    np.testing.assert_allclose([stress, squares], [((now - wanted) ** 2).sum(), (now**2).sum()])


def test_memory_before_the_time_is_known():
    """MDS doesn't list the pairs of rows, which are far too many for a table that it refuses."""
    params = {"method": "mds", "most_seconds": 0.0}
    with patch.object(smacof, "TILE", 5):
        pairs = smacof.Pairs(np.zeros((23, 1)), 2, keep=False)
        tiles = [slice(i, i + 5) for i in range(0, 23, 5)]
        expected = [(rows, others) for i, rows in enumerate(tiles) for others in tiles[i:]]
        assert [pairs.part(i) for i in range(pairs.n_parts)] == expected
        job(blobs(50, 3, 1, 0), **params)
        data = blobs(5000, 3, 1, 0)
        tracemalloc.start()
        values, found = job(data, **params)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert found is None and values["expected_seconds"] > 0
    assert peak < 10**7, peak


def test_memory_of_the_nearest_tenth():
    """scikit-learn finds the nearest rows of a small table. That took up to 561 MB."""
    needed = embedding_memory_bytes(ManifoldParams(method="spectral"), 10_000, 10)
    assert 5.61e8 < needed < 7e8


def test_where_orange_fails():
    """openTSNE's fast ways don't have these metrics, nor three components."""
    params = {"n_components": 2, "perplexity": 5}
    with patch.object(TSNEMethod, "EARLY_ITERATIONS", 2):
        for metric in ("chebyshev", "jaccard"):
            data = blobs(1000, 3, 1, 0)
            if metric == "jaccard":  # it only compares which values are 0
                data = numbers(np.random.default_rng(0).integers(0, 2, (1000, 12)).astype(float))
            _, found = job(data, method="tsne", metric=metric, max_iter=2, **params)
            start = {"early_exaggeration_iter": 2, "random_state": 0, "learning_rate": 200}
            orange = TSNE(neighbors="exact", metric=metric, n_iter=2, **start, **params)
            if metric == "chebyshev":  # with the other, too many rows are equally near
                assert_same_places(found, orange(data).embedding.X, 1e-6)
            assert np.isfinite(found).all()
        params["n_components"] = 3
        _, found = job(blobs(10_000, 3, 1, 0), method="tsne", max_iter=1, **params)
        assert found.shape == (10_000, 3) and np.isfinite(found).all()


def test_hessian_and_tangent_space():
    """They have a plane for each row, and place it by the planes that it is in. scikit-learn
    can't solve this if a row is in no other's."""
    from sklearn.datasets import make_swiss_roll

    data = numbers(make_swiss_roll(600, random_state=0)[0])
    for method in ("hessian", "ltsa"):
        values, found = job(data, method="lle", lle_method=method, n_neighbors=12)
        assert values["not_placed"] == 0 and not values["undetermined"]
        orange = LocallyLinearEmbedding(n_components=2, method=method, n_neighbors=12)
        assert_same_places(found, orange(data).embedding_, 1e-4)
    X = data.X.copy()
    X[7] = 1000
    data = numbers(X)
    values, found = job(data, method="lle", lle_method="ltsa", n_neighbors=12)
    assert values["not_placed"] == 1 and not values["undetermined"]
    assert np.isnan(found[7]).all() and np.isfinite(np.delete(found, 7, axis=0)).all()


def test_refused():
    data = blobs(40, 3, 1, 0)
    infinite = data.copy()
    with infinite.unlocked():
        infinite.X[4, 1] = np.inf
    constant = numbers(np.ones((10, 3)))
    # scikit-learn's distances between the rows of a small table are 0 here, by rounding.
    times = numbers(np.column_stack([np.full(10, 1.6e9), np.arange(10) % 2]))
    for wrong, params, message in (
        (data[:0], {"method": "mds"}, "At least 1 data instance"),
        (data.transform(Domain([])), {"method": "mds"}, "At least 1 feature"),
        (data[:3], {"method": "mds"}, "2 components need at least 4 rows"),
        (data[:, :1], {"method": "mds"}, "the table has only 1"),
        (data.to_sparse(), {"method": "tsne"}, "Sparse data is not supported"),
        (infinite, {"method": "mds"}, r"infinite or very large values: x1\."),
        (constant, {"method": "spectral"}, "All rows have the same values"),
        (times, {"method": "isomap"}, "finds no places for these rows"),
        (data, {"method": "tsne", "n_components": 4}, "at most 3 components"),
        (data, {"method": "isomap", "n_neighbors": 40}, "fewer than the 40 rows"),
        (data, {"method": "lle", "n_components": 3, "lle_method": "ltsa", "n_neighbors": 3},
         "at least 4 neighbors"),
    ):  # fmt: skip
        with pytest.raises(OperationError, match=message) as e:
            job(wrong, **params)
        assert e.value.code == ErrorCode.BAD_REQUEST
    with (
        patch.object(manifold, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="more memory") as e,
    ):
        job(data, method="lle")
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    values, found = job(data, method="isomap", most_seconds=0)
    assert found is None and sorted(values) == ["expected_seconds", "rows"]
    with (
        patch.object(parallel, "MOST_SECONDS", 0.0),
        pytest.raises(OperationError, match="Isomap would take .* for 40 rows"),
    ):
        job(data, method="isomap")


@pytest.mark.parametrize(
    "params",
    [
        {"method": "tsne"},
        {"method": "mds", "initialization": "random"},
        {"method": "isomap"},
        {"method": "lle"},
        {"method": "spectral"},
        {"method": "spectral", "affinity": "rbf"},
    ],
    ids=lambda params: "-".join(params.values()),
)
def test_cancelled(params):
    """A cancelled job ends while it computes, at the next look."""
    computing = []

    def progress(ctx, fraction, status=""):
        if 0.1 < fraction < 0.95:
            computing.append(fraction)

    def cancel():
        if computing:
            raise JobCancelled()

    with patch.object(JobContext, "progress", progress), pytest.raises(JobCancelled):
        job(blobs(1000, 3, 1, 0), cancel, **params)
    assert len(computing) == 1
