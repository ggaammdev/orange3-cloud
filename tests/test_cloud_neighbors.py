"""Cloud Neighbors: the rows and distances that Orange's Neighbors gives, for all its metrics;
another number of neighbors without comparing the rows again; and what is refused.
"""

import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.data.filter import FilterContinuous, Values
from Orange.preprocess import Impute, RemoveNaNColumns
from Orange.widgets.data.owneighbors import OWNeighbors
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.neighbors import ReferenceDistances
from orangecontrib.cloud.server.ops import neighbor_distances, neighbors, parallel
from orangecontrib.cloud.server.ops.distances import metric_class
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import finding
from orangecontrib.cloud.widgets.owclouddistances import (
    COSINE,
    EUCLIDEAN,
    MANHATTAN_NORMALIZED,
    METRICS,
    PEARSON,
    SPEARMAN_ABSOLUTE,
)
from orangecontrib.cloud.widgets.owcloudneighbors import OWCloudNeighbors

#: Orange 3.39 has fewer options, and learns from the reference rows too.
AS_FOLLOWED = hasattr(OWNeighbors, "metric_id")


def table(n_rows, missing=0.0, binary=False, seed=0):
    """Numbers of different sizes, categories, a target, a text and a number called
    "distance"."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([
        rng.normal(size=n_rows), 100 + 30 * rng.exponential(size=n_rows),
        rng.uniform(size=n_rows), rng.integers(0, 3, n_rows), rng.integers(0, 2, n_rows),
    ])  # fmt: skip
    if binary:
        X = rng.integers(0, 2, (n_rows, 5)).astype(float)
    X[rng.random(X.shape) < missing] = np.nan
    metas = np.column_stack([[f"r{i}" for i in range(n_rows)], rng.integers(0, 9, n_rows)])
    domain = Domain(
        [
            *(ContinuousVariable(name) for name in ("a", "b", "c")),
            DiscreteVariable("d", values=("x", "y", "z")),
            DiscreteVariable("e", values=("no", "yes")),
        ],
        DiscreteVariable("y", values=("no", "yes")),
        [StringVariable("name"), ContinuousVariable("distance")],
    )
    return Table.from_numpy(domain, X, rng.integers(0, 2, n_rows), metas.astype(object))


def between(low, high):
    return Values([FilterContinuous("a", FilterContinuous.Between, low, high)])


class TestCloudNeighbors(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table(150, missing=0.05 if AS_FOLLOWED else 0)
        self.cloud = self.upload(self.local)
        #: Some of the table's own rows, as a selection.
        self.selected, self.references = (between(1.2, 5)(t) for t in (self.cloud, self.local))

    def test_same_as_orange(self):
        cases = [
            {"metric_id": EUCLIDEAN, "n_neighbors": 7},
            {},
            {"metric_id": MANHATTAN_NORMALIZED, "limit_neighbors": False},
            {"metric_id": PEARSON, "include_reference": True},
            {"metric_id": SPEARMAN_ABSOLUTE, "n_neighbors": 0},
        ]
        for settings in cases if AS_FOLLOWED else cases[:1]:
            with self.subTest(settings):
                expected, (local,) = self.run_widget(
                    OWNeighbors,
                    self.local,
                    {"reference": self.references},
                    __version__=OWNeighbors.settings_version,
                    **settings,
                )
                w, (cloud,) = self.run_widget(
                    OWCloudNeighbors, self.cloud, {"reference": self.selected}, **settings
                )
                rows = self.rows(cloud)
                assert rows.domain == cloud.domain == local.domain
                assert [str(v) for v in rows.domain.metas] == ["name", "distance", "distance (1)"]
                assert len(rows) == len(local) == cloud.ref.n_rows
                names = rows.get_column("name").astype(str)
                np.testing.assert_array_equal(names, local.get_column("name").astype(str))
                np.testing.assert_array_equal(rows.X, local.X)
                np.testing.assert_array_equal(rows.Y, local.Y)
                found, wanted = (t.get_column("distance (1)").astype(float) for t in (rows, local))
                np.testing.assert_allclose(found, wanted, rtol=1e-6)
                excluded = {"".join(str(m)) for m in expected.Info.active}
                assert len(excluded) == 1
                if AS_FOLLOWED:
                    assert self.messages(w) == self.messages(expected) | excluded
                numbers = settings.get("metric_id") in (PEARSON, SPEARMAN_ABSOLUTE)
                assert w.Information.as_numbers.is_shown() == numbers

    def test_another_number_of_neighbors(self):
        """It uses the same distances, which stay until others are computed, and with them the
        machine can make the table again."""
        more = {"reference": self.selected}
        w, (first,) = self.run_widget(OWCloudNeighbors, self.cloud, more)
        found = w.found.object_id
        expected = self.rows(first)
        w.controls.n_neighbors.setValue(4)
        w.controls.include_reference.click()
        self.wait_until_finished(w, timeout=60000)
        (second,) = self.outputs(w)
        rows = self.rows(second)
        np.testing.assert_array_equal(rows.X[:4], expected.X[:4])
        np.testing.assert_array_equal(rows.X[4:], self.references.X)
        assert w.found.object_id == found and second.ref.n_rows == 4 + len(self.references)
        self.client.delete_table(resolve(second, self.client, self.machine_id))
        np.testing.assert_array_equal(self.rows(second).X, rows.X)

        w.controls.n_neighbors.setValue(6)
        self.wait_until_finished(w, timeout=60000)
        (never_made,) = self.outputs(w)
        w.controls._metric_index.activated.emit(list(METRICS).index(COSINE))
        self.wait_until_finished(w, timeout=60000)
        assert w.metric_id == COSINE and w.found.object_id != found
        with pytest.raises(CloudNotFoundError):
            self.client.get_object(found)
        with pytest.raises(Exception, match="Compute them again with Cloud Neighbors"):
            self.rows(never_made)
        again, (same,) = self.reopened(w, self.cloud, more)
        assert (again.metric_id, again.n_neighbors) == (COSINE, 6)
        np.testing.assert_array_equal(self.rows(same).X, self.rows(self.outputs(w)[0]).X)

    def test_lost_distances(self):
        """The machine lost them, for example because its worker restarted: they are found
        again when the user changes or applies the settings."""
        w, _ = self.run_widget(OWCloudNeighbors, self.cloud, {"reference": self.selected})
        lost = w.found.object_id
        self.client.delete_object(lost)
        w.controls.n_neighbors.setValue(4)
        self.wait_until_finished(w, timeout=60000)
        (out,) = self.outputs(w)
        assert w.found.object_id != lost and len(self.rows(out)) == 4

    def test_messages(self):
        """Tables that give no neighbors, and rows without a distance."""
        w, (out,) = self.run_widget(OWCloudNeighbors, self.cloud, {"reference": self.cloud})
        assert out is None and w.Warning.all_data_as_reference.is_shown()
        self.send_signal(w.Inputs.reference, self.local, widget=w)
        self.wait_until_finished(w, timeout=60000)
        (message,) = self.messages(w)
        assert message.startswith("Reference: this is local data") and "Cloud Upload" in message
        fewer = self.selected.transform(Domain(self.cloud.domain.attributes[:3]))
        self.send_signal(w.Inputs.reference, fewer, widget=w)
        assert w.Error.diff_domains.is_shown() and self.outputs(w) == [None]
        self.send_signal(w.Inputs.reference, None, widget=w)
        assert not self.messages(w) and self.outputs(w) == [None]

        zeros = Table.from_numpy(Domain(self.local.domain.attributes[:3]), np.eye(4, 3))
        w, (out,) = self.run_widget(
            OWCloudNeighbors,
            self.upload(zeros),
            {"reference": self.upload(zeros[:2])},
            metric_id=COSINE,
        )
        assert w.Information.undefined.is_shown() and not self.messages(w)
        distances = self.rows(out).get_column("distance")
        np.testing.assert_allclose(distances, [0, 0, 1, np.nan], atol=1e-15)

    def test_long_runs(self):
        w = self.create_widget(OWCloudNeighbors)
        shown = []
        with (
            patch.object(finding, "LONG_RUNTIME", 0.0),
            patch.object(OWCloudNeighbors, "on_partial_result", lambda _, text: shown.append(text)),
        ):
            inputs = [(w.Inputs.data, self.cloud), (w.Inputs.reference, self.selected)]
            self.send_signals(inputs, widget=w)
            self.wait_until_finished(w, timeout=60000)
        n = len(self.references)
        assert shown == [f"Comparing 150 rows with {n} reference rows takes about a minute"]
        assert self.outputs(w) != [None]


def references_of(data, reference, metric, normalize):
    """The distances to the nearest reference row, with Orange's classes and as its widget
    prepares the tables."""
    cls = metric_class(metric)
    if not cls.supports_missing and (np.isnan(data.X).any() or np.isnan(reference.X).any()):
        data = Impute()(RemoveNaNColumns()(data))
    options = {"normalize": True} if normalize else {}
    return np.asarray(cls(data, reference.transform(data.domain), **options)).min(axis=1)


def job(data, reference, cancel=lambda: None, **params):
    """The values and the distances that a job finds."""
    store = WorkerStore()
    store.tables.update(data=data, reference=reference)
    inputs = {"data": "data", "reference": "reference"}
    ctx = JobContext("j", "neighbors", inputs, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        values = neighbors.neighbors(ctx)
    return values, store.objects[ctx.objects["distances"].id] if ctx.objects else None


@pytest.mark.parametrize("metric", METRICS.values(), ids=lambda metric: metric.name)
def test_distances_as_orange(metric):
    """All rows, part by part, with missing values, and the same from a sparse table."""
    # Orange counts a missing value in the wrong way for Jaccard if others aren't 0 and 1.
    both = table(330, missing=0.1, binary=metric.key == "jaccard", seed=1)
    data, reference = both[:300], both[300:]
    # The columns in another order, and the categories too.
    a, b, c, d, e = data.domain.attributes
    turned = DiscreteVariable("d", values=("z", "x", "y"))
    other = reference.transform(Domain([e, turned, a, c, b]))
    expected = references_of(data, reference, metric.key, metric.normalize)
    assert not np.isnan(expected).any() and len(np.unique(expected)) > 2
    sparse = data.copy()
    with sparse.unlocked():
        sparse.X = sp.csr_matrix(sparse.X)
    with (
        patch.object(neighbor_distances, "PAIRS_AT_ONCE", 100),
        patch.object(neighbor_distances, "REFERENCES_AT_ONCE", 7),
    ):
        for rows in (data, sparse):
            values, found = job(rows, other, metric=metric.key, normalize=metric.normalize)
            np.testing.assert_allclose(found.distances, expected, rtol=1e-7, atol=1e-12)
    assert values["imputed"] == (not metric_class(metric.key).supports_missing)
    assert values["excluded"] == 0 and not found.is_reference.any()


def test_memory_of_a_sparse_table():
    """The machine's memory is checked for the copy with the values column by column."""
    names = [ContinuousVariable(f"x{i}", sparse=True) for i in range(100)]
    data = Table.from_numpy(Domain(names), sp.random(20_000, 100, 0.3, "csr", random_state=0))
    checked = []
    with (
        patch.object(neighbor_distances, "PAIRS_AT_ONCE", 2**10),
        patch.object(neighbor_distances, "VALUES_AT_ONCE", 2**12),
        patch.object(neighbors, "make_room", lambda ctx, needed: checked.append(needed) or 10**12),
    ):
        job(data[:100], data[:5], metric="cosine")
        tracemalloc.start()
        job(data, data[:5], metric="cosine")
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert peak < checked[-1], (peak, checked)


def test_where_orange_is_wrong():
    """Small distances between large numbers, and rows without a distance: Orange's have the
    distance 0."""
    X = 1.7e9 + np.arange(60.0).reshape(-1, 1) ** 2
    domain = Domain([ContinuousVariable("time"), ContinuousVariable("zero")])
    data = Table.from_numpy(domain, np.hstack([X, np.zeros_like(X)]))
    _, found = job(data, Table.from_numpy(domain, data.X[:1] + 0.5), metric="euclidean")
    expected = np.sqrt((np.arange(60.0) ** 2 - 0.5) ** 2 + 0.25)
    np.testing.assert_allclose(found.distances, expected, rtol=1e-9)

    X = np.array([[1, 2, 4], [3, 3, 3], [0, 0, 0], [4, 2, 1], [0.1, 0.1, 0.1]])
    data = Table.from_numpy(None, X)
    for metric, expected in (
        ("pearson", [0, np.nan, np.nan, np.corrcoef(X[0], X[3])[0, 1] * -0.5 + 0.5, np.nan]),
        ("spearman_absolute", [0, np.nan, np.nan, 0, np.nan]),
    ):
        # A reference row without a direction doesn't matter.
        values, found = job(data, Table.from_numpy(data.domain, X[:2]), metric=metric)
        np.testing.assert_allclose(found.distances, expected, atol=1e-12)
        assert values["undefined"] == 3
    with pytest.raises(OperationError, match="the same value in all features"):
        job(data, Table.from_numpy(data.domain, X[1:3]), metric="pearson")
    # A column without values doesn't count: with it, all of Orange's distances are missing.
    empty = np.hstack([X, np.full((5, 1), np.nan)])
    data = Table.from_numpy(None, empty)
    _, found = job(data, Table.from_numpy(data.domain, empty[:1]), metric="jaccard")
    np.testing.assert_array_equal(found.distances, [0, 0, 1, 0, 0])


def test_order():
    """The rows that are equally near stay in the table's order; those without a distance come
    last, and reference rows not at all."""
    distances = np.array([2, 1, np.nan, 1, 0, 2, 1, np.nan])
    found = ReferenceDistances(distances, np.arange(8) == 4)
    order = [1, 3, 6, 0, 5, 2, 7]
    assert found.nearest().tolist() == order
    for n in range(9):
        assert found.nearest(n).tolist() == order[:n]
    many = ReferenceDistances(np.arange(300.0) % 3, np.zeros(300, bool))
    assert many.nearest(150).tolist() == [*range(0, 300, 3), *range(1, 150, 3)]


def test_time_and_cancel():
    data = table(3000)
    values, found = job(data, data[:3], most_seconds=0)
    assert found is None and values["expected_seconds"] > 0 and values["references"] == 3
    with (
        patch.object(parallel, "MOST_SECONDS", 0.0),
        pytest.raises(OperationError, match="3,000 rows with 3 reference rows would take .* fewer"),
    ):
        job(data, data[:3])

    comparing = []

    def progress(ctx, fraction, status=""):
        if 0.1 < fraction < 0.95:
            comparing.append(fraction)

    def cancel():
        if comparing:
            raise JobCancelled()

    with (
        patch.object(JobContext, "progress", progress),
        patch.object(neighbor_distances, "PAIRS_AT_ONCE", 100),
        pytest.raises(JobCancelled),
    ):
        job(data, data[:3], cancel)
    assert len(comparing) == 1


def test_refused():
    data = table(50)
    with (
        patch.object(neighbors, "make_room", lambda ctx, needed: 10),
        pytest.raises(OperationError, match="larger machine") as e,
    ):
        job(data, data[:3])
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    infinite, twice = data.copy(), data.copy()
    with infinite.unlocked(), twice.unlocked():
        infinite.X[4, 1], twice.X[:, 2] = np.inf, 1 - 3 * twice.X[:, 0]
    nothing = Table.from_numpy(data.domain, np.full((5, 5), np.nan), np.ones(5), data.metas[:5])
    halves = np.where(np.arange(50) < 30, 1.0, np.arange(50))[:, None]
    halves = Table.from_numpy(Domain(data.domain.attributes[:1]), halves)
    features = Domain(data.domain.attributes[:3])
    for rows, reference, params, message in (
        (data, data.transform(features), {}, "different features"),
        (data.transform(Domain([])), data.transform(Domain([])), {}, "no features"),
        (data, data[:0], {}, "Reference has no rows"),
        (infinite, data[:1], {}, r"infinite or very large values: b\."),
        (data[:20], infinite[:5], {}, r"infinite or very large values: b\."),
        (nothing, data[:1], {}, "None of the features has values"),
        (halves, halves[:1], {"metric": "manhattan", "normalize": True}, "can be normalized"),
        (twice, data[:1], {"metric": "mahalanobis"}, r"follows from the others: a, c\."),
    ):
        with pytest.raises(OperationError, match=message) as e:
            job(rows, reference, **params)
        assert e.value.code == ErrorCode.BAD_REQUEST
    both = Table.from_numpy(features, np.hstack([halves.X, data.X[:, :2]]))
    values, _ = job(both, both[:1], metric="manhattan", normalize=True)
    assert values["left_out"] == ["a"]
