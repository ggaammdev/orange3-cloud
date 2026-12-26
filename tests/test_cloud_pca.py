"""Cloud PCA: the plot, the choices and the outputs are those of Orange's PCA on the same
table, up to the direction of a component, and the machine's numbers are exact for every
shape of table.
"""

import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from Orange.classification import LogisticRegressionLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, TimeVariable
from Orange.widgets.data.owrank import OWRank
from Orange.widgets.unsupervised.owpca import OWPCA
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.principal_components import numeric_features
from orangecontrib.cloud.protocol.recipes.components import ComponentColumns
from orangecontrib.cloud.protocol.recipes.selection import AnnotatedRows, MarkColumn, RowsAt
from orangecontrib.cloud.server.ops import pca
from orangecontrib.cloud.server.ops.derive import fit_memory
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets.owcloudpca import OWCloudPCA
from orangecontrib.cloud.widgets.owcloudrank import OWCloudRank


def table(n_rows=300, more=5):
    """Numbers that depend on each other, on other scales and with missing values,
    categories, a column named as a component, a constant and an empty one."""
    data = small_table(n_rows, infinity=2.0)
    rng = np.random.default_rng(1)
    numbers = (
        rng.normal(size=(n_rows, more)) @ rng.normal(size=(more, more)) * 10.0 ** np.arange(more)
    )
    numbers[rng.random(numbers.shape) < 0.05] = np.nan
    names = ["PC2", *(f"n{i}" for i in range(1, more)), "same", "empty"]
    X = np.column_stack([numbers, np.full(n_rows, 7.0), np.full(n_rows, np.nan)])
    domain = data.domain
    chosen = [domain[name] for name in ("x", "z", "kind")]
    metas = [domain["tags"], domain["m"]]
    return Table.from_numpy(
        Domain([*chosen, *map(ContinuousVariable, names)], domain.class_var, metas),
        np.column_stack([data.X[:, [0, 1, 4]], X]),
        data.Y,
        data.metas[:, :2],
    )


class TestCloudPCA(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def pair(self, **settings):
        """The Cloud widget and Orange's after they got the same table."""
        w, _ = self.run_widget(OWCloudPCA, self.cloud, **settings)
        assert not w.Error.active, self.messages(w)
        orange = self.create_widget(OWPCA, stored_settings=settings)
        self.send_signal(orange.Inputs.data, self.local, widget=orange)
        self.wait_until_finished(orange)
        return w, orange

    def assert_same(self, w, orange):
        """The same choices and outputs, but for the direction of a component."""
        assert (w.ncomponents, w.variance_covered) == (orange.ncomponents, orange.variance_covered)
        transformed, data, components, projector = self.outputs(w)
        expected = self.outputs(orange)
        n = w.ncomponents
        assert components.domain.metas == expected[2].domain.metas
        assert [v.name for v in components.domain.attributes] == [
            v.name for v in expected[2].domain.attributes
        ]
        signs = np.sign(np.sum(components.X * expected[2].X, axis=1))
        np.testing.assert_allclose(components.X, expected[2].X * signs[:, None], atol=1e-9)
        assert [*components.metas[:, 0]] == [*expected[2].metas[:, 0]]
        np.testing.assert_allclose(
            *(t.metas[:, 1].astype(float) for t in (components, expected[2])), atol=1e-12
        )
        for cloud, local, part in ((transformed, expected[0], "X"), (data, expected[1], "metas")):
            got = self.rows(cloud)
            assert got.domain == cloud.domain and cloud.ref.n_rows == len(local) == len(got)
            for names in ("attributes", "class_vars", "metas"):
                assert [v.name for v in getattr(got.domain, names)] == [
                    v.name for v in getattr(local.domain, names)
                ]
            np.testing.assert_array_equal(got.Y, local.Y)
            values, others = (getattr(t, part)[:, -n:].astype(float) for t in (got, local))
            np.testing.assert_allclose(values, others * signs, atol=1e-7 * np.abs(others).max())
        new, others = transformed.domain.attributes, expected[0].domain.attributes
        assert [v.attributes for v in new] == [
            {"variance": pytest.approx(v.attributes["variance"])} for v in others
        ]
        np.testing.assert_array_equal(self.rows(data).X, self.local.X)
        assert projector.component == n
        assert [type(p) for p in projector.preprocessors] == [
            type(p) for p in expected[3].preprocessors
        ]

    def test_same_as_orange(self):
        for normalize in (True, False):
            w, orange = self.pair(normalize=normalize)
            self.assert_same(w, orange)
            for x, y in zip(w.plot.sequences, orange.plot.sequences, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-12)
            for spin, value in (("components", 4), ("variance", 80)):
                for widget in (w, orange):
                    getattr(widget, f"{spin}_spin").setValue(value)
                self.assert_same(w, orange)
            for widget in (w, orange):
                widget.plot._line.setValue(3.2)
            assert w.ncomponents == 3
            self.assert_same(w, orange)

    def test_choices_that_orange_loses(self):
        """All components, and more of them than the plot shows."""
        w, _ = self.run_widget(OWCloudPCA, self.cloud, maxp=3)
        assert w.components_spin.maximum() == len(w.components) == 11  # one is constant
        w.components_spin.setValue(5)
        assert w.ncomponents == 5 and w.plot._line.value() == 3
        assert len(self.outputs(w)[0].domain.attributes) == 5
        w.maxp_spin.setValue(20)
        assert w.plot._line.value() == 5 == w.ncomponents
        w.components_spin.setValue(0)
        assert w.variance_covered == 100 and w.plot._line.value() == 11
        assert len(self.outputs(w)[1].domain.metas) == 2 + 11
        assert len(self.outputs(w)[2]) == 11
        again, outputs = self.reopened(w, self.cloud)
        assert again.ncomponents == 0 and len(outputs[2]) == 11

    def test_new_columns_in_other_steps(self):
        """The components go on through Orange's widgets, are the same ones after a pickle,
        and a model that was trained on them predicts from a table without them."""
        w, (transformed, data, *_) = self.run_widget(OWCloudPCA, self.cloud, ncomponents=3)
        chosen = data.transform(Domain(data.domain.metas[-2:], data.domain.class_var))
        rows, everything = self.rows(chosen), self.rows(transformed)
        np.testing.assert_allclose(rows.X, everything.X[:, 1:], atol=1e-9)
        assert loads(dumps(transformed.domain)) == transformed.domain != self.cloud.domain
        model = LogisticRegressionLearner()(everything)
        np.testing.assert_allclose(model(self.local, 1), model(everything, 1), atol=1e-6)

    def test_scores_in_cloud_rank(self):
        """The PCA output scores the features there as Orange's does in Rank."""
        features = self.local.domain.attributes[:-2]
        local = self.local.transform(Domain(features, self.local.domain.class_var))
        cloud, scores = self.upload(local), []
        _, (*_, projector) = self.run_widget(OWCloudPCA, cloud, ncomponents=1)
        for cls, data in ((OWCloudRank, cloud), (OWRank, local)):
            w = self.create_widget(cls)
            self.send_signal(w.Inputs.data, data, widget=w)
            self.send_signal(w.Inputs.scorer, projector, 1, widget=w)
            self.wait_until_finished(w, timeout=60000)
            result = self.get_output("Scores", widget=w)
            scores.append(result.X[:, [v.name.startswith("PCA") for v in result.domain.attributes]])
        assert scores[0].shape[1] == 1
        np.testing.assert_allclose(*scores, atol=1e-9)

    def test_messages(self):
        w = self.create_widget(OWCloudPCA)
        domain, n = self.local.domain, len(self.local)

        def message(data):
            self.send_signal(w.Inputs.data, data, widget=w)
            self.wait_until_finished(w, timeout=60000)
            if self.messages(w):
                assert self.outputs(w)[:3] == [None] * 3 and w.components is None
            return " ".join(self.messages(w))

        assert "Cloud Upload" in message(self.local)
        assert (
            message(self.cloud.transform(Domain([], domain.class_var)))
            == "At least 1 feature is required"
        )
        same, empty = (self.cloud.transform(Domain([domain[c]])) for c in ("same", "empty"))
        assert "are trivial" in message(same) and "None of the features" in message(empty)
        times = Domain([ContinuousVariable("a"), TimeVariable("day")])
        X = np.random.default_rng(0).normal(size=(n, 2))
        assert not message(self.upload(Table.from_numpy(times, X)))
        assert "Times aren't normalized" in str(w.Information.times)
        assert w.Information.times.is_shown()
        assert not message(self.cloud) and not w.Information.times.is_shown()


# --------------------------------------------------------------------------
# The machine's numbers


def expected(X, normalize):
    """The shares and the components of dense values, from their singular values."""
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    X = X - X.mean(axis=0)
    X -= X.mean(axis=0)
    if normalize:
        X /= X.std(axis=0)
    _, sizes, vectors = np.linalg.svd(X, full_matrices=False)
    return sizes**2 / np.sum(sizes**2), vectors


def assert_exact(data, X, n=100, normalize=True, digits=1e-9):
    found = pca.principal_components(data, data.domain.attributes, n, normalize)
    shares, vectors = expected(X, normalize)
    n = min(n, *X.shape)
    assert len(found) == n
    real = np.flatnonzero(shares[:n] > 1e-25)
    np.testing.assert_allclose(found.variance_ratio[real], shares[real], rtol=digits)
    np.testing.assert_allclose(np.abs(np.sum(found.loadings * vectors[:n], axis=1))[real], 1)
    np.testing.assert_allclose(found.loadings @ found.loadings.T, np.eye(n), atol=1e-9)
    return found


def _with_features(X):
    data = Table.from_numpy(None, X)
    return data, data.domain.attributes


def test_every_shape_of_table():
    """Also where Orange's components are only about right: with many columns, a column with
    the same number in each row, or columns with a time beside them."""
    rng = np.random.default_rng(0)
    for shape in ((1000, 200), (60, 300), (200, 200)):
        X = rng.normal(size=shape)
        X[rng.random(shape) < 0.05] = np.nan
        assert_exact(Table.from_numpy(None, X), X)
        assert_exact(Table.from_numpy(None, X), X, 7, normalize=False)
        same = np.column_stack([X, np.full((len(X), 2), 0.1)])  # their mean isn't 0.1
        found = pca.principal_components(*_with_features(same), 7)
        assert not found.loadings[:, -2:].any()
        np.testing.assert_allclose(found.variance_ratio, expected(X, True)[0][:7])
    X = rng.integers(0, 3, (999, 4)).astype(float)
    far = pca.principal_components(*_with_features(X + 2.0**50), 4)  # their sum is rounded
    np.testing.assert_allclose(far.variance_ratio, expected(X, True)[0])
    X = np.column_stack([rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4)), rng.normal(size=500)])
    X[:, 4] = np.round(1.7e9 + 1e7 * X[:, 4])
    domain = Domain([*map(ContinuousVariable, "abcd"), TimeVariable("day")])
    data = Table.from_numpy(domain, X)
    found = pca.principal_components(data, domain.attributes, 5)
    scaled = np.column_stack([(X[:, :4] - X[:, :4].mean(axis=0)) / X[:, :4].std(axis=0), X[:, 4]])
    shares, vectors = expected(scaled, False)
    np.testing.assert_allclose(found.variance_ratio, shares, rtol=1e-7)
    np.testing.assert_allclose(np.abs(np.sum(found.loadings * vectors, axis=1)), 1, rtol=1e-9)


def test_sparse():
    """The same with and without making the values dense, and for the rows too, also if the
    columns aren't marked as sparse, as those of a .basket file aren't."""
    rng = np.random.default_rng(0)
    X = np.where(rng.random((400, 40)) < 0.2, rng.poisson(3, (400, 40)) + 1.0, 0.0)
    X[:, 3] = 2.0
    X[3, :9] = np.nan
    X[:, 7] = np.nan
    dense, sparse, basket = (
        Table.from_numpy(Domain([ContinuousVariable(f"w{i}", sparse=s) for i in range(40)]), values)
        for s, values in ((False, X), (True, sp.csr_matrix(X)), (False, sp.csr_matrix(X)))
    )
    for normalize in (True, False):
        found = []
        for data, columns in ((dense, 2000), (sparse, 2000), (sparse, 10), (basket, 10)):
            with patch.object(pca, "DENSE_COLUMNS", columns):
                found.append(pca.principal_components(data, data.domain.attributes, 12, normalize))
        rows = [
            ComponentColumns(data.domain, components, [f"PC{i}" for i in range(12)], True)(data).X
            for components, data in zip(found, (dense, sparse, sparse, basket), strict=True)
        ]
        for components, values in zip(found[1:], rows[1:], strict=True):
            assert 7 not in components.columns and len(components.columns) == 39
            np.testing.assert_allclose(components.variance_ratio, found[0].variance_ratio)
            np.testing.assert_allclose(components.loadings, found[0].loadings, atol=1e-8)
            np.testing.assert_allclose(values, rows[0], atol=1e-7)


@pytest.mark.parametrize("marked", [True, False])
def test_memory_of_new_columns(marked):
    """Next to new columns, Orange copies sparse features, and makes them dense if they aren't
    marked as sparse."""
    names = [ContinuousVariable(f"w{i}", sparse=marked) for i in range(300)]
    data = Table.from_numpy(Domain(names), sp.random(20_000, 300, 0.05, "csr", random_state=0))
    found = pca.principal_components(data, data.domain.attributes, 2)
    marks = [MarkColumn(((1, RowsAt([(0, 9)])),), "Selected", ("No", "Yes"), (0, 1))]
    for recipe in (ComponentColumns(data.domain, found, ["a", "b"]), AnnotatedRows(marks)):
        recipe(data[:10])
        tracemalloc.start()
        recipe(data)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        checked = fit_memory(data, recipe)
        assert 0.5 * checked < peak < 1.05 * checked, (peak, checked)


def job(data, cancel=lambda: None, **params):
    """The components that a job finds for ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    ctx = JobContext("j", "pca", {"data": "t"}, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        pca.pca(ctx)
    return store.objects[ctx.objects["components"].id]


def test_refused_and_cancelled():
    rng = np.random.default_rng(0)
    data = table()
    assert len(job(data, components=4)) == 4
    with pytest.raises(OperationError, match="^At least 1 data instance is required$"):
        job(data[:0])
    infinite = Table.from_numpy(None, rng.normal(size=(9, 3)))
    with infinite.unlocked():
        infinite.X[4, 1] = np.inf
    for rows in (9, 2):  # more rows than columns, and fewer
        with pytest.raises(OperationError, match=r"infinite or very large values: Feature 2\."):
            job(infinite[4 - rows // 2 :][:rows])
    many = DiscreteVariable("id", values=[f"{i}" for i in range(3000)])
    ids = Table.from_numpy(Domain([many]), rng.integers(0, 3000, (3000, 1)))
    with (
        patch.object(pca, "make_room", lambda ctx, needed: 10**7),
        pytest.raises(OperationError, match="larger machine.*'id' has 3,000") as e,
    ):
        job(ids)
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    stops = iter([None] * 3)

    def cancel():
        if next(stops, JobCancelled) is JobCancelled:
            raise JobCancelled()

    with (
        patch("orangecontrib.cloud.server.ops.cross_products.VALUES_AT_ONCE", 1),
        pytest.raises(JobCancelled),
    ):
        job(Table.from_numpy(None, rng.normal(size=(2000, 3))), cancel)


def test_numeric_features():
    """A column per category, in Orange's order."""
    names = [var.name for var in numeric_features(table().domain)]
    assert names[:5] == ["x", "z", "kind=a;b", "kind=b; c", "kind=c;c;a"]
