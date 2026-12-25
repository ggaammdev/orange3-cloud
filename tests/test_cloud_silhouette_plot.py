"""Cloud Silhouette Plot: the silhouettes, the plot, the outputs and the selections are
those of Orange's widget on the same table and settings. A table with more rows than bars
can be drawn gets the outline of the bars instead, and what is selected there goes on as
exactly the rows that the machine counted. The simplified silhouette is what its
definition says, with the distances of Orange.
"""

from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import QEvent, QPointF, Qt
from AnyQt.QtGui import QKeyEvent
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QGraphicsSimpleTextItem
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.distance import Cosine, Euclidean, Manhattan, remove_discrete_features
from Orange.widgets.utils.graphicstextlist import TextListWidget
from Orange.widgets.visualize.owsilhouetteplot import BarPlotItem, OWSilhouettePlot
from sklearn.metrics import silhouette_samples
from step_widgets import StepWidgetTest

from orangecontrib.cloud.protocol.recipes.silhouette import DISTANCES, SilhouetteColumn
from orangecontrib.cloud.widgets import owcloudsilhouetteplot
from orangecontrib.cloud.widgets.owclouddistances import OWCloudDistances
from orangecontrib.cloud.widgets.owcloudsilhouetteplot import OWCloudSilhouettePlot
from orangecontrib.cloud.widgets.selection import ALT, CTRL, SHIFT
from orangecontrib.cloud.widgets.silhouette import EDGES

NO_KEY = Qt.KeyboardModifier.NoModifier
LEFT = Qt.MouseButton.LeftButton


def table(n_rows=150, seed=0):
    """Features of all kinds with missing values, one of them constant, one a time and one
    without any value, and clusters: one without rows, one with a single row, and rows
    without a cluster."""
    rng = np.random.default_rng(seed)
    cluster = rng.choice([0, 1, 3, np.nan], n_rows, p=[0.5, 0.2, 0.2, 0.1])
    cluster[7] = 4
    X = np.column_stack(
        [
            rng.normal(size=(n_rows, 2)) + np.nan_to_num(cluster)[:, None],
            np.full(n_rows, 2.0),
            rng.integers(0, 5, n_rows),
            rng.integers(0, 3, n_rows),
        ]
    )
    X[rng.random(X.shape) < 0.1] = np.nan
    X = np.column_stack([X, np.full(n_rows, np.nan)])
    X[3, :2] = X[4, :2] = 1  # as far from all others
    domain = Domain(
        [
            *(ContinuousVariable(name) for name in ("a", "b", "same")),
            TimeVariable("day"),
            DiscreteVariable("kind", values=("x", "y", "z", "unused")),
            ContinuousVariable("empty"),
        ],
        DiscreteVariable("A&B", values=("many", "some", "none", "few", "one")),
        [DiscreteVariable("side", values=("left", "right")), StringVariable("name")],
    )
    metas = np.empty((n_rows, 2), dtype=object)
    metas[:, 0] = rng.choice([0.0, 1.0, np.nan], n_rows)
    metas[:, 1] = rng.choice(["", "first", "a second & longer name"], n_rows)
    return Table.from_numpy(domain, X, cluster, metas)


def silhouette_from(squared, codes):
    """The simplified silhouettes from the squared distances between all rows alone: the
    squared distance of a row to the mean of some rows is the mean of those to the rows,
    less half their mean distance to each other."""
    groups = [codes == code for code in np.unique(codes)]
    to_means = [squared[:, g].mean(axis=1) - squared[np.ix_(g, g)].mean() / 2 for g in groups]
    distances = np.sqrt(np.maximum(to_means, 0)).T
    own = np.column_stack(groups)
    a, b = distances[own], np.where(own, np.inf, distances).min(axis=1)
    return np.where(own.sum(axis=0)[own.argmax(axis=1)] == 1, 0, (b - a) / np.maximum(a, b))


class SilhouettePlotTest(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def both(self, cloud=None, local=None, **settings):
        """The Cloud widget and Orange's with the same settings."""
        cloud, local = (self.cloud, self.local) if cloud is None else (cloud, local)
        w, _ = self.run_widget(OWCloudSilhouettePlot, cloud, **settings)
        orange, _ = self.run_widget(OWSilhouettePlot, local, **settings)
        return w, orange

    def choose(self, *widgets, **choices):
        """Choose other columns, as a user does."""
        for w in widgets:
            for name, column in choices.items():
                setattr(w, name, column and w.data.domain[column])
        cloud, orange = widgets
        cloud._compute_again()
        orange._invalidate_scores()
        orange._update_annotations()
        self.wait_until_finished(cloud, timeout=60000)

    def assert_same_table(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain and len(got) == len(local)
        column = local.domain.metas.index(
            next(v for v in local.domain.metas if v.name.startswith("Silhouette"))
        )
        # They may differ in the last digits; without silhouettes, Orange's are None.
        silhouettes = [
            np.array([np.nan if value is None else value for value in table.metas[:, column]])
            for table in (got, local)
        ]
        np.testing.assert_allclose(*(values.astype(float) for values in silhouettes), atol=1e-8)
        np.testing.assert_array_equal(got.X, local.X)
        np.testing.assert_array_equal(
            *(np.delete(table.metas, column, axis=1).astype(str) for table in (got, local))
        )

    def assert_same_outputs(self, w, orange):
        self.wait_until_finished(w, timeout=60000)
        selected, annotated = self.outputs(w)
        expected, expected_all = self.outputs(orange)
        assert (selected is None) == (expected is None)
        if selected is not None:
            self.assert_same_table(selected, expected)
            assert selected.ref.n_rows == len(expected)
        self.assert_same_table(annotated, expected_all)

    def assert_same_plot(self, w, orange):
        """The bars, their order, colours and annotations, and the texts beside them."""

        plots = w.view.plot, orange._silplot
        bars = [[i for i in p.childItems() if isinstance(i, BarPlotItem)] for p in plots]
        drawn = [[(i.data(0).tolist(), i.brush().color().name()) for i in items] for items in bars]
        assert drawn[0] == drawn[1]
        lengths = [np.concatenate([i._BarPlotItem__data for i in items]) for items in bars]
        np.testing.assert_allclose(*lengths, atol=1e-9)
        names = [[i for i in p.childItems() if isinstance(i, TextListWidget)] for p in plots]
        names = [[i._TextListWidget__items for i in items] for items in names]
        assert names[0] == names[1]
        texts = [
            [i for i in p.childItems() if isinstance(i, QGraphicsSimpleTextItem)] for p in plots
        ]
        texts = [{i.text() for i in items} for items in texts]
        assert texts[0] == texts[1] | {"Silhouette"}
        self.assert_same_average(w, orange)
        assert self.messages(w) == {"\n".join(str(m) for m in orange.Warning.active)} - {""}

    def assert_same_average(self, w, orange):
        if hasattr(orange, "avg_silhouette_label"):  # Orange 3.39 has none
            assert w.average_label.text() == orange.avg_silhouette_label.text()

    def test_same_as_orange(self):
        for distance in range(3):
            w, orange = self.both(distance_idx=distance)
            assert w.cluster_var.name == "A&B" and w.annotation_var == orange.annotation_var
            self.assert_same_plot(w, orange)
            self.assert_same_outputs(w, orange)
        w.distance_idx = orange.distance_idx = 0
        orange._invalidate_distances()
        self.choose(w, orange, cluster_var="kind", annotation_var="name")
        self.assert_same_plot(w, orange)
        self.assert_same_outputs(w, orange)

    def drag(self, view, plot, start, end=None, key=NO_KEY):
        """Click, or drag from ``start`` to ``end``, points in the coordinates of a plot."""
        start, end = (view.mapFromScene(plot.mapToScene(point)) for point in (start, end or start))
        QTest.mousePress(view.viewport(), LEFT, key, start)
        if end != start:
            QTest.mouseMove(view.viewport(), (start + end) / 2)
            QTest.mouseMove(view.viewport(), end)
        QTest.mouseRelease(view.viewport(), LEFT, key, end)
        self.process_events()

    def test_selection_as_in_orange(self):
        w, orange = self.both()
        plots = w.view.plot, orange._silplot
        for widget in (w, orange):
            widget.resize(900, 900)
            widget.show()
        self.process_events()

        def compare(*args, **kwargs):
            for view, plot in zip((w.view, orange.view), plots, strict=True):
                self.drag(view, plot, *args, **kwargs)
            np.testing.assert_array_equal(plots[0].selection(), plots[1].selection())
            self.assert_same_outputs(w, orange)
            assert w.selection_label.text().startswith(f"{len(plots[1].selection()) or 'No'} row")

        bars = [item.geometry() for item in plots[1].childItems() if isinstance(item, BarPlotItem)]
        first, second = bars[0], bars[1]
        compare(first.center())
        assert len(plots[0].selection()) == 1
        compare(first.topLeft() + QPointF(5, 5), second.center())
        compare(first.center(), first.center() + QPointF(20, 90), key=ALT)
        compare(second.center(), second.center() + QPointF(9, 30), key=SHIFT)
        compare(first.center(), second.center(), key=CTRL)
        again, _ = self.reopened(w, self.cloud)
        np.testing.assert_array_equal(again.view.plot.selection(), plots[1].selection())
        self.assert_same_outputs(again, orange)
        # The arrow keys, which fail in Orange for groups of several sizes.
        self.drag(w.view, plots[0], first.topLeft() + QPointF(5, 1))
        (row,) = plots[0].selection()
        for key, place in ((Qt.Key.Key_Down, 1), (Qt.Key.Key_Up, 0), (Qt.Key.Key_Up, 0)):
            plots[0].keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, NO_KEY))
            order = next(i for i in plots[0].childItems() if isinstance(i, BarPlotItem)).data(0)
            assert plots[0].selection().tolist() == [order[place]]
        assert order[0] == row
        # Another cluster column: as in Orange, nothing stays selected, and what is still
        # drawn can't be selected.
        w.cluster_var = w.data.domain["side"]
        w._compute_again()
        assert not w.up_to_date
        self.drag(w.view, plots[0], first.center())
        assert w.selection is None and not plots[0].selection().size
        self.choose(w, orange, cluster_var="side")
        assert w.selection is None
        self.assert_same_outputs(w, orange)
        for widget in (w, orange):
            widget.controls.group_by_cluster.click()
        self.assert_same_plot(w, orange)
        self.assert_same_outputs(w, orange)

    def test_outline_of_many_rows(self):
        """More rows than bars, and than exact silhouettes: the outline is that of the
        bars at the edges of the bins, and a selection has exactly the rows it shows."""
        few = patch.object(owcloudsilhouetteplot, "MAX_POINTS", 100)
        few.start()
        self.addCleanup(few.stop)
        w, outputs = self.run_widget(OWCloudSilhouettePlot, self.cloud, silhouette_rows=100)
        got = self.rows(outputs[1])
        silhouettes = got.get_column("Simplified silhouette (A&amp;B)").astype(float)
        clustered = ~np.isnan(self.local.Y)
        rows, codes = np.flatnonzero(clustered), self.local.Y[clustered]
        squared = np.asarray(Euclidean(self.local))[np.ix_(rows, rows)] ** 2
        np.testing.assert_allclose(silhouettes[rows], silhouette_from(squared, codes), atol=1e-7)
        assert np.isnan(silhouettes[~clustered]).all()
        plot = w.view.plot
        texts = {i.text() for i in plot.childItems() if isinstance(i, QGraphicsSimpleTextItem)}
        ones = silhouettes[self.local.Y == 0]
        assert {"Simplified silhouette", f"many ({ones.mean():.3f})", f"{len(ones)} rows"} <= texts
        average = f"Average simplified silhouette: {silhouettes[rows].mean():.4f}"
        assert w.average_label.text() == average
        assert w.Information.simplified.is_shown() and w.Information.profiles.is_shown()
        for code, item in enumerate(plot.items):
            values = silhouettes[np.isin(self.local.Y, code)]
            found, above = item.profile.outline(0, len(EDGES) - 1)
            assert above.tolist() == [np.sum(values >= edge) for edge in EDGES]
            if len(values):
                assert (found[0], found[-1]) == (values.min(), values.max())

        def expected(clusters, first, last):
            """The rows from one place to another in the bars of some clusters, and
            those in the same bins."""
            picked = np.zeros(len(silhouettes), dtype=bool)
            for code in clusters:
                values = np.sort(silhouettes[np.isin(self.local.Y, code)])[::-1]
                bins = np.unique(np.searchsorted(EDGES, values[first:last], "right"))
                inside = np.isin(np.searchsorted(EDGES, silhouettes, "right"), bins)
                picked |= inside & np.isin(self.local.Y, code)
            return picked

        def check(picked):
            self.wait_until_finished(w, timeout=60000)
            selected, annotated = self.outputs(w)
            assert picked.any() and selected.ref.n_rows == picked.sum()
            np.testing.assert_array_equal(self.rows(selected).X, self.local.X[picked])
            marked = self.rows(annotated).get_column("Selected")
            np.testing.assert_array_equal(marked == 1, picked)
            assert w.selection_label.text().startswith(f"{picked.sum()} row")

        w.resize(900, 900)
        w.show()
        self.process_events()
        first, last = plot.items[0].geometry(), plot.items[3].geometry()
        a_row = first.height() / len(ones)
        self.drag(w.view, plot, first.topLeft() + QPointF(3, 9.5 * a_row), last.center())
        n_last = plot.items[3].profile.n_rows
        picked = expected([0], 9, None) | expected([1], 0, None)
        picked |= expected([3], 0, int(n_last / 2) + 1)
        check(picked)
        self.drag(w.view, plot, first.topLeft() + QPointF(3, 20.5 * a_row), key=CTRL)
        check(picked ^ expected([0], 20, 21))
        again, _ = self.reopened(w, self.cloud)
        np.testing.assert_array_equal(again.view.plot.selected, w.view.plot.selected)
        w.controls.group_by_cluster.click()
        assert w.selection is None
        (item,) = w.view.plot.items
        assert item.profile.n_rows == len(rows)
        self.drag(w.view, w.view.plot, item.geometry().center())
        check(expected([[0, 1, 3, 4]], len(rows) // 2, len(rows) // 2 + 1))
        # A range is without its upper edge: here 0, which the only row of a cluster has.
        w.view.plot.select(EDGES[None, 1:] <= 0)
        w.view.plot.picked.emit()
        assert (silhouettes == 0).any()
        check(silhouettes < 0)
        # The others need no centres: they are exact for any number of rows.
        w.controls.distance_idx.setCurrentIndex(1)
        w.controls.distance_idx.activated.emit(1)
        self.wait_until_finished(w, timeout=60000)
        assert self.outputs(w)[1].domain.metas[-2].name == "Silhouette (A&amp;B)"
        assert not w.Information.simplified.is_shown() and w.selection is None

    def test_saved_selection_of_other_silhouettes(self):
        """The bins that a workflow marks are of its choices and clusters: after others, no
        rows are selected that nobody marked."""
        with patch.object(owcloudsilhouetteplot, "MAX_POINTS", 100):
            w, _ = self.run_widget(OWCloudSilhouettePlot, self.cloud)
            marked = np.zeros_like(w.view.plot.selected)
            marked[3] = w.view.plot.items[3].profile.counts > 0
            w.view.plot.select(marked)
            w.view.plot.picked.emit()
            settings = w.settingsHandler.pack_data(w)
            again, outputs = self.run_widget(OWCloudSilhouettePlot, self.cloud, **settings)
            assert outputs[0] is not None and again.selection == w.selection
            # Changed before the first silhouettes are there.
            for control, change in (
                ("group_by_cluster", lambda box: box.click()),
                ("distance_idx", lambda combo: combo.activated.emit(1)),
            ):
                w = self.create_widget(OWCloudSilhouettePlot, stored_settings=settings)
                self.send_signal(w.Inputs.data, self.cloud, widget=w)
                if control == "distance_idx":
                    w.controls.distance_idx.setCurrentIndex(1)
                change(getattr(w.controls, control))
                self.wait_until_finished(w, timeout=60000)
                assert w.selection is None and self.outputs(w)[0] is None
                assert self.outputs(w)[1] is not None
            # As many rows in fewer clusters.
            domain = self.local.domain
            two = DiscreteVariable("A&B", values=("many", "some"))
            other = Table.from_numpy(
                Domain(domain.attributes, two, domain.metas),
                self.local.X, self.local.Y % 2, self.local.metas,
            )  # fmt: skip
            w, outputs = self.run_widget(OWCloudSilhouettePlot, self.upload(other), **settings)
            assert w.selection is None and outputs[0] is None and outputs[1] is not None

    def test_distances_as_input(self):
        """The distances of Cloud Distances give their silhouettes, those between columns
        nothing, and those that are gone say what to do."""
        maker, (distances,) = self.run_widget(OWCloudDistances, self.cloud, metric_id=2)
        w, orange = self.both(distances, Manhattan(self.local))
        assert not w.distance_box.isEnabled()
        self.assert_same_plot(w, orange)
        self.assert_same_outputs(w, orange)
        self.choose(w, orange, cluster_var="side")
        self.assert_same_outputs(w, orange)
        # What was computed from them stays, and the rest says what to do.
        self.client.delete_object(distances.object_id)
        w.view.plot.setSelection([1, 5])
        w.view.plot.picked.emit()
        assert len(self.rows(self.outputs(w)[0])) == 2
        w.cluster_var = w.data.domain["kind"]
        w._compute_again()
        self.wait_until_finished(w, timeout=60000)
        (message,) = self.messages(w)
        assert "Compute them again with Cloud Distances" in message
        assert self.outputs(w) == [None, None] and w.view.plot is None
        maker.controls.axis.buttons[1].click()
        self.wait_until_finished(maker, timeout=60000)
        between_columns = self.get_output("Distances", widget=maker)
        w, outputs = self.run_widget(OWCloudSilhouettePlot, between_columns)
        assert self.messages(w) == {"Input matrix does not have associated data"}
        assert outputs == [None, None] and w.data is None

    def test_tables_without_silhouettes(self):
        """What Orange says where there are none, and what to do where it has no answer."""
        one, singles = self.local[self.local.Y == 0], self.local[[7, 8, 9, 10][:2]]
        with singles.unlocked(singles.Y):
            singles.Y[:] = [0, 1]
        for data in (one, singles):
            w, orange = self.both(self.upload(data), data)
            assert self.messages(w) == self.messages(orange)
            assert len(self.messages(w)) == 1 and w.view.plot is None
            self.assert_same_average(w, orange)
            self.assert_same_outputs(w, orange)
        # The same table without a column to group it by.
        data = self.local.transform(Domain(self.local.domain.attributes[:3]))
        w, orange = self.both(self.upload(data), data)
        assert self.messages(w) == self.messages(orange)
        assert self.outputs(w) == self.outputs(orange) == [None, None]
        infinite = self.local.copy()
        with infinite.unlocked(infinite.X):
            infinite.X[5, 1] = np.inf
        w, outputs = self.run_widget(OWCloudSilhouettePlot, self.upload(infinite))
        (message,) = self.messages(w)
        assert "very large values: b." in message and outputs == [None, None]


@pytest.mark.parametrize("sparse", [False, True])
def test_numbers_of_other_tables(sparse):
    """The silhouettes of random tables, with the distances of Orange and scikit-learn."""
    for seed in range(8):
        data = table(60 + 10 * seed, seed)
        labels = data.Y.copy()
        with data.unlocked():
            data.X[5] = 0  # has no direction
        if sparse:
            with data.unlocked():
                X = np.nan_to_num(data.X)
                data.X = sp.csr_matrix(np.where(X > 1, X, 0))
        for name, metric in zip(DISTANCES, (Euclidean, Manhattan, Cosine), strict=True):
            features = remove_discrete_features(data) if name == "cosine" else data
            matrix = {"id": metric(features)}
            given = SilhouetteColumn("A&B", matrix="id").with_objects(matrix)(data)
            computed = SilhouetteColumn("A&B", name)(data)
            np.testing.assert_allclose(
                *(result.metas[:, -1].astype(float) for result in (given, computed)), atol=1e-7
            )
            silhouettes, distances = computed.metas[:, -1].astype(float), np.asarray(matrix["id"])
            rows = np.flatnonzero(~np.isnan(labels) & ~np.isnan(distances).all(axis=0))
            expected = silhouette_samples(
                distances[np.ix_(rows, rows)], labels[rows], metric="precomputed"
            )
            np.testing.assert_allclose(silhouettes[rows], expected, atol=1e-7)
            assert np.count_nonzero(~np.isnan(silhouettes)) == len(rows)


@pytest.mark.parametrize("name", DISTANCES)
def test_progress_and_cancelling(name):
    """The machine hears how far the computation is, and can stop it there."""
    data, done = table(2000), []
    recipe = SilhouetteColumn("A&B", name, 5000)
    recipe(data, progress=lambda row, rows: done.append((row, rows)))
    clustered = np.count_nonzero(~np.isnan(data.Y))
    assert done[0] == (0, clustered) and done[-1] == (clustered - 1, clustered)
    assert done == sorted(done) and (len(done) > 5 or name == "cosine")

    def cancelled(row, rows):
        if row:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        recipe(data, progress=cancelled)
