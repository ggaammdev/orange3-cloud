"""Cloud Linear Projection, Cloud Radviz and Cloud FreeViz: the anchors, the points, the
outputs and the rankings are those of Orange's widgets on the same table and settings, also
when the rows are counted for a density, and FreeViz of many rows gives the same anchors as
with the forces between each two rows.
"""

import tracemalloc
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import numpy as np
import pytest
from AnyQt.QtCore import QRectF, Qt
from Orange.classification import LogisticRegressionLearner
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.projection import FreeViz
from Orange.widgets.utils.classdensity import compute_density
from Orange.widgets.visualize.owfreeviz import OWFreeViz
from Orange.widgets.visualize.owlinearprojection import OWLinearProjection, Placement
from Orange.widgets.visualize.owradviz import OWRadviz
from Orange.widgets.visualize.utils.vizrank import RunState
from pyqtgraph import ImageItem
from sklearn.neighbors._base import KNeighborsMixin
from step_widgets import StepWidgetTest
from test_selections import pressing

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import ProjectParams
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.projections import Projection, circular_anchors
from orangecontrib.cloud.protocol.recipes.projected import ProjectedColumns
from orangecontrib.cloud.server.ops import pair_forces, plot_scores, project, projection_scores
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import owcloudfreeviz, projections
from orangecontrib.cloud.widgets.owcloudfreeviz import OWCloudFreeViz
from orangecontrib.cloud.widgets.owcloudlinearprojection import OWCloudLinearProjection
from orangecontrib.cloud.widgets.owcloudradviz import OWCloudRadviz
from orangecontrib.cloud.widgets.selection import ALT, CTRL, SHIFT

NO_KEY = Qt.KeyboardModifier.NoModifier


def table(n_rows=150, seed=3, target="kind"):
    """Numbers that depend on a class, on scales that differ, a time, a constant, two and
    three categories, one without rows, numbers in the metas, and missing values."""
    rng = np.random.default_rng(seed)
    kind = rng.choice([0, 1, 3], n_rows).astype(float)
    X = np.column_stack(
        [
            rng.normal(size=n_rows) + kind,
            100 * rng.normal(size=n_rows) - 40 * (kind == 1) + 1000,
            rng.integers(-3, 4, n_rows) + kind,
            np.full(n_rows, 7.0),
            1.7e9 + rng.integers(0, 10**7, n_rows),
            rng.integers(0, 2, n_rows),
            rng.integers(0, 3, n_rows),
        ]
    )
    X[rng.random(X.shape) < 0.04] = np.nan
    metas = np.empty((n_rows, 2), dtype=object)
    metas[:, 0], metas[:, 1] = rng.normal(size=n_rows) - kind, [f"row {i}" for i in range(n_rows)]
    classes = {
        "kind": (DiscreteVariable("kind", values=("p", "q", "none", "r")), kind),
        "number": (ContinuousVariable("number"), kind * 2 + rng.normal(size=n_rows)),
    }
    var, y = classes[target]
    domain = Domain(
        [ContinuousVariable(name) for name in ("a", "b", "c", "same")]
        + [TimeVariable("day"), DiscreteVariable("two", values=("no", "yes"))]
        + [DiscreteVariable("three", values=("x", "y", "z"))],
        var,
        [ContinuousVariable("m"), StringVariable("name")],
    )
    return Table.from_numpy(domain, X, y, metas)


class ProjectionsTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def wait(self, w):
        self.wait_until_finished(w, timeout=60000)

    def pair(self, cloud_class, orange_class, cloud=None, local=None, **settings):
        """The Cloud widget and Orange's after they got the same table."""
        cloud = self.cloud if cloud is None else cloud
        local = self.local if local is None else local
        w, _ = self.run_widget(cloud_class, cloud, **settings)
        assert not w.Error.active, self.messages(w)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stored = {**settings, "__version__": orange_class.settings_version}
            orange = self.create_widget(orange_class, stored_settings=stored)
            self.send_signal(orange.Inputs.data, local, widget=orange)
        return w, orange

    def assert_same_plot(self, w, orange):
        """The same points and anchors, but for the direction of an axis."""
        points, expected = (np.array(widget.get_coordinates_data()) for widget in (w, orange))
        anchors, others = (np.array(widget.get_anchors()[0]) for widget in (w, orange))
        assert w.get_anchors()[1] == orange.get_anchors()[1]
        signs = np.where(np.sum(anchors * others, axis=0) < 0, -1, 1)
        np.testing.assert_allclose(anchors * signs, others, atol=1e-8)
        np.testing.assert_allclose(points * signs[:, None], expected, atol=1e-7)
        return signs

    def assert_same_outputs(self, w, orange):
        """The same rows, columns and components in all outputs."""
        w.commit.now()
        orange.commit.now()
        selected, annotated, components = zip(self.outputs(w), self.outputs(orange), strict=True)
        for cloud, local in (selected, annotated):
            assert (cloud is None) == (local is None)
            if local is not None:
                got = self.rows(cloud)
                assert [(v.name, type(v)) for v in got.domain.variables + got.domain.metas] == [
                    (v.name, type(v)) for v in local.domain.variables + local.domain.metas
                ]
                for var in local.domain.variables + local.domain.metas:
                    a, b = got.get_column(var.name), local.get_column(var.name)
                    if var.is_primitive():
                        assert not var.is_discrete or var.values == got.domain[var.name].values
                        a, b = a.astype(float), b.astype(float)
                        sign = -1 if np.nansum(a * b) < 0 else 1
                        np.testing.assert_allclose(a * sign, b, rtol=1e-7, atol=1e-7)
                    else:
                        assert list(a) == list(b)
        got, expected = components
        assert got.domain.attributes == expected.domain.attributes and got.name == expected.name
        assert got.domain.metas == expected.domain.metas
        assert got.metas.tolist() == expected.metas.tolist()
        signs = np.where(np.sum(got.X * expected.X, axis=1) < 0, -1, 1)
        np.testing.assert_allclose(got.X * signs[:, None], expected.X, atol=1e-9)

    def select(self, w, orange, rectangles):
        """Drag the same rectangles in both plots."""
        for keys, rectangle in rectangles:
            with pressing(keys):
                for widget in (w, orange):
                    widget.graph.select_by_rectangle(QRectF(*rectangle))
            self.wait(w)


GROUPS = [
    (NO_KEY, (-0.4, -0.4, 0.5, 0.5)),
    (SHIFT, (-0.2, -0.2, 0.6, 0.6)),
    (CTRL, (0.1, -0.4, 0.2, 0.3)),
    (ALT, (-0.05, -0.05, 0.2, 0.1)),
]


class TestLinearProjection(ProjectionsTest):
    __test__ = True

    def choose(self, w, orange, names, placement):
        for widget, domain in ((w, self.cloud.domain), (orange, self.local.domain)):
            widget.selected_vars[:] = [domain[name] for name in names]
            widget.controls.placement.buttons[placement].click()
            widget.model_selected.selection_changed.emit()
        self.wait(w)

    def test_placements(self):
        w, orange = self.pair(OWCloudLinearProjection, OWLinearProjection)
        assert [v.name for v in w.selected_vars] == ["a", "b", "c"]
        assert [v.name for v in w.model_selected] == [v.name for v in orange.model_selected]
        for placement in Placement:
            for names in (["a", "b", "c", "m", "day"], ["c", "a"], ["a"]):
                if placement == Placement.PCA:  # Orange's digits get lost beside a time
                    names = [name for name in names if name != "day"]
                self.choose(w, orange, names, placement)
                self.assert_same_plot(w, orange)
                self.assert_same_outputs(w, orange)
        self.choose(w, orange, ["a", "b", "c", "m"], Placement.PCA)
        self.select(w, orange, GROUPS)
        assert w.n_groups == 2
        self.assert_same_outputs(w, orange)

    def test_density(self):
        """The machine's counts are of Orange's points; the rows of a rectangle are Orange's,
        also with another projection, in a reopened workflow and after a replay."""
        with patch.object(projections, "MAX_POINTS", 0):
            w, orange = self.pair(OWCloudLinearProjection, OWLinearProjection)
            self.choose(w, orange, ["a", "c", "m"], Placement.PCA)
            signs = np.sign(np.sum(w.projection.anchors * orange.get_anchors()[0], axis=0))
            assert w._points is None and w.result.rows is None
            x, y = (orange.get_coordinates_data()[i] * signs[i] for i in (0, 1))
            edges = w.to_plot(w.density["x_edges"], w.density["y_edges"])
            expected = np.histogram2d(x, y, [np.linspace(v.min(), v.max(), 101) for v in (x, y)])[0]
            np.testing.assert_allclose([edges[0][0], edges[1][-1]], [x.min(), y.max()])
            assert abs(w.density["counts"] - expected).sum() <= 4  # at the edge of a cell
            kinds = orange.data.Y
            for i, counts in enumerate(w.density["group_counts"]):
                assert counts.sum() == np.count_nonzero(kinds == i)
            if (signs < 0).any():  # drag the same rows
                orange.projection.components_ *= signs[:, None]
                orange.setup_plot()
            self.select(w, orange, GROUPS)
            assert len(w.rectangles) == 4 == len(w.drawn_rectangles()) and w.n_groups == 2
            self.assert_same_outputs(w, orange)
            again, _ = self.reopened(w, self.cloud)
            self.assert_same_outputs(again, orange)
            sizes = w.group_sizes
            self.choose(w, orange, ["a", "b"], Placement.Circular)
            assert w.group_sizes == sizes and not w.drawn_rectangles()
            # A numeric colour: the mean in each cell.
            w.attr_color = self.cloud.domain["b"]
            w.colors_changed()
            self.wait(w)
            means, b = w.density["means"], self.local.get_column("b")
            known = np.isfinite(b) & np.isfinite(self.local.get_column("a"))
            assert np.isclose(np.nansum(means * w.density["counts"]), b[known].sum(), rtol=1e-6)
            w.attr_color = None
            w.colors_changed()
            self.wait(w)
            assert not {"means", "group_counts"} & w.density.keys() and not self.messages(w)
            # A new colour while the projection of other columns isn't there yet.
            w.selected_vars[:] = [self.cloud.domain[name] for name in "cab"]
            w.model_selected.selection_changed.emit()
            w.attr_color = self.cloud.domain["kind"]
            w.colors_changed()
            self.wait(w)
            assert [v.name for v in w.result.variables] == ["c", "a", "b"] and not w.Error.active

    def test_color_regions(self):
        """The regions between the points are Orange's for all of them, where Orange takes
        1,000; those of other points or colours go at once."""
        local = table(1500)
        cloud = self.upload(local)
        w, orange = self.pair(OWCloudLinearProjection, OWLinearProjection, cloud, local)
        graph = w.graph
        w.cb_class_density.click()
        assert graph.density_img is None
        self.process_events(lambda: graph.density_img is not None)
        x, y = graph.scatterplot_item.getData()
        assert len(x) > 1000
        (x0, x1), (y0, y1) = graph.view_box.viewRange()
        rgb = [pen.color().getRgb()[:3] for pen in graph.scatterplot_item.data["pen"]]
        pixels = np.linspace(0, 1, graph.resolution)
        places = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
        expected = compute_density(pixels, pixels, *places, rgb)
        np.testing.assert_array_equal(graph.density_img.image, expected)
        orange.cb_class_density.click()  # where the image is
        shown = [g.density_img.boundingRect() for g in (graph, orange.graph)]
        assert shown[0] == shown[1]
        # A colour chosen before the regions of another one are there.
        for name in ("two", "three"):
            w.attr_color = w.data.domain[name]
            w.colors_changed()
            assert graph.density_img is None
        self.process_events(lambda: graph.density_img is not None)
        image = graph.density_img.image
        w.attr_color = None
        w.colors_changed()
        assert graph.density_img is None and not w.cb_class_density.isEnabled()
        w.attr_color = w.data.domain["three"]
        w.colors_changed()
        self.process_events(lambda: graph.density_img is not None)
        np.testing.assert_array_equal(graph.density_img.image, image)

    def test_many_colors(self):
        """More categories than a density can have are fine for points, as in Orange."""
        with patch.object(projections, "MAX_GROUPS", 3):
            w, orange = self.pair(OWCloudLinearProjection, OWLinearProjection)
            self.choose(w, orange, ["a", "c"], Placement.Circular)
            self.assert_same_plot(w, orange)
            with patch.object(projections, "MAX_POINTS", 0):
                w, outputs = self.run_widget(OWCloudLinearProjection, self.cloud)
                assert w.Error.too_many_groups.is_shown() and w.result is None
                assert outputs[0] is None and w.task is None
                w.attr_color = w.data.domain["two"]
                w.colors_changed()
                self.wait(w)
                assert not w.Error.active and w.density is not None

    def test_unsuitable_target(self):
        """LDA needs three classes: as in Orange, it isn't offered, and a workflow with it
        shows the circular placement."""
        two = self.local[self.local.Y != 3]
        cloud = self.upload(two)
        w, orange = self.pair(
            OWCloudLinearProjection, OWLinearProjection, cloud, two, placement=Placement.LDA
        )
        assert str(w.Information.no_lda) == str(orange.Information.no_lda)
        assert w.placement == Placement.Circular == orange.placement
        self.assert_same_plot(w, orange)

    def test_columns_in_other_tables(self):
        """A model that was trained on the coordinates predicts from the table without them:
        their formulas have the projection's numbers. Equal ones stay equal in a pickle."""
        columns = [self.local.domain[name] for name in ("a", "b", "c")]
        numbers = Projection.of(circular_anchors(3), (1, 1000, 0), (1, 0.01, 0.5))
        data = ProjectedColumns(columns, numbers, ["C-x", "C-y"])(self.local)
        domain = Domain(data.domain.metas[-2:], data.domain.class_vars)
        assert loads(dumps(domain)) == domain and hash(loads(dumps(domain))) == hash(domain)
        model = LogisticRegressionLearner()(data.transform(domain))
        np.testing.assert_allclose(
            model(self.local, model.Probs), model(data.transform(domain), model.Probs)
        )


class TestRadviz(ProjectionsTest):
    __test__ = True

    def choose(self, w, orange):
        """Columns of numbers and one with two categories, without the times."""
        for widget, domain in ((w, self.cloud.domain), (orange, self.local.domain)):
            widget.selected_vars[:] = [domain[name] for name in ("two", "a", "m", "b")]
            widget.model_selected.selection_changed.emit()
        self.wait(w)

    def test_radviz(self):
        w, orange = self.pair(OWCloudRadviz, OWRadviz)
        assert [v.name for v in w.selected_vars] == [v.name for v in orange.selected_vars]
        assert [v.name for v in w.model_selected] == [v.name for v in orange.model_selected]
        assert w.Warning.removed_vars.is_shown() and orange.Warning.removed_vars.is_shown()
        self.choose(w, orange)
        self.assert_same_plot(w, orange)
        self.assert_same_outputs(w, orange)
        for widget in (w, orange):  # an anchor is dragged and dropped beside the circle
            widget.graph.view_box.moved.emit(1, 0.3, -0.2)
            widget.graph.view_box.finished.emit(1, 0.6, -0.5)
        self.assert_same_plot(w, orange)
        self.select(w, orange, GROUPS)
        self.assert_same_outputs(w, orange)
        assert w.graph.closest_draggable_item(w.graph.anchor_items[1].pos()) == 1

    def test_dragging_in_density(self):
        """A dropped anchor gives new counts of all rows."""
        with patch.object(projections, "MAX_POINTS", 0):
            w, orange = self.pair(OWCloudRadviz, OWRadviz)
            self.choose(w, orange)
            before = w.density["counts"]
            for widget in (w, orange):
                widget.graph.view_box.moved.emit(1, 0.3, -0.2)
            assert w.task is None and w.density["counts"] is before
            for widget in (w, orange):
                widget.graph.view_box.finished.emit(1, 0.6, -0.5)
            self.wait(w)
            x, y = orange.get_coordinates_data()
            low, high = w.plot_corners()
            np.testing.assert_allclose([*low, *high], [x.min(), y.min(), x.max(), y.max()])
            assert w.density["counts"].sum() == len(x)
            assert not np.array_equal(w.density["counts"], before)

    def test_all_rows_at_one_place(self):
        """Orange doesn't normalize times, so they pull all rows to their anchor. A density
        shows them there too, large enough to see."""
        with patch.object(projections, "MAX_POINTS", 0):
            w, orange = self.pair(OWCloudRadviz, OWRadviz)
            low, high = w.plot_corners()
            assert max(np.subtract(high, low)) < 1e-6
            (image,) = [i for i in w.graph.plot_widget.items() if isinstance(i, ImageItem)]
            place = image.mapRectToParent(image.boundingRect())
            assert place.contains(orange.get_coordinates_data()[0][0], low[1])
            assert place.width() > 0.01 < place.height()


class TestFreeViz(ProjectionsTest):
    __test__ = True

    def optimize(self, w, orange=None):
        for widget in (w, orange) if orange else (w,):
            widget.run_button.click()
        self.wait(w)
        if orange:
            self.wait_until_finished(orange, timeout=60000)

    def test_freeviz(self):
        for target, settings in (("kind", {}), ("number", {}), ("kind", {"balance": True})):
            local = table(80, target=target)
            settings = {**settings, "initialization": 1} if settings else {}
            w, orange = self.pair(OWCloudFreeViz, OWFreeViz, self.upload(local), local, **settings)
            assert w.Warning.removed_features.is_shown()
            self.assert_same_plot(w, orange)
            self.assert_same_outputs(w, orange)
            self.optimize(w, orange)
            assert w.run_button.text() == "Start" and w._state.done and w._state.every_pair
            assert w._state.moved < 1e-3 and w.iterations_label.text().endswith("rest")
            self.assert_same_optimized(w, orange)

    def assert_same_optimized(self, w, orange):
        got, expected = (np.array(widget.get_anchors()[0]) for widget in (w, orange))
        np.testing.assert_allclose(got, expected, atol=1e-4)
        (*_, got), (*_, expected) = self.outputs(w), self.outputs(orange)
        np.testing.assert_allclose(got.X, expected.X, atol=1e-4)

    def test_stop_and_move(self):
        """Stop keeps the last anchors, which go on; an anchor that is moved is where the
        next optimization begins, as in Orange."""
        for name in ("FIRST_SECONDS", "MOST_SECONDS"):
            shorter = patch.object(owcloudfreeviz, name, 0.02)
            shorter.start()
            self.addCleanup(shorter.stop)
        w, orange = self.pair(OWCloudFreeViz, OWFreeViz)
        w.run_button.click()
        assert w.run_button.text() == "Stop" and not w.can_move_anchors()
        self.process_events(lambda: w._state is not None)
        w.run_button.click()
        assert w.task is None and w.run_button.text() == "Resume" and w.up_to_date
        assert w._state.iteration and not np.allclose(w.projection.anchors, circular_anchors(6))
        selected, annotated, components = self.outputs(w)
        np.testing.assert_array_equal(components.X, w.projection.components)
        self.optimize(w, orange)
        self.assert_same_optimized(w, orange)
        for widget in (w, orange):
            widget.graph.view_box.finished.emit(2, -0.9, 0.4)
        moved, began, shown = w.projection, [], []

        def run(task, table_id, params, progress=None):
            began.append(params)
            shown.append(progress)
            return projections.run_project_job(task, table_id, params, progress)

        with patch.object(owcloudfreeviz, "run_project_job", run):
            self.optimize(w, orange)
        assert moved.anchors[2].tolist() == [-0.9, 0.4]
        assert began[0].start == moved and began[0].iteration == 0
        assert shown[0] == 0 and 0.7 < max(shown) < 1  # the progress bar
        self.assert_same_optimized(w, orange)
        # Other first anchors, while it runs and then stopped before the first job's end.
        w.run_button.click()
        w.initialization = 1
        w.controls.initialization.activated.emit(1)
        w.run_button.click()
        self.wait(w)
        assert np.array_equal(w.projection.anchors, FreeViz.init_random(6, 2)) and w._state is None

    def test_stop_with_another_color(self):
        """Stop before the optimization has answered for a new colour: it is counted then."""
        with patch.object(projections, "MAX_POINTS", 0):
            w, _ = self.run_widget(OWCloudFreeViz, self.cloud)
            w.run_button.click()
            w.attr_color = w.data.domain["two"]
            w.colors_changed()
            w.run_button.click()
            assert not w.is_optimizing and not w.up_to_date
            self.wait(w)
            assert len(w.density["group_counts"]) == 2 and w.up_to_date

    def test_refused(self):
        """What Orange refuses, with its words; those about all rows come from the machine."""
        one = self.local[self.local.Y == 1]
        without = self.local.transform(Domain(self.local.domain.attributes))
        for local in (one, without, table(4)):
            w, _ = self.run_widget(OWCloudFreeViz, self.upload(local))
            orange = self.create_widget(OWFreeViz)
            self.send_signal(orange.Inputs.data, local, widget=orange)
            self.wait_until_finished(w)
            got, expected = (["".join(str(m)) for m in o.Error.active] for o in (w, orange))
            assert got == expected and len(got) == 1

    def test_sparse(self):
        """Orange's widgets refuse sparse data; the Cloud ones project its values."""
        columns = [self.local.domain[name] for name in ("a", "b", "c")]
        dense = self.local.transform(Domain(columns, self.local.domain.class_var))
        dense = dense[np.isfinite(dense.X).all(axis=1)]
        sparse = dense.to_sparse()
        assert sparse.is_sparse()
        for cls, options in (
            (OWCloudFreeViz, {}),
            (OWCloudLinearProjection, {"placement": Placement.LDA}),
        ):
            found = []
            for local in (dense, sparse):
                w, _ = self.run_widget(cls, self.upload(local), **options)
                if cls is OWCloudFreeViz:
                    self.optimize(w)
                assert not w.Error.active, self.messages(w)
                found.append((w.projection.anchors, *w.get_coordinates_data()))
            for a, b in zip(*found, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-12)

    def test_many_rows(self):
        """The forces between far groups come from series: the same anchors as with those
        between each two rows, for few and many classes, numbers and gravity."""
        rng, results = np.random.default_rng(0), []
        X = rng.normal(size=(1500, 4))
        X[:, 0] += np.arange(1500) % 3
        X[:300] = np.round(X[:300])  # rows at the same place
        X = (X - X.mean(axis=0)) / np.ptp(X, axis=0)
        cases = [(3, True, None), (8, True, None), (3, True, 1.0), (0, False, None)]
        with ThreadPoolExecutor(2) as threads:
            for n_classes, discrete, gravity in cases:
                y = X[:, 0] * 9 if not discrete else (np.arange(1500) % n_classes).astype(float)
                for every_pair in (10_000, 0):
                    with patch.object(pair_forces, "EVERY_PAIR", every_pair):
                        forces = pair_forces.PairForces(y, discrete, threads)
                        anchors = circular_anchors(4)
                        z = X @ anchors
                        force = forces(z[:, 0] + 1j * z[:, 1], gravity)
                        results.append(X.T @ np.column_stack([force.real, force.imag]))
                exact, series = results[-2:]
                with np.errstate(all="ignore"):
                    expected = FreeViz.freeviz_gradient(
                        X, y, z, gravity=gravity, is_class_discrete=discrete
                    )
                scale = np.abs(expected).max()
                np.testing.assert_allclose(exact / scale, expected / scale, atol=1e-11)
                np.testing.assert_allclose(series / scale, expected / scale, atol=1e-4)
                assert not np.array_equal(series, exact)  # it did use them


def test_outliers():
    """Values that are far from the others make groups that are near all others. Their forces
    take longer, but not more memory, are as exact, the same with any number of threads, and
    can be stopped."""
    rng, n = np.random.default_rng(0), 5000
    y = rng.integers(0, 2, n).astype(float)
    points = rng.normal(size=n) + 1j * rng.normal(size=n)
    far_out = np.where(np.arange(n) % 500 == 0, points * 1e4, points)
    peaks, check = [], Mock()
    with (
        ThreadPoolExecutor(1) as one,
        ThreadPoolExecutor(3) as three,
        patch.object(pair_forces, "EVERY_PAIR", 0),
        patch.object(pair_forces, "POINT_PAIRS_AT_ONCE", 10_000),
        patch.object(pair_forces, "GROUP_PAIRS_AT_ONCE", 500),
        patch.object(pair_forces, "SUMMED_AT_ONCE", 100),
    ):
        forces = pair_forces.PairForces(y, True, one, check)
        for some in (points, far_out):
            tracemalloc.start()
            try:
                found = forces(some, 1.0)
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        assert peaks[1] < 1.2 * peaks[0]
        assert np.array_equal(found, pair_forces.PairForces(y, True, three)(far_out, 1.0))
        with patch.object(pair_forces, "EVERY_PAIR", n):
            exact = pair_forces.PairForces(y, True, three)(far_out, 1.0)
        np.testing.assert_allclose(found, exact, atol=1e-4 * np.abs(exact).max())
        check.side_effect = [None] * 100 + [JobCancelled()]
        with pytest.raises(JobCancelled):
            forces(far_out, 1.0)


def job(operation, data, **params):
    """The values of a job on ``data``."""
    store = WorkerStore()
    store.tables["t"] = data
    return operation(JobContext("j", "kind", {"data": "t"}, params, {}, store))


def test_nothing_to_project():
    """A table without rows, or without values, is refused in words that a user understands."""
    data = table()
    for empty in (data[:0], data[np.isnan(data.X[:, 0])]):
        for method in ("pca", "radviz"):
            with pytest.raises(OperationError, match="^No projection due to no valid data$"):
                job(project.project, empty, method=method, columns=[0])


def test_memory():
    """The machine refuses what doesn't fit, and names the way out."""
    params = ProjectParams(method="pca", columns=[*range(8)])
    with patch.object(project, "make_room", lambda ctx, needed: 10**9):
        project._check_memory(None, 10**6, params)
        params.method = "freeviz"  # 1.25 GB, and 50 MB for each thread
        with pytest.raises(OperationError, match="larger machine") as e:
            project._check_memory(None, 10**6, params)
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE


class TestRankings(ProjectionsTest):
    """ "Suggest Features" gives Orange's scores, of all rows, in Orange's order."""

    __test__ = True

    def rank(self, w):
        """Runs the dialog's ranking; the combinations with their scores."""
        w.vizrank_dialog.start_computation()
        self.process_events(lambda: w.vizrank_dialog.run_state.state == RunState.Done, 60000)
        dialog = w.vizrank_dialog
        rows = [dialog.rank_model.index(i, 0) for i in range(dialog.rank_model.rowCount())]
        names = [tuple(v.name for v in row.data(dialog._AttrRole)) for row in rows]
        return dict(zip(names, dialog.scores, strict=True))

    def assert_same_ranking(self, w, orange):
        got, expected = self.rank(w), self.rank(orange)
        assert got.keys() == expected.keys() and len(got) > 3
        np.testing.assert_allclose(
            [got[names] for names in expected], [*expected.values()], rtol=1e-9
        )
        assert w.vizrank_dialog.n_skipped == 0

    def test_linear_projection(self):
        settings = {"n_attrs_vizrank": 4}
        for placement in Placement:
            w, orange = self.pair(
                OWCloudLinearProjection, OWLinearProjection, placement=placement, **settings
            )
            if placement != Placement.LDA:
                self.assert_same_ranking(w, orange)
                continue
            # LDA fails with the constant column, and Orange's ranking stops there. The others
            # have Orange's scores, and the dialog says why some have none.
            got, dialog, n_failed = self.rank(w), orange.vizrank_dialog, 0
            for state in dialog.state_generator():
                names = tuple(dialog.attr_order[i].name for i in state)
                try:
                    expected = dialog.compute_score(state)
                except np.linalg.LinAlgError:
                    n_failed += 1
                else:
                    np.testing.assert_allclose(got.pop(names), expected, rtol=1e-9)
            assert not got and w.vizrank_dialog.n_skipped == n_failed > 3
            message = w.vizrank_dialog.message.text()
            assert message.startswith(f"Not scored: {n_failed} (LDA fails")
        w.vizrankSelectionChanged.emit([self.cloud.domain[name] for name in "abc"])
        self.wait(w)
        assert [v.name for v in w.result.variables] == ["a", "b", "c"]

    def test_radviz(self):
        domain = self.local.domain
        local = self.local.transform(
            Domain(domain.attributes[:3], domain.class_var, domain.metas[:1])
        )
        w, orange = self.pair(OWCloudRadviz, OWRadviz, self.upload(local), local, n_attrs_vizrank=4)
        self.assert_same_ranking(w, orange)

    def test_many_rows_at_one_place(self):
        """Which of the rows at a place are neighbours decides the score. Of many rows, they are
        looked for once for each place, not for each row, and are the ones that Orange finds."""
        rng = np.random.default_rng(4)
        X = rng.integers(0, 3, (400, 4)).astype(float)
        X[(X == 0).sum(axis=1) > 2, :2] = 1  # Orange's Radviz leaves rows of zeros to chance
        X[rng.random(X.shape) < 0.03] = np.nan
        asked, look = [], KNeighborsMixin.kneighbors

        def kneighbors(self, X=None, *args, **kwargs):
            asked.append(self.n_samples_fit_ if X is None else len(X))
            return look(self, X, *args, **kwargs)

        params = {"color": 4, "least": 3, "most": 3, "seconds": 60}
        for var in (DiscreteVariable("y", values=("p", "q", "r")), ContinuousVariable("y")):
            y = rng.integers(0, 3, 400) + (0 if var.is_discrete else rng.normal(size=400))
            data = Table.from_numpy(Domain([ContinuousVariable(c) for c in "abcd"], var), X, y)
            for plot, cls in (("linear_projection", OWLinearProjection), ("radviz", OWRadviz)):
                orange = self.create_widget(cls, stored_settings={"n_attrs_vizrank": 3})
                self.send_signal(orange.Inputs.data, data, widget=orange)
                dialog = orange.vizrank_dialog
                expected = [dialog.compute_score(state) for state in dialog.state_generator()]
                params["columns"] = [data.domain.index(var) for var in dialog.attr_order]
                with (
                    patch.object(projection_scores, "FEW_ROWS", 0),
                    patch.object(KNeighborsMixin, "kneighbors", kneighbors),
                ):
                    got = job(plot_scores.score_plots, data, plot=plot, **params)["scores"]
                np.testing.assert_allclose(got, expected, rtol=1e-12)
                assert len(expected) == 4 and max(asked) <= 27

    def test_without_a_score(self):
        """A combination that can't be scored has a reason, and the others have scores."""
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(60, 4)), np.arange(60) % 3
        X[y == 2, 3] = np.nan  # two classes are left where the fourth column has values
        pairs = np.arange(60) // 2
        columns = [ContinuousVariable(name) for name in "abcd"]
        params = {"columns": [0, 1, 2, 3], "color": 4, "least": 3, "most": 3, "seconds": 60}
        for plot, classes, failed, reason in (
            ("linear_projection", y, [False, True, True, True], projection_scores.FEW_CLASSES),
            ("radviz", pairs, [True] * 4, projection_scores.SMALL_CLASSES),
        ):
            var = DiscreteVariable("y", values=[str(i) for i in range(classes.max() + 1)])
            data = Table.from_numpy(Domain(columns, var), X, classes)
            result = job(plot_scores.score_plots, data, plot=plot, placement="lda", **params)
            assert [score is None for score in result["scores"]] == failed
            assert result["failed"] == {reason: sum(failed)}


if __name__ == "__main__":
    pytest.main([__file__])
