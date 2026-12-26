"""Cloud Self-Organizing Map: the map, its colours and the outputs are Orange's; the batch
algorithm finds as good a map; what doesn't change the map doesn't train it again; and work that
is too large or too long is refused before it starts.
"""

import tracemalloc
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QKeyEvent
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, TimeVariable
from Orange.widgets.unsupervised.owsom import OWSOM, PieChart
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.self_organizing_map import MapGrid
from orangecontrib.cloud.server.ops import batch_som, parallel, prepared_rows, som
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import finding
from orangecontrib.cloud.widgets.map_view import MapView
from orangecontrib.cloud.widgets.owcloudselforganizingmap import (
    RANDOM,
    REPLICABLE,
    OWCloudSelfOrganizingMap,
)
from orangecontrib.cloud.widgets.task import CloudTask

NEW = ["Selected", "som_cell", "som_row", "som_col", "som_error"]


def table(n_rows=150):
    """Categories, missing values and texts, a column with a single value, and round numbers and
    times, which can be the limits of ranges."""
    data = small_table(n_rows)
    more = [ContinuousVariable(name) for name in ("a", "b", "same")]
    attributes = [*more, data.domain["z"], data.domain["kind"]]
    X = np.random.default_rng(1).normal(size=(n_rows, 3)) * [1, 100, 0]
    X[::9, 0] = np.nan
    steps = np.random.default_rng(2).choice([*range(5), np.nan], n_rows)
    metas = np.column_stack([data.metas, steps, steps * 86400])
    more = [ContinuousVariable("steps"), TimeVariable("days", have_date=1)]
    domain = Domain(attributes, data.domain.class_vars, [*data.domain.metas, *more])
    return Table.from_numpy(domain, np.column_stack([X, data.X[:, [1, 4]]]), data.Y, metas)


def drawn(shapes):
    """Where each shape is, how large, and in which colours."""
    found = {}
    for shape in shapes:
        place = round(shape.pos().x(), 3), round(shape.pos().y(), 3)
        if isinstance(shape, PieChart):
            look = [(c.name(), round(d, 6)) for c, d in zip(shape.colors, shape.dist) if d]  # noqa: B905
        else:
            look = shape.color.name(), round(float(shape.proportion), 6)
        found[place] = round(float(shape.r), 6), look
    return found


class TestCloudSelfOrganizingMap(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def orange(self, data, **settings):
        w = self.create_widget(OWSOM, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.process_events(lambda: w._optimizer_thread is None, timeout=60000)
        return w

    def assert_same_table(self, cloud, local, hexagonal):
        """The same rows, with Orange's new columns."""
        got = self.rows(cloud)
        roles = [
            [[(var.name, type(var), var.is_discrete and var.values) for var in part]
             for part in (domain.attributes, domain.class_vars, domain.metas)]
            for domain in (cloud.domain, got.domain, local.domain)
        ]  # fmt: skip
        assert roles[0] == roles[1] == roles[2]
        assert len(got) == len(local) == cloud.ref.n_rows
        for name in (*(var.name for var in local.domain.variables), *NEW):
            expected = local.get_column(name)
            if name == "som_cell" and hexagonal:
                # Orange has the next cell for some rows.
                cells = np.array(got.domain[name].values)[got.get_column(name).astype(int)]
                places = zip(local.get_column("som_row"), local.get_column("som_col"), strict=True)
                assert cells.tolist() == [f"r{int(y)}c{int(x)}" for y, x in places]
            else:
                np.testing.assert_allclose(got.get_column(name), expected, atol=1e-12)

    def test_same_as_orange(self):
        """The map, its colours, and the outputs with a selection in groups."""
        no_class = self.local.transform(Domain(self.local.domain.attributes))
        for hexagonal, local, more in (
            (1, self.local, {}),
            (0, no_class, {"auto_dimension": False, "size_x": 15, "size_y": 5}),
        ):
            settings = {"hexagonal": hexagonal, "initialization": REPLICABLE, **more}
            cloud = self.cloud if local is self.local else self.upload(local)
            w, outputs = self.run_widget(OWCloudSelfOrganizingMap, cloud, **settings)
            orange = self.orange(local, **settings)
            assert self.messages(w) == {
                "SOM ignores categorical variables.",
                "17 data instances with undefined value(s) are not shown.",
            }
            assert outputs[0] is None and (w.size_x, w.size_y) == (orange.size_x, orange.size_y)
            self.assert_same_table(outputs[1], self.outputs(orange)[1], hexagonal)
            picked = np.zeros((w.size_x, w.size_y), dtype=bool)
            picked[1:3, 1:3] = True
            for action, moved in (
                (MapView.SelectionSet, 0),
                (MapView.SelectionNewGroup, 4),
                (MapView.SelectionAddToGroup, 3),
                (MapView.SelectionRemove, 1),
            ):
                cells = np.roll(picked, moved, axis=0)
                w.view.selection_changed.emit(cells, action)
                orange.on_selection_change(cells, action)
                if action in (MapView.SelectionSet, MapView.SelectionRemove):
                    for found, expected in zip(self.outputs(w), self.outputs(orange), strict=True):
                        self.assert_same_table(found, expected, hexagonal)
            n_selected = len(self.outputs(orange)[0])
            assert w.selection_label.text() == f"{n_selected} rows selected"
            self.check_colors(w, orange)
            w.send_report()

    def check_colors(self, w, orange):
        """The colours for each kind of column, as circles and as pie charts."""
        combo, same = w.controls.attr_color, drawn(w.view.shapes.values())
        assert same == drawn(orange.elements.childItems())
        metas = [name for name in ("steps", "days") if name in orange.data.domain]
        for name in ("kind", "b", "a", "same", *metas):
            combo.setCurrentIndex([str(var) for var in combo.model()].index(name))
            combo.activated.emit(combo.currentIndex())
            self.wait_until_finished(w)
            orange.attr_color = orange.data.domain[name]
            orange.on_attr_color_change()
            names = [name for name, _ in w.view.legend_names]
            if name in ("b", "a", "steps"):
                assert names == orange._bin_names()
            elif name == "days":  # Orange leaves out the last one
                assert names[:-2] == orange._bin_names()[:-1] and names[-1].startswith("≥ ")
                assert len(names) == w.result.stats["colors"].n_values
            for pies in (False, True):
                for widget in (w, orange):
                    if widget.pie_charts != pies:
                        widget.controls.pie_charts.click()
                found = drawn(w.view.shapes.values())
                expected = drawn(orange.elements.childItems())
                if name in ("kind", *metas) and not pies:
                    # Orange gives a cell without values the first colour.
                    gray = {at: look for at, look in found.items() if look[1][0] == "#808080"}
                    assert (gray or name != "kind") and gray.keys() <= expected.keys()
                    expected |= gray
                assert found == expected and found != same, name
                shown = w.Warning.missing_colors.is_shown()
                assert shown == orange.Warning.missing_colors.is_shown()

    def test_trains_only_when_told(self):
        """The colours and the selection need no new map; other settings wait for Start."""
        jobs, wait = [], CloudTask.wait_for_job

        def wait_for_job(task, job, **kwargs):
            jobs.append(job.kind)
            return wait(task, job, **kwargs)

        with patch.object(CloudTask, "wait_for_job", wait_for_job):
            w, _ = self.run_widget(OWCloudSelfOrganizingMap, self.cloud, initialization=RANDOM)
            assert jobs == [JobKind.SOM, JobKind.SOM_COLORS]
            first, seed = w.found.object_id, w.seed
            for _ in range(2):  # the arrow keys move a selected cell
                key = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Down, Qt.KeyboardModifier(0))
                w.view.keyPressEvent(key)
            assert w.selection == (w.found.key, [(w.view.grid.number(0, 1), 1)])
            w.controls.size_by_instances.click()
            w.shape_combo.setCurrentIndex(1)
            w.shape_combo.activated.emit(1)
            assert w.Information.modified.is_shown()
            w.attr_color = None
            w._color_changed()
            self.wait_until_finished(w)
            assert jobs[2:] == [] and w.view.grid.hexagonal and w.Information.modified.is_shown()
            expected = self.rows(self.outputs(w)[1])

            w.shape_combo.setCurrentIndex(0)
            w.shape_combo.activated.emit(0)
            assert not w.Information.modified.is_shown()
            # The opened workflow has the same map, with its selection.
            again, outputs = self.reopened(w, self.cloud)
            assert again.seed == w.seed and again.selection == w.selection
            for name in NEW:
                found = self.rows(outputs[1]).get_column(name)
                np.testing.assert_array_equal(found, expected.get_column(name))

            w.run_button.click()
            assert w.run_button.text() == "Stop"
            task, w.attr_color = w.task, self.cloud.domain["b"]
            w._color_changed()  # waits for the map
            assert w.task is task
            self.wait_until_finished(w)
            self.process_events(lambda: w.result.stats["color"] is w.attr_color)
            assert w.seed != seed and w.found.object_id != first and not w.selection
            with pytest.raises(CloudNotFoundError):
                self.client.get_object(first)

            w.run_button.click()
            w.run_button.click()
            assert w.Information.stopped.is_shown() and w.run_button.text() == "Start"
            assert self.outputs(w) == [None, None] and not w.view.shapes
            w._color_changed()
            assert w.task is None  # it is still stopped

    def test_gone(self):
        """The outputs are made again from the map, but not after the next one replaced it. A map
        that the machine has lost is trained again."""
        w, (_, out) = self.run_widget(OWCloudSelfOrganizingMap, self.cloud)
        expected = self.rows(out).metas[:, -4:]
        self.client.delete_table(resolve(out, self.client, self.machine_id))
        np.testing.assert_array_equal(self.rows(out).metas[:, -4:], expected)
        first = w.found
        self.client.delete_table(resolve(out, self.client, self.machine_id))
        self.client.delete_object(first.object_id)
        with pytest.raises(Exception, match="Train it again with Cloud Self-Organizing Map"):
            self.rows(out)
        w.attr_color = None
        w._color_changed()
        self.wait_until_finished(w)
        assert w.found.key == first.key and w.found.object_id != first.object_id
        np.testing.assert_array_equal(self.rows(self.outputs(w)[1]).metas[:, -4:], expected)

    def test_batch(self):
        """The widget says how long it takes and that the map isn't Orange's, or why there is
        none. A sparse table always gets the batch algorithm."""
        sparse = self.upload(blobs(200).to_sparse())
        with (
            patch.object(finding, "LONG_RUNTIME", 0.0),
            patch.object(
                OWCloudSelfOrganizingMap,
                "on_partial_result",
                autospec=True,
                side_effect=OWCloudSelfOrganizingMap.on_partial_result,
            ) as says,
        ):
            w, (_, out) = self.run_widget(OWCloudSelfOrganizingMap, sparse)
        told = [call.args[1] for call in says.call_args_list]
        assert told == [None, "Training the map with 200 rows takes about a minute", w.found]
        assert w.Information.batch.is_shown() and len(self.rows(out)) == 200
        assert not self.messages(w)
        self.send_signal(w.Inputs.data, self.upload(self.local[9:11]), widget=w)
        self.wait_until_finished(w)
        assert "at least two data rows" in str(w.Error.cloud_error)
        assert self.outputs(w) == [None, None] and not w.view.shapes
        assert w.run_button.text() == "Start" and not w.Information.batch.is_shown()

    def test_new_data(self):
        """It has no selection, also if it has as many rows; and what the user should know."""
        w, _ = self.run_widget(OWCloudSelfOrganizingMap, self.cloud)
        w.view.selection_changed.emit(np.ones((w.size_x, w.size_y), dtype=bool), 0)
        assert w.selection and self.outputs(w)[0] is not None
        domain = Domain(self.local.domain.attributes[:1], self.local.domain.class_vars)
        rows = w.found.values["rows"]
        self.send_signal(w.Inputs.data, self.upload(self.local.transform(domain)), widget=w)
        self.wait_until_finished(w)
        assert self.messages(w) == {
            "Data contains a single numeric column.",
            "17 data instances with undefined value(s) are not shown.",
        }
        assert w.found.values["rows"] == rows
        assert not w.selection and self.outputs(w)[0] is None
        domain = Domain(self.local.domain.attributes[-1:])
        self.send_signal(w.Inputs.data, self.upload(self.local.transform(domain)), widget=w)
        assert self.messages(w) == {"Data contains no numeric columns."} and w.task is None
        assert not w.run_button.isEnabled() and not w.view.shapes


def job(kind, inputs, cancel=lambda: None, **params):
    """The values and the object of a job."""
    store = WorkerStore()
    store.tables["data"] = inputs["data"]
    if "map" in inputs:
        store.objects["map"] = inputs["map"]
    ctx = JobContext("j", kind, {name: name for name in inputs}, params, {}, store)
    with patch.object(JobContext, "check_cancelled", lambda _: cancel()):
        values = getattr(som, kind)(ctx)
    return values, next((store.objects[info.id] for info in ctx.objects.values()), None)


def blobs(n_rows=2000, n_columns=4):
    rng = np.random.default_rng(0)
    centers = 5 * rng.random((5, n_columns))[np.arange(n_rows) % 5]
    domain = Domain([ContinuousVariable(f"x{i}") for i in range(n_columns)])
    return Table.from_numpy(domain, rng.normal(size=(n_rows, n_columns)) + centers)


@pytest.mark.parametrize("hexagonal", [True, False])
@pytest.mark.parametrize("initialization", ["pca", "random"])
def test_batch_algorithm(hexagonal, initialization):
    """It finds as good a map as Orange's: the rows are as near to their cells, also in one that
    isn't square, and whatever finds the cells."""
    data = blobs()
    params = {"hexagonal": hexagonal, "initialization": initialization, "size_x": 10, "size_y": 12}
    values, orange = job("som", {"data": data}, **params)
    assert not values["batch"]
    with patch.object(som, "ORANGE_WORK", 0):
        for columns in (batch_som.TREE_COLUMNS, 0):
            with patch.object(batch_som, "TREE_COLUMNS", columns):
                values, batch = job("som", {"data": data}, **params)
            assert values["batch"] and sum(values["counts"]) == 2000
            assert batch.errors.mean() < 1.1 * orange.errors.mean()


def test_nearest_cells():
    """Each way to find them, for a map of random rows."""
    data, grid = blobs(500, 6), MapGrid(5, 7, True)
    X = (data.X - data.X.min(axis=0)) / np.ptp(data.X, axis=0)
    weights = X[: grid.n_cells]
    expected = ((X[:, None] - weights) ** 2).sum(axis=2).min(axis=1)
    sparse = Table.from_numpy(data.domain, X).to_sparse()
    for table, columns in ((data, 12), (data, 0), (sparse, 12)):
        with patch.object(batch_som, "TREE_COLUMNS", columns):
            rows = batch_som.ScaledRows(table, lambda *_: None)
            training = batch_som.BatchMap(rows, grid, 2)
            _, errors = training.cells_of_rows(weights, lambda *_: None)
        np.testing.assert_allclose(errors, expected, atol=1e-6)


@pytest.mark.parametrize("sparse, columns", [(False, 5), (False, 20), (True, 20)])
def test_memory(sparse, columns):
    """The training needs at most the memory that the job checks, also in the first passes, which
    use few cells, and for the products of sparse rows."""
    data, grid = blobs(20_000, columns), MapGrid(40, 40, True)
    with (
        patch.object(batch_som, "SMOOTHED_AT_ONCE", 2**10),
        patch.object(batch_som, "PRODUCTS_AT_ONCE", 2**18),
        patch.object(batch_som, "ROWS_AT_ONCE", 128),
        patch.object(batch_som, "VALUES_AT_ONCE", 2**17 if sparse else 2**14),
    ):
        rows = batch_som.ScaledRows(data.to_sparse() if sparse else data, lambda *_: None)
        training = batch_som.BatchMap(rows, grid, 4)
        tracemalloc.start()
        weights = training.start(True, 0)
        weights = training.train(weights, lambda _: lambda *_: None)
        training.cells_of_rows(weights, lambda *_: None)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        checked = batch_som.training_bytes(rows, grid, 4)
    assert peak < checked, (peak, checked)


@pytest.mark.parametrize("hexagonal", [True, False])
def test_mean_of_the_cells_near(hexagonal):
    """After a pass, each cell has the mean of all rows, weighted by the Gaussian."""
    grid = MapGrid(7, 9, hexagonal)
    rows = batch_som.ScaledRows(blobs(50, 3), lambda *_: None)
    training = batch_som.BatchMap(rows, grid, 2)
    x, y = grid.places()
    places = np.column_stack([x + hexagonal * (y % 2) / 2, y * (0.75**0.5 if hexagonal else 1)])
    rng, n_cells = np.random.default_rng(0), grid.n_cells
    for i in (5, batch_som.PASSES - 1):
        used = training.used[i]
        weights = rng.random((len(used), 3))
        counts = rng.integers(0, 3, len(used)).astype(float)
        moved = training._moved(
            weights, np.column_stack([weights * counts[:, None], counts]), i, np.arange(n_cells)
        )
        far = ((places[:, None] - places[used]) ** 2).sum(axis=2) / training.widths[i] ** 2
        near = np.exp(-far / 2) * counts
        np.testing.assert_allclose(moved, near @ weights / near.sum(axis=1, keepdims=True))
    for size in ((5, 100), (100, 5), (10, 12), (71, 71)):
        training = batch_som.BatchMap(rows, MapGrid(*size, hexagonal), 2)
        x, y = training.grid.places()
        for used in training.used:  # with a single one, the others there would all be equal
            assert len(set(x[used])) > 1 and len(set(y[used])) > 1


def test_copies_of_sparse_rows():
    """The machine's memory is checked before a sparse table is copied, and one with only numeric
    columns, whose values are stored row by row, isn't."""
    dense = blobs(200)
    sparse = Table.from_numpy(dense.domain, sp.csr_matrix(dense.X))
    assert batch_som.copied_bytes(dense) == batch_som.copied_bytes(sparse) == 0
    assert batch_som.ScaledRows(sparse, lambda *_: None).X is sparse.X
    assert batch_som.copied_bytes(dense.to_sparse()) > 8 * dense.X.size  # column by column
    kind = DiscreteVariable("kind", values=("a", "b"), sparse=True)
    mixed = Table.from_numpy(Domain([*sparse.domain.attributes[1:], kind]), sparse.X)
    with (
        patch.object(prepared_rows, "make_room", lambda ctx, needed: needed - 1),
        patch.object(som, "ScaledRows", None),
        pytest.raises(OperationError, match="with 3 numeric columns needs about"),
    ):
        job("som", {"data": mixed})


def test_refused():
    data = blobs(40, 3)
    text = data.transform(Domain([]))
    for wrong, message in ((text, "no numeric columns"), (data[:1], "at least two data rows")):
        with pytest.raises(OperationError, match=message):
            job("som", {"data": wrong})
    with (
        patch.object(som, "training_bytes", lambda *_: 2**60),
        pytest.raises(OperationError, match="a smaller map or fewer columns"),
    ):
        job("som", {"data": data})
    with patch.object(som, "ORANGE_WORK", 0):
        values, found = job("som", {"data": data}, most_seconds=0)
        assert found is None and sorted(values) == ["expected_seconds", "rows"]
        with (
            patch.object(parallel, "MOST_SECONDS", 0.0),
            pytest.raises(OperationError, match="Training a map with .* would take .* for 40 rows"),
        ):
            job("som", {"data": data})
    _, trained = job("som", {"data": data})
    near = Domain(data.domain.attributes, None, [TimeVariable("time")])
    near = Table.from_numpy(near, data.X, None, np.linspace(0, 1, 40)[:, None])
    for column, table, message in (
        (-1, near, "too close to each other"),
        (3, data, "no column 3"),
        (0, data[:9], "made of 40 rows"),
    ):
        with pytest.raises(OperationError, match=message):
            job("som_colors", {"data": table, "map": trained}, column=column)


@pytest.mark.parametrize("work", [0, som.ORANGE_WORK], ids=["batch", "orange"])
def test_cancelled(work):
    """A cancelled job ends while it computes, at the next look."""
    computing = []

    def progress(ctx, fraction, status=""):
        if 0.1 < fraction < 0.9:
            computing.append(fraction)

    def cancel():
        if computing:
            raise JobCancelled()

    with (
        patch.object(JobContext, "progress", progress),
        patch.object(som, "ORANGE_WORK", work),
        pytest.raises(JobCancelled),
    ):
        job("som", {"data": blobs(300, 3)}, cancel)
    assert len(computing) == 1
