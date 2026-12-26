"""Cloud Distance Matrix and Cloud Distance Map show and select what Orange's widgets do for
the same table and settings, and the matrix stays on the machine: the table gets only the
distances on the screen, and a map of many rows averages of blocks of all distances.
"""

from itertools import product
from unittest.mock import patch

import numpy as np
import pytest
from AnyQt.QtCore import QPointF, Qt
from AnyQt.QtGui import QImage
from AnyQt.QtTest import QTest
from conftest import SPEC
from Orange.clustering import hierarchical
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.misc import DistMatrix
from Orange.widgets.unsupervised.owdistancemap import OWDistanceMap
from Orange.widgets.unsupervised.owdistancematrix import OWDistanceMatrix
from Orange.widgets.unsupervised.owdistances import OWDistances
from Orange.widgets.visualize.utils.heatmap import GradientColorMap
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.data.cloud_distances import (
    DISTANCES_UNAVAILABLE,
    DistancesUnavailableError,
)
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.gui.machine_size import size_hints
from orangecontrib.cloud.protocol.distances import CellsRequest, MatrixInfo
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.server.ops.distance_cells import matrix_info
from orangecontrib.cloud.widgets import owclouddistancemap
from orangecontrib.cloud.widgets.distance_map import DistanceMapView, MapImage, averaged
from orangecontrib.cloud.widgets.owclouddistancemap import OWCloudDistanceMap
from orangecontrib.cloud.widgets.owclouddistancematrix import OWCloudDistanceMatrix
from orangecontrib.cloud.widgets.owclouddistances import (
    COSINE,
    EUCLIDEAN,
    EUCLIDEAN_NORMALIZED,
    MANHATTAN,
    PEARSON,
    OWCloudDistances,
)
from orangecontrib.cloud.widgets.task import CloudTask

LEFT, NO_KEY = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
DISPLAY, BACKGROUND = Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.BackgroundRole
FOREGROUND = Qt.ItemDataRole.ForegroundRole
HORIZONTAL, VERTICAL = Qt.Orientation.Horizontal, Qt.Orientation.Vertical


def table(n_rows=61, seed=0):
    """Columns of all kinds, with missing values, equal rows, and names to label them by."""
    rng = np.random.default_rng(seed)
    kind = rng.choice([0, 2, np.nan], n_rows, p=[0.5, 0.4, 0.1])
    x = rng.normal(size=(n_rows, 4)) + 3 * np.nan_to_num(kind)[:, None]
    x[:, 3] = np.round(x[:, 3])
    x[rng.random(x.shape) < 0.05] = np.nan
    x[5] = x[9]
    domain = Domain(
        [*map(ContinuousVariable, "abc"), TimeVariable("day"), DiscreteVariable("size", "SML")],
        DiscreteVariable("kind", values=("x", "unused", "y")),
        [StringVariable("group"), StringVariable("name")],
    )
    metas = np.empty((n_rows, 2), dtype=object)
    metas[:, 0] = rng.choice(["", "first", "second"], n_rows)
    metas[:, 1] = [f"row {i}" for i in range(n_rows)]
    return Table.from_numpy(domain, np.column_stack([x, rng.integers(0, 3, n_rows)]), kind, metas)


class DistancesTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def both_distances(self, metric=EUCLIDEAN_NORMALIZED, axis=0):
        """The distances on the machine, and Orange's of the same table."""
        found = []
        settings = {"__version__": 4, "metric_id": metric, "axis": axis}  # else Orange changes it
        for cls, data in ((OWCloudDistances, self.cloud), (OWDistances, self.local)):
            _, (distances,) = self.run_widget(cls, data, **settings)
            found.append(distances)
        return found

    def show(self, cls, distances, **settings):
        """The widget, open, after it got the distances."""
        w = self.create_widget(cls, stored_settings=settings)
        w.resize(700, 420)
        w.show()
        self.send_signal(w.Inputs.distances, distances, widget=w)
        self.settle(w)
        return w

    def settle(self, w):
        """Wait until the widget has all that it asked the machine for."""
        self.wait_until_finished(w, timeout=60000)
        self.process_events()
        self.wait_until_finished(w, timeout=60000)  # the copy of a saved selection
        if hasattr(w, "loader"):
            if isinstance(w, OWCloudDistanceMatrix):
                w.load_page()
            waiting = getattr(w.view, "_wait", None)
            self.process_events(
                lambda: w.loader.task is None and not (waiting and waiting.isActive()),
                timeout=10000,
            )
        self.process_events()

    def disconnect(self):
        self.session.disconnect(forget=False, wait=True)
        self.process_events()

    def reconnect(self, w):
        self.session.start_machine(wait=True, spec=SPEC)
        self.process_events()
        self.settle(w)

    def choose_label(self, w, index):
        w.annot_combo.setCurrentIndex(index)
        w.annot_combo.activated.emit(index)
        self.settle(w)

    def assert_same_rows(self, cloud, local):
        """The rows of the cloud table are these of the table here."""
        assert (cloud is None) == (local is None)
        if cloud is not None:
            self.assert_same(cloud, local)


class TestCloudDistanceMatrix(DistancesTest):
    __test__ = True

    def seen(self, w):
        """What the user sees of each cell, scrolling over the whole matrix."""
        view, model = w.view, w.model
        cells = np.empty((model.rowCount(), model.rowCount()), dtype=object)

        def scrolled(bar, step):
            """Scroll to the end; it moves when longer labels come."""
            bar.setValue(0)
            while True:
                self.settle(w)
                yield
                if bar.value() == bar.maximum():
                    return
                bar.setValue(bar.value() + step)

        port = view.viewport()
        for _ in scrolled(view.verticalScrollBar(), port.height() // 2):
            for _ in scrolled(view.horizontalScrollBar(), port.width() // 2):
                for i, j in product(*(range(*shown) for shown in view.visible())):
                    index = model.index(i, j)
                    cells[i, j] = index.data(DISPLAY), index.data(BACKGROUND).color().name()
        return cells

    def headers(self, w, model):
        """The labels on the screen and their colors."""
        rows, columns = w.view.visible()
        found = []
        for orientation, shown in ((VERTICAL, rows), (HORIZONTAL, columns)):
            for i in range(*shown):
                text, *colors = (
                    model.headerData(i, orientation, role)
                    for role in (DISPLAY, BACKGROUND, FOREGROUND)
                )
                colors = [c and (c.name() if hasattr(c, "name") else c.color().name())
                          for c in colors]  # fmt: skip
                found.append((text, *colors))
        return found

    def test_same_as_orange(self):
        requests = []
        ask = type(self.client).distance_cells

        def spy(client, object_id, request):
            requests.append(request)
            return ask(client, object_id, request)

        for metric, axis in ((COSINE, 0), (PEARSON, 1)):
            distances, matrix = self.both_distances(metric, axis)
            with patch.object(type(self.client), "distance_cells", spy):
                w = self.show(OWCloudDistanceMatrix, distances)
                orange = self.show(OWDistanceMatrix, matrix)
                seen = self.seen(w)
            for (i, j), (number, color) in np.ndenumerate(seen):
                index = orange.tablemodel.index(i, j)
                expected = index.data(DISPLAY)
                assert number == pytest.approx(expected), (i, j)
                assert color == index.data(BACKGROUND).color().name()
            labels = [str(label) for label in w.annot_combo.model()]
            assert labels[2:] == [str(label) for label in orange.annot_combo.model()][2:]
            assert w.annot_combo.currentText() == orange.annot_combo.currentText()
            for index in range(1, len(labels)):
                self.choose_label(w, index)
                self.choose_label(orange, index)
                assert self.headers(w, w.model) == self.headers(w, orange.tablemodel), index
            self.choose_label(w, 0)
            assert w.view.verticalHeader().isHidden() and w.view.horizontalHeader().isHidden()
        # Of the 61 rows and columns, only what is on the screen and half as much around it.
        cells = [np.prod([stop - start for start, stop in (r.rows, r.columns)]) for r in requests]
        assert max(cells) < 61 * 61 / 2 and len(requests) > 8

    def test_selection_goes_on_as_in_orange(self):
        distances, matrix = self.both_distances()
        w, orange = (self.show(*pair) for pair in ((OWCloudDistanceMatrix, distances),
                                                   (OWDistanceMatrix, matrix)))  # fmt: skip
        assert self.outputs(w) == [None, None]
        for view in (w.view, orange.tableview):  # from row 1 and column 2 to 3 and 4
            start, end = (
                view.visualRect(view.model().index(*c)).center() for c in ((1, 2), (3, 4))
            )
            QTest.mousePress(view.viewport(), LEFT, NO_KEY, start)
            QTest.mouseMove(view.viewport(), end)
            QTest.mouseRelease(view.viewport(), LEFT, NO_KEY, end)
        QTest.qWait(100)
        assert w.ranges == [(1, 5)]
        copies = []
        for items in (None, [0, 1, 2, 30, 59, 60]):
            if items is not None:
                w.view.selectionModel().setSelectedItems(items)
                orange.tableview.selectionModel().setSelectedItems(items)
            self.settle(w)
            (selected, rows), (expected, expected_rows) = self.outputs(w), self.outputs(orange)
            np.testing.assert_allclose(selected.download(self.client), expected, atol=1e-12)
            self.assert_same_rows(rows, expected_rows)
            copies.append(selected)
        assert w.selection_label.text() == "6 rows selected"
        with pytest.raises(DistancesUnavailableError):  # the first copy went when it was replaced
            copies[0].download(self.client)
        # The smaller matrix is one like others: its labels are those of its own rows.
        smaller = self.show(OWCloudDistanceMatrix, selected)
        assert [text for text, *_ in self.headers(smaller, smaller.model)[:3]] == [
            "row 0", "row 1", "row 2",
        ]  # fmt: skip

        again, _ = self.reopened_with(w, distances)
        assert again.ranges == [(0, 3), (30, 31), (59, 61)]
        np.testing.assert_allclose(self.outputs(again)[0].download(self.client), expected)
        again.view.selectAll()
        self.settle(again)
        assert self.outputs(again)[0] is distances  # nothing to copy
        again.view.clearSelection()
        self.settle(again)
        assert self.outputs(again) == [None, None]
        assert distances.download(self.client).shape == (61, 61)

    def reopened_with(self, w, distances):
        """The widget of a saved and opened workflow."""
        settings = w.settingsHandler.pack_data(w)
        w = self.show(type(w), distances, **settings)
        return w, self.outputs(w)

    def test_selected_columns(self):
        distances, matrix = self.both_distances(PEARSON, axis=1)
        w = self.show(OWCloudDistanceMatrix, distances)
        w.view.selectionModel().setSelectedItems([1, 3])
        self.settle(w)
        selected, rows = self.outputs(w)
        assert rows is None and selected.labels == ("b", "day") and selected.axis == "columns"
        copied = selected.download(self.client)
        np.testing.assert_allclose(copied, np.asarray(matrix)[np.ix_([1, 3], [1, 3])], atol=1e-12)
        assert len(copied.row_items) == 0  # only the names of the columns, without all rows
        w = self.show(OWCloudDistanceMatrix, selected)
        assert [text for text, *_ in self.headers(w, w.model)] == ["b", "day"] * 2

    def test_no_room_for_the_selection(self):
        """A saved selection that the machine refuses leaves the matrix, to select fewer."""
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMatrix, distances)
        w.view.selectionModel().setSelectedItems(range(50))
        self.settle(w)
        settings = w.settingsHandler.pack_data(w)

        def run_job(task, kind, *args, run_job=CloudTask.run_job):
            if kind == JobKind.SELECT_DISTANCES:
                raise CloudError(ErrorCode.PAYLOAD_TOO_LARGE, "Too large.")
            return run_job(task, kind, *args)

        with patch.object(CloudTask, "run_job", run_job):
            again = self.show(OWCloudDistanceMatrix, distances, **settings)
            assert self.messages(again) == {"Too large."} and again.model.rowCount() == 61
            assert again.selection == w.selection
        again.view.selectionModel().setSelectedItems([1, 2])
        self.settle(again)
        assert not self.messages(again) and self.outputs(again)[0].n_items == 2

    def test_selected_without_a_machine(self):
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMatrix, distances)
        self.disconnect()
        w.view.selectionModel().setSelectedItems([1, 2, 3])
        self.process_events()
        assert self.outputs(w)[0] is None
        self.reconnect(w)
        assert self.outputs(w)[0].n_items == 3 and not self.messages(w)

    def test_distances_that_are_gone(self):
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMatrix, distances)
        self.client.delete_object(distances.object_id)
        w.view.verticalScrollBar().setValue(w.view.verticalScrollBar().maximum())
        self.settle(w)
        assert self.messages(w) == {DISTANCES_UNAVAILABLE}
        for cls in (OWCloudDistanceMatrix, OWCloudDistanceMap):
            w = self.show(cls, distances)
            assert self.messages(w) == {DISTANCES_UNAVAILABLE} and not any(self.outputs(w))


class TestCloudDistanceMap(DistancesTest):
    __test__ = True

    def drag(self, w, image, start, end):
        """Drag over the map from one cell to another (row, column)."""
        w.resize(1000, 900)
        self.process_events()
        view, side = w.view, getattr(image, "side", len(image.image))
        middle = [[(at + min(at + 1, side)) / 2 for at in cell] for cell in (start, end)]
        start, end = (view.mapFromScene(image.mapToScene(QPointF(x, y))) for y, x in middle)
        QTest.mousePress(view.viewport(), LEFT, NO_KEY, start)
        QTest.mouseMove(view.viewport(), end)
        QTest.mouseRelease(view.viewport(), LEFT, NO_KEY, end)
        self.settle(w)

    @staticmethod
    def merges(root):
        """The merges of Orange's tree: where the two clusters are, and all heights."""
        centers, found = {}, []
        for node in hierarchical.postorder(root):
            if node.is_leaf:
                centers[node] = node.value.first + 0.5
            else:
                ends = [centers[branch] for branch in node.branches]
                centers[node] = sum(ends) / 2
                heights = [getattr(b.value, "height", 0) for b in node.branches]
                found.append((*ends, *heights, node.value.height))
        return np.array(sorted(found))

    def test_same_as_orange(self):
        chosen = set()
        for metric, axis in ((EUCLIDEAN_NORMALIZED, 0), (PEARSON, 1)):
            distances, matrix = self.both_distances(metric, axis)
            for sorting in range(3):
                w = self.show(OWCloudDistanceMap, distances, sorting=sorting)
                orange = self.show(OWDistanceMap, matrix, sorting=sorting)
                image, expected = w.view.image, orange.matrix_item
                np.testing.assert_allclose(image.image, expected.image, atol=1e-12)
                np.testing.assert_array_equal(image.lut, expected.lut)
                np.testing.assert_allclose(image.levels, expected.levels)
                assert not w.Information.active
                if sorting:
                    tree = w._map.order.tree
                    sides = np.argsort(tree.centers, axis=1)  # Orange has the left one first
                    ends = [np.take_along_axis(a, sides, 1) for a in (tree.centers, tree.children)]
                    merges = np.column_stack([*ends, tree.heights])
                    trees = [None, orange._tree, orange._ordered_tree]
                    expected = self.merges(trees[sorting])
                    merges = merges[np.lexsort(merges.T[::-1])]
                    np.testing.assert_allclose(merges, expected, atol=1e-9)
                names = [str(label) for label in w.annot_combo.model()]
                assert names == [str(label) for label in orange.annot_combo.model()]
                for index in (1, len(names) - 1):
                    self.choose_label(w, index)
                    self.choose_label(orange, index)
                    items = [v.right_labels._TextListWidget__items for v in (w.view, orange)]
                    assert list(items[0]) == list(items[1]) and len(items[0]) == distances.n_items
                ends = ((2, 2), (3, 3)) if axis else ((1, 0), (2, 3))
                self.drag(w, w.view.image, *ends)
                self.drag(orange, orange.matrix_item, *ends)
                (selected, annotated, features), expected = self.outputs(w), self.outputs(orange)
                if axis:  # Orange marks rows with the numbers of the columns
                    assert annotated is None
                    names = [var.name for var in expected[0].domain.attributes]
                    assert [var.name for var in features] == names and len(names) == 2
                    chosen.add(tuple(names))
                    domain = self.local.domain  # Orange moves the categories to the metas
                    domain = Domain(features, domain.class_vars, domain.metas)
                    self.assert_same_rows(selected, self.local.transform(domain))
                else:
                    self.assert_same_rows(selected, expected[0])
                    self.assert_same_rows(annotated, expected[1])
                    assert features is None and w.selection_label.text() == "4 rows selected"
        assert len(chosen) > 1  # the clustering put other columns there

    def test_averages_of_all_distances(self):
        """Of 61 rows, 21 blocks of 3: the last one has a single row."""
        distances, matrix = self.both_distances()
        with patch.object(owclouddistancemap, "MOST_DRAWN", 25):
            w = self.show(OWCloudDistanceMap, distances, sorting=1)
            image, order = w.view.image, self.client.get_object(w._map.order.object_id)
            in_order = np.asarray(matrix)[np.ix_(order, order)]
            blocks = [slice(i, i + 3) for i in range(0, 61, 3)]
            expected = [[in_order[rows, columns].mean() for columns in blocks] for rows in blocks]
            np.testing.assert_allclose(image.image, expected)
            assert image.side == 61 / 3 and w._map.order.tree.heights.shape == (25,)
            (message,) = map(str, w.Information.active)
            assert "average of the 9 distances between 3 rows and 3 rows" in message
            assert f"largest average, {np.max(expected):.4g}" in message
            assert f"The largest distance is {matrix.max():.4g}" in message
            assert image.levels[1] == pytest.approx(np.max(expected))
            self.choose_label(w, len(w.annot_combo.model()) - 1)
            assert not w.view.right_labels.isVisible() and "tooltips" in w.annotation_note.text()
            text = image.cell_text(20, 0)
            assert "average of 3 distances" in text and f"Rows: row {order[60]}\n" in text

            self.drag(w, image, (20, 1), (20, 2))  # a selection has all rows of its cells
            assert w.ranges == [(3, 9), (60, 61)]
            rows = np.sort(order[[*range(3, 9), 60]])
            selected, annotated, _ = self.outputs(w)
            self.assert_same_rows(selected, self.local[rows])
            marked = self.rows(annotated).get_column("Selected")
            np.testing.assert_array_equal(np.flatnonzero(marked), rows)

            settings = w.settingsHandler.pack_data(w)
            again = self.show(OWCloudDistanceMap, distances, **settings)
            assert again.ranges == w.ranges
            self.assert_same_rows(self.outputs(again)[0], self.local[rows])
            again.sorting = 0  # other rows are at these positions
            again._sorting_changed()
            self.settle(again)
            assert again.selection is None and self.outputs(again)[0] is None

    def test_clustering_that_does_not_fit(self):
        """It is refused before it starts, and the map isn't shown in another order."""
        distances, _ = self.both_distances()
        with patch("orangecontrib.cloud.data.cloud_distances.FREE_SHARE", 1e-9):
            w = self.show(OWCloudDistanceMap, distances, sorting=1)
            (message,) = self.messages(w)
            assert "Hierarchical clustering (average linkage) of 61 rows needs" in message
            assert id(w) in size_hints()._needs
            self.send_signal(w.Inputs.distances, None, widget=w)
            assert id(w) not in size_hints()._needs
            self.send_signal(w.Inputs.distances, distances, widget=w)
            self.settle(w)
            assert w.view.image is None and w.sorting == 1 and self.outputs(w)[0] is None
            w.sorting = 0
            w._sorting_changed()
            self.settle(w)
        assert w.view.image is not None and not w.Error.active

    def test_ordered_leaves_of_too_many(self):
        distances, _ = self.both_distances()
        with patch.object(owclouddistancemap, "MAX_ORDERED_LEAVES", 60):
            w = self.show(OWCloudDistanceMap, distances, sorting=2)
        (message,) = map(str, w.Information.active)
        assert "only for up to 60 rows" in message and w.sorting == 1
        assert not w.sorting_combo.model().item(2).flags() & Qt.ItemFlag.ItemIsEnabled

    def test_order_that_is_gone(self):
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMap, distances, sorting=1)
        self.drag(w, w.view.image, (0, 0), (3, 3))
        self.client.delete_object(w._map.order.object_id)
        with pytest.raises(Exception, match="Select them again"):
            resolve(self.outputs(w)[0], self.client, self.machine_id)

    def test_labels_that_did_not_come(self):
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMap, distances)

        def fail(*_):
            raise CloudError(ErrorCode.INTERNAL, "A hiccup.")

        with patch.object(type(self.client), "distance_cells", fail):
            self.choose_label(w, 2)
        assert self.messages(w) == {"A hiccup."}
        self.choose_label(w, 3)
        assert not self.messages(w) and w.view.right_labels.isVisible()
        self.choose_label(w, 0)
        self.disconnect()
        self.choose_label(w, 1)
        assert w.Error.not_connected.is_shown() and not w.view.right_labels.isVisible()
        self.reconnect(w)
        assert not self.messages(w) and w.view.right_labels.isVisible()

    def test_selection_without_a_map(self):
        """Nothing is selected any more when a sorting is refused, also in the outputs."""
        distances, _ = self.both_distances()
        w = self.show(OWCloudDistanceMap, distances)
        self.drag(w, w.view.image, (1, 1), (4, 4))
        assert self.outputs(w)[0] is not None
        with patch("orangecontrib.cloud.data.cloud_distances.FREE_SHARE", 1e-9):
            w.sorting = 1
            w._sorting_changed()
            self.settle(w)
        assert w.selection_label.text() == "No rows selected"
        assert self.outputs(w) == [None, None, None]

    def test_every_cell_is_drawn(self):
        """Of 1,000 cells in fewer pixels, none is left out."""
        lines = np.arange(3, 1000, 37)
        cells = np.zeros((1000, 1000))
        cells[lines] += 0.5
        cells[:, lines] += 0.5
        colors = GradientColorMap(
            np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(-1, 3), (0, 1), span=(0, 1)
        )
        view = DistanceMapView(colors)
        view.resize(460, 420)
        view.show_map(MapImage(cells, 1000, 1), None)
        view.set_colors(colors)
        view.show()
        self.process_events()
        drawn = view.grab().toImage().convertToFormat(QImage.Format.Format_Grayscale8)
        assert drawn.devicePixelRatio() == 1
        area = view.viewbox.sceneBoundingRect().toAlignedRect()
        bits = drawn.constBits()
        bits.setsize(drawn.sizeInBytes())
        pixels = np.frombuffer(bits, np.uint8).reshape(drawn.height(), -1)
        pixels = pixels[area.top() : area.bottom() + 1, area.left() : area.right() + 1] / 255
        for axis in (0, 1):
            across = pixels.mean(axis=1 - axis)
            assert len(across) < 450
            background = np.median(across)
            for line in lines:  # as much of each as it takes of the side
                at = int((line + 0.5) * len(across) / 1000)
                found = (across[max(at - 3, 0) : at + 4] - background).sum()
                assert found == pytest.approx(0.5 * len(across) / 1000, rel=0.1), (axis, line)

        expected = [[(1 + 0.25 * 2) / 1.25], [(0.75 * 2 + 0.5 * 4) / 1.25]]  # half of the last one
        np.testing.assert_allclose(averaged(np.array([[1.0], [2], [4]]), 2.5, 2), expected)


class TestInfiniteDistances(DistancesTest):
    __test__ = True

    def test_message(self):
        with self.local.unlocked(self.local.X):
            self.local.X[3, 0] = np.inf
        self.cloud = self.upload(self.local)
        for metric in (EUCLIDEAN, MANHATTAN):  # the largest number there is, and infinity
            _, (distances,) = self.run_widget(OWCloudDistances, self.cloud, metric_id=metric)
            (message,) = self.messages(self.show(OWCloudDistanceMap, distances))
            assert message.startswith("Some distances are infinite")
            w = self.show(OWCloudDistanceMatrix, distances)
            assert not self.messages(w) and 0 < w.matrix_info.largest < 100
            assert w.model.index(3, 0).data() > 1e300

    def test_info(self):
        unknown = matrix_info(DistMatrix(np.full((2, 2), np.nan)))
        assert MatrixInfo.model_validate_json(unknown.model_dump_json()).symmetric is False
        info = matrix_info(DistMatrix([[0, np.inf], [np.inf, -np.inf]]))
        assert info.infinite and (info.least, info.largest) == (0, 0)


def test_no_request_for_many_cells():
    with pytest.raises(ValueError, match="at most 1,000,000 cells"):
        CellsRequest(rows=(0, 2000), columns=(0, 2000))
    CellsRequest(rows=(0, 2000), columns=(0, 2000), block=2)
