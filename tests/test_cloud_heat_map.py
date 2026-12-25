"""Cloud Heat Map: what is drawn, its order, trees and annotations, and the outputs are
those of Orange's Heat Map on the same table and settings, row by row and with the rows
merged by k-means. A table with too many rows is merged, and what is selected of it has the
rows that were counted.
"""

import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import QPoint, QPointF, Qt
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QMenu, QToolTip
from Orange.clustering import KMeans
from Orange.clustering.hierarchical import postorder
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.widgets.visualize import owheatmap
from Orange.widgets.visualize.owheatmap import Clustering, OWHeatMap
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.row_clusters import InClusters, RowClusters
from orangecontrib.cloud.protocol.recipes.selection import RowsInOrder
from orangecontrib.cloud.server.ops import heat_map, row_merging
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import owcloudheatmap
from orangecontrib.cloud.widgets.owcloudheatmap import OWCloudHeatMap

#: The names of the settings here and in Orange's widget.
CHOICES = {
    "split_by_var": "set_split_variable",
    "split_columns_var": "set_column_split_var",
    "annotation_var": "set_annotation_var",
    "annotation_color_var": "set_annotation_color_var",
    "column_annotation_color_var": "set_column_annotation_color_var",
    "row_clustering": "set_row_clustering",
    "col_clustering": "set_col_clustering",
}


def table(n_rows=60, seed=0):
    """Numeric features with labels, missing values, a constant one, one without values and
    a hidden one, next to a categorical one; and a target with a value that no row has."""
    rng = np.random.default_rng(seed)
    kind = rng.choice([0, 1, 3, np.nan], n_rows, p=[0.4, 0.3, 0.2, 0.1])
    kind[5] = 4  # a group with a single row
    X = rng.normal(size=(n_rows, 9)) + np.nan_to_num(kind)[:, None] * [1, -1, 0, 2, 0, 0, 0, 0, 0]
    X[rng.random(X.shape) < 0.08] = np.nan
    X[:, 4], X[:, 5], X[:, 8] = 0.5, np.nan, rng.integers(0, 3, n_rows)
    X[:, 6] = 1.5 + rng.integers(0, 1000, n_rows) / 500
    names = [ContinuousVariable(name) for name in ("a", "b", "c", "d", "same", "empty")]
    attributes = [*names, TimeVariable("day"), ContinuousVariable("hidden")]
    for i, var in enumerate(attributes):
        var.attributes = {"size": str(i % 4), "side": "left" if i % 2 else "right"}
    del attributes[2].attributes["side"]
    attributes[7].attributes["hidden"] = True
    domain = Domain(
        [*attributes, DiscreteVariable("three", values=("x", "y", "z"))],
        DiscreteVariable("kind", values=("many", "some", "none", "few", "one")),
        [
            StringVariable("name"),
            ContinuousVariable("number"),
            DiscreteVariable("group", values=("g", "h")),
        ],
    )
    metas = np.empty((n_rows, 3), dtype=object)
    metas[:, 0] = [f"row {i} & more" if i % 7 else "" for i in range(n_rows)]
    metas[:, 1] = np.where(rng.random(n_rows) < 0.1, np.nan, rng.exponential(size=n_rows))
    metas[:, 2] = rng.choice([0.0, 1.0, np.nan], n_rows)
    return Table.from_numpy(domain, X, kind, metas)


class HeatMapTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def wait(self, w):
        self.wait_until_finished(w, timeout=120000)

    def choose(self, w, name, value):
        """Choose something in a combo box of the Cloud widget, as the user does."""
        combo = getattr(w.controls, name)
        if isinstance(value, int):
            place = value
        else:
            names = [getattr(var, "name", None) for var in combo.model()]
            place = names.index(value)
        combo.setCurrentIndex(place)
        combo.activated.emit(place)
        self.wait(w)

    def both(self, data=None, local=None, merge=None, **choices):
        """The Cloud widget and Orange's, with the same options."""
        settings = {} if merge is None else {"merge_kmeans": True, "merge_kmeans_k": merge}
        local = self.local if local is None else local
        w, _ = self.run_widget(OWCloudHeatMap, data or self.cloud, **settings)
        orange, _ = self.run_widget(OWHeatMap, local, **settings)
        labels = {
            "split_columns_var": orange.col_split_model,
            "column_annotation_color_var": orange.col_side_color_model,
        }
        for name, value in choices.items():
            self.choose(w, name, value)
            if name in labels:
                value = labels[name][[getattr(v, "name", None) for v in labels[name]].index(value)]
            elif "clustering" in name:
                value = Clustering(value)
            elif value is not None:
                value = local.domain[value]
            getattr(orange, CHOICES[name])(value)
        return w, orange

    def assert_same_picture(self, w, orange, colors=True):
        """The order, the trees, the values, their colours and the annotations."""
        grid, other_grid = w.view.grid, orange.scene.widget
        got, expected = grid.parts, other_grid.parts
        assert got.span == pytest.approx(expected.span)
        for kind in ("rows", "columns"):
            for part, other in zip(getattr(got, kind), getattr(expected, kind), strict=True):
                assert part.title == other.title
                np.testing.assert_allclose(tree(part), tree(other), rtol=1e-9, atol=1e-12)
        for part, other in zip(got.rows, expected.rows, strict=True):
            np.testing.assert_array_equal(part.normalized_indices, other.normalized_indices)
        for part, other in zip(got.columns, expected.columns, strict=True):
            places, others = part.normalized_indices, other.normalized_indices
            assert [got.col_names[i] for i in places] == [expected.col_names[i] for i in others]
            np.testing.assert_allclose(got.data[:, places], expected.data[:, others], atol=1e-12)
        for labels, others in zip(
            grid.row_annotation_widgets, other_grid.row_annotation_widgets, strict=True
        ):
            # Orange counts the last text shown among the others.
            texts = [
                re.sub(r" \((\d+) more\)$", lambda m: f" ({int(m[1]) - 1} more)", others.data(i))
                for i in range(others.count())
            ]
            assert [labels.data(i) for i in range(labels.count())] == texts
            assert labels.isVisibleTo(grid) == others.isVisibleTo(other_grid)
        for images in ("right_side_colors", "top_side_colors"):
            for item, other in zip(getattr(grid, images), getattr(other_grid, images), strict=True):
                assert item.isVisibleTo(grid) == other.isVisibleTo(other_grid)
                assert item.pixmap().toImage() == other.pixmap().toImage()
        if colors:
            for row, others in zip(
                grid.heatmap_widget_grid, other_grid.heatmap_widget_grid, strict=True
            ):
                for item, other in zip(row, others, strict=True):
                    assert item.pixmap().toImage() == other.pixmap().toImage()

    def assert_same_outputs(self, w, orange, rows):
        """Select drawn rows (by their places in the values) in both."""
        for grid in (w.view.grid, orange.scene.widget):
            grid.selectRows(rows)
            grid.selectionFinished.emit()
        self.process_events()
        selected, annotated = self.outputs(w)
        expected = [self.get_output(name, widget=orange) for name in ("Selected Data", "Data")]
        self.assert_same(selected, expected[0])
        assert selected.ref.n_rows == len(expected[0])
        self.assert_same(annotated, expected[1])


def tree(part):
    """The places of a tree's clusters and their heights."""
    nodes = () if part.cluster is None else postorder(part.cluster)
    return np.array([(*node.value.range, node.value.height) for node in nodes])


class TestHeatMap(HeatMapTest):
    __test__ = True

    def test_every_row(self):
        for choices in (
            {},
            {
                "split_by_var": "kind",
                "row_clustering": 2,
                "split_columns_var": "side",
                "annotation_var": "name",
                "annotation_color_var": "number",
                "column_annotation_color_var": "side",
            },
        ):
            w, orange = self.both(**choices)
            self.assert_same_picture(w, orange)
            self.assert_same_outputs(w, orange, [3, 5, 40, 41, 42])
            assert not self.messages(w) and not w.Information.merged.is_shown()
            assert w.Information.discrete_ignored.is_shown()
        # Orange's heat map draws other columns next to one without values: here it's left out.
        assert not w.Information.columns_left_out.is_shown()
        self.choose(w, "col_clustering", 2)
        assert str(w.Information.columns_left_out).endswith(": empty")
        drawn = [w.view.grid.parts.col_names[i] for order in w.view.column_order for i in order]
        assert sorted(drawn) == ["a", "b", "c", "d", "day", "same"]
        domain = self.local.domain
        some = [var for var in domain.attributes if var.name != "empty"]
        local = self.local.transform(Domain(some, domain.class_vars, domain.metas))
        w, orange = self.both(self.upload(local), local, **choices, col_clustering=2)
        self.assert_same_picture(w, orange)

    def test_merged(self):
        # Orange also draws hidden features when it merges the rows.
        local = self.local
        del local.domain["hidden"].attributes["hidden"]
        w, orange = self.both(
            self.upload(local), local, merge=12, row_clustering=1, col_clustering=2,
            annotation_var="name", annotation_color_var="group",
        )  # fmt: skip
        self.assert_same_picture(w, orange)
        self.assert_same_outputs(w, orange, [0, 3, 4, 9])
        assert not w.controls.split_by_var.isEnabled() and not w.Information.merged.is_shown()
        self.choose(w, "annotation_var", "number")
        self.choose(w, "annotation_color_var", "number")
        assert len(w.selected_rows) == 4  # the same picture
        orange.set_annotation_var(local.domain["number"])
        orange.set_annotation_color_var(local.domain["number"])
        self.assert_same_picture(w, orange)

    def test_sparse(self):
        rng = np.random.default_rng(3)
        X = sp.random(200, 6, 0.3, format="csr", random_state=4)
        domain = Domain([ContinuousVariable(f"s{i}") for i in range(6)])
        local = Table.from_numpy(domain, X, metas=None)
        cloud = self.upload(local)
        dense = local.to_dense()
        for merge in (None, 10):
            w, orange = self.both(cloud, dense, merge, row_clustering=1, col_clustering=1)
            self.assert_same_picture(w, orange)
            rows = rng.choice(len(w.drawn.values), 5, replace=False)
            w.view.grid.selectRows(rows)
            w.view.rows_selected.emit()
            assert len(self.rows(self.outputs(w)[0])) == w._n_selected()

    def test_too_many_rows(self):
        """All rows are merged, and those of the selected clusters are the counted ones."""
        with patch.object(owcloudheatmap, "MAX_POINTS", 59):
            w, _ = self.run_widget(OWCloudHeatMap, self.cloud, merge_kmeans_k=7)
            counts = w.drawn.counts
            assert len(counts) == 7 and counts.sum() == 60
            assert "60 rows of 7 columns are too many" in str(w.Information.merged)
            assert w.merge_label.text() == (
                f"7 drawn rows stand for all 60 rows, each for {min(counts)} to {max(counts)}."
            )
            assert not w.controls.split_by_var.isEnabled() and not w.merge_kmeans
            for row in range(7):
                w.view.grid.selectRows([row])
                w.view.rows_selected.emit()
                selected, annotated = self.outputs(w)
                rows = self.rows(selected)
                assert len(rows) == selected.ref.n_rows == counts[row]
                assert self.rows(annotated).get_column("Selected").sum() == counts[row]
                values = np.where(np.isnan(rows.X), np.nanmean(self.local.X, axis=0), rows.X)
                np.testing.assert_allclose(values[:, 0].mean(), w.drawn.values[row, 0])
            assert w.selection_label.text() == f"{counts[6]:,} rows selected"
            again = self.reopened(w, self.cloud)[0]
            assert again.selected_rows.tolist() == [6] and again.view.grid.selectedRows() == [6]
            self.assert_same(self.outputs(again)[0], rows)
            # As many rows, but other clusters: nothing is selected.
            other, outputs = self.reopened(w, self.upload(table(seed=5)))
            assert other.drawn.counts.sum() == 60 and outputs[0] is None and not other.selection
        # The same choices, and now each row is drawn.
        self.choose(w, "row_clustering", 1)
        assert w.controls.split_by_var.isEnabled() and not w.Information.merged.is_shown()
        assert not w.merge_label.isVisibleTo(w) and len(w.drawn.values) == 60
        with patch.object(owcloudheatmap, "MAX_VALUES", 60 * 7 - 1):
            self.choose(w, "row_clustering", 0)
            assert w.Information.merged.is_shown() and len(w.drawn.values) == 7

    def test_saved_selection(self):
        w, _ = self.both(split_by_var="kind", split_columns_var="side", annotation_var="name")
        w.view.grid.selectRows([2, 9, 30])
        w.view.rows_selected.emit()
        selected = self.rows(self.outputs(w)[0])
        again, outputs = self.reopened(w, self.cloud)
        assert again.split_columns_var.name == "side" and again.annotation_var.name == "name"
        assert len(again.view.grid.parts.columns) == 3
        self.assert_same(outputs[0], selected)
        assert again.view.grid.selectedRows() == w.view.grid.selectedRows()
        # Other rows: nothing is selected, and that is what is saved then.
        other, outputs = self.reopened(w, self.upload(self.local[:50]))
        assert outputs[0] is None and other.selection is None and not len(other.selected_rows)
        # New data in the open widget.
        self.send_signal(w.Inputs.data, None, widget=w)
        assert self.outputs(w) == [None, None] and w.view.grid is None
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.wait(w)
        assert self.outputs(w)[0] is None and w.selection is None

    def test_selection_during_an_answer(self):
        """Rows selected while the machine still reads the texts of another annotation."""
        w, _ = self.both()
        w.view.grid.selectRows([1])
        w.view.rows_selected.emit()
        combo = w.controls.annotation_var
        place = [getattr(var, "name", None) for var in combo.model()].index("name")
        combo.setCurrentIndex(place)
        combo.activated.emit(place)
        w.view.grid.selectRows([4, 5, 6])
        w.view.rows_selected.emit()
        assert w.task is not None
        self.wait(w)
        assert len(w.view.grid.selectedRows()) == 3 == self.outputs(w)[0].ref.n_rows
        again, outputs = self.reopened(w, self.cloud)
        assert again.view.grid.selectedRows() == w.view.grid.selectedRows()
        self.assert_same(outputs[0], self.rows(self.outputs(w)[0]))

    def test_what_is_only_drawn(self):
        """Colours, legends and labels need nothing from the machine, and nothing changes
        the selection that doesn't change the rows."""
        w, orange = self.both()
        w.view.grid.selectRows([1, 2])
        w.view.rows_selected.emit()
        with patch.object(w, "fetch", side_effect=AssertionError("asked the machine")):
            for widget in (w, orange):
                for name in ("legend", "averages"):
                    getattr(widget.controls, name).click()
                widget.controls.column_label_pos.setCurrentIndex(3)
                widget.controls.column_label_pos.activated.emit(3)
            for choice in (w.color_choice, orange.color_map_widget):
                choice.slider.setInterval(10, 70)  # as the user drags it
                index = choice.findData("diverging_bwr_40_95_c42", choice.model().KeyRole)
                choice.setCurrentIndex(index)
                choice.activated.emit(index)
                choice.setCenter(0.4)
            self.choose(w, "column_annotation_color_var", "size")
        size = next(v for v in orange.col_side_color_model if getattr(v, "name", "") == "size")
        orange.set_column_annotation_color_var(size)
        self.assert_same_picture(w, orange)
        for grid in (w.view.grid, orange.scene.widget):
            assert not grid.bottom_legend_container.isVisibleTo(grid)
            assert not grid.layout().itemAt(grid.Row0, grid.Col0).isVisibleTo(grid)  # averages
        assert w.view.grid.selectedRows() == [1, 2] and w.selection is not None
        self.choose(w, "row_clustering", 1)
        assert self.outputs(w)[0] is None and w.selection is None

    def test_mouse(self):
        w, _ = self.both(split_by_var="group", split_columns_var="side", annotation_var="name")
        w.resize(1000, 800)
        w.show()
        self.process_events()
        grid, view = w.view.grid, w.view

        def place(group, row):
            item = grid.heatmap_widget_grid[group][1]
            size = item.size()
            point = item.mapToScene(
                QPointF(size.width() * 0.75, size.height() * (row + 0.5) / item.pixmap().height())
            )
            return point, view.mapFromScene(point)

        for keys, group, row in (
            (Qt.KeyboardModifier.NoModifier, 0, 3), (Qt.KeyboardModifier.ControlModifier, 1, 5),
        ):  # fmt: skip
            point = place(group, row)[1]
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, keys, point)
        rows = [np.flatnonzero(self.local.get_column("group") == i)[r] for i, r in ((0, 3), (1, 5))]
        assert w.selected_rows.tolist() == rows
        self.assert_same(self.outputs(w)[0], self.local[rows])
        # The tooltip of a cell, and of nothing.
        point = place(1, 5)[0]
        row, column = view.cell_at(point)
        name = w.view.grid.parts.col_names[column]
        assert row == rows[1] and column in w.view.column_order[1]
        with patch.object(QToolTip, "showText") as show:
            event = type("Event", (), {})()
            event.scenePos, event.screenPos = lambda: point, lambda: QPoint(5, 5)
            event.widget, event.setAccepted = lambda: None, lambda _: None
            view.scene().helpEvent(event)
        text = show.call_args.args[1]
        var = self.local.domain[name]
        value = self.local[int(row), var].value
        assert f"{name}: {'missing' if np.isnan(value) else var.str_val(value)}" in text
        assert f"Row {row + 1}<" in text and f"name: {self.local[int(row), 'name']}"[:9] in text
        assert view.cell_at(QPointF(-10, -10)) is None
        # The menu: larger names, also in the next drawing, and square cells.
        view.customContextMenuRequested.emit(QPoint(5, 5))
        menu = next(menu for menu in view.viewport().findChildren(QMenu) if menu.actions())
        actions = {action.text(): action for action in menu.actions()}
        size = grid.font().pointSizeF()
        actions["Increase Font"].trigger()
        actions["Keep aspect ratio"].trigger()
        assert w.keep_aspect and grid.aspectRatioMode() == Qt.AspectRatioMode.KeepAspectRatio
        w.replot()
        assert view.grid is not grid and view.grid.font().pointSizeF() == size + 1
        assert view.grid.aspectRatioMode() == Qt.AspectRatioMode.KeepAspectRatio
        # Another drawing isn't on the outputs before it's drawn.
        w.up_to_date = False
        assert w._cell_text(0, 0) == ""
        w.view.rows_selected.emit()
        assert w.selected_rows.tolist() == rows

    def test_nothing_to_draw(self):
        kind = DiscreteVariable("kind", values=("x",))
        domain = Domain([ContinuousVariable("a"), ContinuousVariable("b")], kind)
        empty, ones = (
            Table.from_numpy(domain, np.full((9, 2), value), np.zeros(9)) for value in (np.nan, 1)
        )
        for data, options, message in (
            (Table.from_numpy(Domain([kind]), np.zeros((9, 1))), {}, "No numeric features"),
            (empty, {}, "have no values"),
            (empty, {"merge_kmeans": True}, "have no values"),
            (ones[:1], {"row_clustering": 1}, "Not enough instances for clustering"),
            (ones[:2], {"merge_kmeans": True}, "Not enough instances for k-means"),
            (ones[:, [0, kind]], {"col_clustering": 1}, "Not enough features"),
        ):
            w, outputs = self.run_widget(OWCloudHeatMap, self.upload(data), **options)
            shown = [str(m) for m in (*w.Error.active, *w.Information.active)]
            assert any(message in text for text in shown), (message, shown)
            assert w.view.grid is None and outputs[0] is None and not w.view.scene().items()
        # After another choice it draws, and an error leaves nothing of other options.
        self.choose(w, "col_clustering", 0)
        assert w.view.grid is not None and not w.Error.active
        with patch.object(owcloudheatmap, "MAX_GROUPS", 0):
            self.choose(w, "annotation_color_var", "kind")
            assert "kind" in str(w.Error.too_many_groups) and w.view.grid is None
        self.choose(w, "annotation_color_var", None)
        assert w.view.grid is not None and not w.Error.active
        with patch.object(
            type(self.client), "get_object", side_effect=CloudError(ErrorCode.INTERNAL, "no")
        ):
            w.controls.merge_kmeans.click()
            self.wait(w)
        assert w.view.grid is None and w.Error.active and self.outputs(w) == [None, None]

    def test_limits(self):
        """Clustering that takes too long is turned off, as in Orange."""
        domain = Domain([*map(ContinuousVariable, "ab")], DiscreteVariable("c", values=("x", "y")))
        rng = np.random.default_rng(0)
        local = Table.from_numpy(domain, rng.normal(size=(1200, 2)), rng.integers(0, 2, 1200))
        w, orange = self.both(self.upload(local), local, split_by_var=None)
        for split, value, most in ((None, 2, 1), ("c", 1, 2), (None, 0, 1)):
            self.choose(w, "split_by_var", split)
            orange.set_split_variable(split and domain[split])
            self.choose(w, "row_clustering", value)
            orange.set_row_clustering(Clustering(value))
            assert w.row_clustering == orange.row_clustering == min(value, most)
            for widget, combo in ((w, w.controls.row_clustering), (orange, orange.row_cluster_cb)):
                assert widget.Information.row_clust.is_shown() == (value > most)
                items = [combo.model().item(i).isEnabled() for i in range(3)]
                assert items == [i <= most for i in range(3)]


# --------------------------------------------------------------------------
# The machine's side


class Context(JobContext):
    """A job on a table of this process, which keeps what it reports."""

    def __init__(self, table, table_id="t-1", **params):
        store = WorkerStore()
        store.tables[table_id] = table
        super().__init__("j-1", "heat_map", {"data": table_id}, params, {}, store)
        self.reports = []

    def progress(self, fraction, status=None):
        self.reports.append(status)


@pytest.fixture
def forget(monkeypatch):
    """Nothing is remembered from other tests."""
    monkeypatch.setattr(row_merging, "_merged", row_merging.Remembered(2))
    monkeypatch.setattr(row_merging, "_unfinished", row_merging.Remembered(2))


def test_clusters_are_those_of_orange(forget, monkeypatch):
    """In whole runs, and in parts of some iterations."""
    data = Table("brown-selected")  # with missing values, and rows that are easily elsewhere
    columns = list(range(len(data.domain.attributes)))
    expected = KMeans(n_clusters=14, n_init=5, random_state=42).get_model(data)
    parts = []
    for iterations in (300, 2):
        monkeypatch.setattr(row_merging, "LEAST_ITERATIONS", iterations)
        monkeypatch.setattr(row_merging, "WORK_AT_ONCE", 1)
        ctx = Context(data, f"t-{iterations}")
        merged = row_merging.merged_rows(ctx, data, columns, 14)
        np.testing.assert_allclose(merged.clusters.centers, expected.centroids)
        np.testing.assert_array_equal(merged.clusters.of(data), expected.labels)
        np.testing.assert_array_equal(merged.counts, np.bincount(expected.labels))
        parts.append(sum(": 2 iterations" in (status or "") for status in ctx.reports))
    assert parts[0] == 0 < parts[1]


def test_the_same_clusters_in_another_order(monkeypatch):
    """A run that finds the same clusters isn't a better one, whatever its last bits."""
    found = iter([([0, 0, 1, 2], 1.0), ([2, 2, 0, 1], 0.9), ([0, 1, 1, 2], 0.8)])

    def run(*_):
        labels, inertia = next(found)
        centers = np.zeros((3, 1))
        return SimpleNamespace(labels_=np.array(labels), inertia_=inertia, cluster_centers_=centers)

    monkeypatch.setattr(row_merging, "_run", run)
    runs, best = row_merging._Runs(0, np.random.RandomState(0).get_state()), []
    for _ in range(3):
        runs = row_merging._next_run(Context(Table("iris")), np.zeros((4, 1)), 3, runs)
        best.append(runs.inertia)
    assert best == [1.0, 1.0, 0.8]


def test_goes_on_after_a_cancelled_job(forget, monkeypatch):
    """The finished runs are left to the next job, and the result to those after it."""
    data = Table("iris")
    runs, one_run = [], row_merging._run

    def run(ctx, values, k, random, number):
        runs.append(number)
        if runs == [0, 1, 2]:
            raise JobCancelled
        return one_run(ctx, values, k, random, number)

    monkeypatch.setattr(row_merging, "_run", run)
    with pytest.raises(JobCancelled):
        row_merging.merged_rows(Context(data), data, [0, 1, 2, 3], 20)
    merged = row_merging.merged_rows(Context(data), data, [0, 1, 2, 3], 20)
    assert runs == [0, 1, 2, 2, 3, 4]
    expected = KMeans(n_clusters=20, n_init=5, random_state=42).get_model(data)
    np.testing.assert_allclose(merged.clusters.centers, expected.centroids)
    assert row_merging.merged_rows(Context(data), data, [0, 1, 2, 3], 20) is merged
    assert len(runs) == 6


def test_empty_clusters(forget):
    """Fewer different rows than clusters: those without rows go."""
    domain = Domain([ContinuousVariable("a")])
    data = Table.from_numpy(domain, np.repeat([[0.0], [1.0], [np.nan]], 10, axis=0))
    with data.unlocked():  # infinity counts as missing
        data.X[-1] = np.inf
    ctx = Context(data, columns=[0], merge=True, clusters=6, row_clustering=1)
    values = heat_map.heat_map(ctx)
    drawn = ctx.store.objects[ctx.objects["heat_map"].id]
    assert (values["rows"], values["drawn"], values["merged"]) == (30, 3, True)
    assert drawn.counts.tolist() == [10, 10, 10] and drawn.empty_clusters == 3
    assert sorted(drawn.values[:, 0]) == [0, 0.5, 1]
    assert drawn.clusters.of(data).tolist() == np.repeat(drawn.clusters.of(data)[::10], 10).tolist()


def test_says_what_is_too_large(forget, monkeypatch):
    """Before it takes the memory or the time."""
    data = Table("iris")
    columns = [0, 1, 2, 3]
    split = {"split_by": 4, "column_groups": [[0], [1, 2]]}
    for options, message in (
        ({"max_values": 599, "clusters": 149}, None),
        ({"max_values": 599, "clusters": 150}, "4 columns are too many: 150 rows of them"),
        ({**split, "max_parts": 8}, None),
        ({**split, "max_parts": 7}, "split into 4 and 2 groups, and at most 7 parts"),
        ({"columns": [4]}, "isn't numeric"),
    ):
        ctx = Context(data, **{"columns": columns, **options})
        if message is None:
            heat_map.heat_map(ctx)
        else:
            with pytest.raises(OperationError, match=message):
                heat_map.heat_map(ctx)
    monkeypatch.setattr(row_merging, "make_room", lambda ctx, needed: 1000)
    monkeypatch.setattr(heat_map, "make_room", lambda ctx, needed: 1000)
    for options, message in (
        ({"merge": True, "clusters": 7}, "Merging 150 rows of 4 columns by k-means needs about"),
        ({"row_clustering": 1}, "Clustering 150 rows needs about .* Merge the rows by k-means"),
    ):
        with pytest.raises(OperationError, match=message):
            heat_map.heat_map(Context(data, "t-2", columns=columns, **options))


def test_texts_of_a_cluster():
    """As many as Orange shows, with the right number of the others."""
    for texts in (["a"], ["", ""], ["one", "two"] * 9, ["x" * 50, "y"], ["x" * 15] * 11):
        expected = owheatmap.join_elided(", ", 42, texts, " ({} more)")
        found = re.search(r" \((\d+) more\)$", expected)
        if found:
            expected = expected[: found.start()] + f" ({int(found[1]) - 1} more)"
        assert heat_map.join_elided(texts, len(texts)) == expected


def test_clusters_of_other_tables():
    """The step finds the features by their names, whatever their places and types."""
    data = Table("iris")
    clusters = RowClusters(
        ["petal length", "sepal width"], np.array([3.0, 3.0]), np.array([[1.0, 3.0], [6.0, 3.0]])
    )
    expected = (data.X[:, 2] > 3.5).astype(int)
    np.testing.assert_array_equal(clusters.of(data), expected)
    domain = Domain(data.domain.attributes[::-1], data.domain.class_var)
    turned = Table.from_numpy(domain, sp.csr_matrix(data.X[:, ::-1]), data.Y)
    np.testing.assert_array_equal(clusters.of(turned), expected)
    picked = loads(dumps(InClusters(clusters, [1, 0])))
    rows = RowsInOrder(picked, 150)(turned)
    order = np.argsort(1 - expected, kind="stable")
    np.testing.assert_array_equal(rows.Y, data.Y[order])
