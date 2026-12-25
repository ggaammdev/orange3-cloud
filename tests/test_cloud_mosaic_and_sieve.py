"""Cloud Mosaic Display and Cloud Sieve Diagram: the cells, their colours, the χ² test,
the ranking of the combinations and the outputs are those of Orange's widgets on the same
table and columns. The ranking runs as jobs on the machine, which can be paused, fail and
be cancelled.
"""

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import QPointF, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QGraphicsLineItem, QGraphicsPathItem
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.data.filter import FilterDiscrete, Values
from Orange.widgets.visualize.owmosaic import OWMosaicDisplay
from Orange.widgets.visualize.owsieve import OWSieveDiagram
from Orange.widgets.visualize.utils import CanvasRectangle, CanvasText
from Orange.widgets.visualize.utils.vizrank import RunState
from Orange.widgets.widget import AttributeList
from scipy.stats import chi2
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import CloudConnectionError
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, JobState
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops import plot_scores
from orangecontrib.cloud.server.ops.stats.route import compute_stats
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import vizrank
from orangecontrib.cloud.widgets.base import CANCEL_WAIT
from orangecontrib.cloud.widgets.cells import ShownColumn
from orangecontrib.cloud.widgets.owcloudmosaicdisplay import VARIABLES, OWCloudMosaicDisplay
from orangecontrib.cloud.widgets.owcloudsievediagram import OWCloudSieveDiagram, cochran_problem
from orangecontrib.cloud.widgets.selection import CTRL

NO_KEY = Qt.KeyboardModifier.NoModifier


def table(n_rows=170, seed=1):
    """Numbers with repeated values, a time, a constant, categories without rows, others
    that are numbers in no order, columns in the metas, and missing values in most."""
    rng = np.random.default_rng(seed)
    kind = rng.choice([0, 1, 3], n_rows).astype(float)
    X = np.column_stack(
        [
            rng.normal(size=n_rows) + kind,
            rng.integers(-3, 4, n_rows),
            1.7e9 + rng.integers(0, 10**7, n_rows),
            kind,
            rng.integers(0, 3, n_rows),
        ]
    )
    X[rng.random(X.shape) < 0.08] = np.nan
    X[:, 1:2][:3] = np.nan
    domain = Domain(
        [
            ContinuousVariable("a"),
            ContinuousVariable("b"),
            TimeVariable("day"),
            DiscreteVariable("kind", values=("p", "q", "none", "r-s <i>")),
            DiscreteVariable("size", values=("10", "9", "2")),
        ],
        DiscreteVariable("y", values=("no", "maybe", "yes")),
        [ContinuousVariable("same"), DiscreteVariable("side", values=("left", "right"))]
        + [StringVariable("name")],
    )
    metas = np.empty((n_rows, 3), dtype=object)
    metas[:, 0], metas[:, 1], metas[:, 2] = 2.0, rng.integers(0, 2, n_rows).astype(float), "x"
    target = np.where(rng.random(n_rows) < 0.5, rng.integers(0, 3, n_rows), kind % 3)
    return Table.from_numpy(domain, X, target, metas)


def rectangles(scene, z):
    """The rectangles on a layer of a plot, with their colours."""
    found = []
    for item in scene.items():
        if isinstance(item, CanvasRectangle) and item.zValue() == z and item.rect().height():
            brush = item.brush()
            color = brush.color().name() if brush.style() else None
            found.append((*item.rect().getRect(), color))
    return sorted(found, key=lambda cell: [round(x, 2) for x in cell[:4]])


def assert_same_rectangles(got, expected):
    """The same places, sizes and colours, but for the last bits of the numbers."""
    assert [cell[4] for cell in got] == [cell[4] for cell in expected]
    np.testing.assert_allclose(
        [cell[:4] for cell in got], [cell[:4] for cell in expected], rtol=0, atol=1e-5
    )


def texts(scene):
    return [item.toPlainText() for item in scene.items() if isinstance(item, CanvasText)]


class Click:
    """A click on a cell."""

    def __init__(self, keys):
        self.keys = keys

    def button(self):
        return Qt.MouseButton.LeftButton

    def modifiers(self):
        return self.keys


class CellsTest(StepWidgetTest):
    __test__ = False
    cloud_class = orange_class = None

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)

    def wait(self, w):
        self.wait_until_finished(w, timeout=60000)
        assert not w.Error.active, self.messages(w)

    def both(self, local=None, cloud=None, **settings):
        """The two widgets with plots of the same size."""
        w, _ = self.run_widget(self.cloud_class, cloud or self.cloud, **settings)
        orange, _ = self.run_widget(self.orange_class, local or self.local, **settings)
        w.canvas_view.resize(700, 650)
        getattr(orange, "canvas_view", None) or setattr(orange, "canvas_view", orange.canvasView)
        orange.canvas_view.resize(700, 650)
        assert self.shown(w) == self.shown(orange)
        return w, orange

    def assert_same_outputs(self, w, orange):
        for got, expected in zip(self.outputs(w), self.outputs(orange), strict=True):
            assert (got is None) == (expected is None)
            if got is not None:
                self.assert_same(got, expected)

    def click_both(self, w, orange, places, *cells):
        """Click cells, all but the first with Ctrl; ``places`` are Orange's rectangles."""
        assert set(places) == set(w.cells)
        self.assert_same_outputs(w, orange)
        for i, cell in enumerate(cells):
            for item in (w.cells[cell], places[cell]):
                item.onclick(item, Click(CTRL if i else NO_KEY))
            assert w.cells[cell].pen().width() == places[cell].pen().width() > 1
            self.assert_same_outputs(w, orange)

    # The ranking

    def until(self, done, timeout=60):
        end = time.monotonic() + timeout
        while not done():
            assert time.monotonic() < end, "it took too long"
            self.process_events()
            time.sleep(0.01)

    def ranking(self, w, button=True):
        """What the dialog lists, once it has all scores."""
        if button:
            w.vizrank_button().click()
        dialog = w.vizrank_dialog
        self.until(lambda: dialog.run_state.state != RunState.Running)
        self.wait_until_finished(w, timeout=60000)
        assert dialog.run_state.state == RunState.Done
        model, role = dialog.rank_model, dialog.rank_table.itemDelegate().BarRole
        rows = [model.item(row) for row in range(model.rowCount())]
        return [(item.text(), round(item.data(role), 12)) for item in rows]


class TestSieveDiagram(CellsTest):
    __test__ = True
    cloud_class, orange_class = OWCloudSieveDiagram, OWSieveDiagram

    def shown(self, w):
        return w.attr_x.name, w.attr_y.name

    def choose(self, w, orange, x, y):
        for widget, data in ((w, self.cloud), (orange, self.local)):
            widget.attr_x, widget.attr_y = data.domain[x], data.domain[y]
        w._column_chosen()
        self.wait(w)
        orange.attr_changed()

    def test_same_as_orange(self):
        w, orange = self.both()
        for x, y in (("a", "b"), ("kind", "day"), ("size", "y"), ("same", "side"), ("a", "a")):
            self.choose(w, orange, x, y)
            cells = rectangles(w.canvas, -10)
            assert cells
            assert_same_rectangles(cells, rectangles(orange.canvas, -10))
            # Orange draws a line for each of the lines over the cells.
            paths = [i.path() for i in w.canvas.items() if isinstance(i, QGraphicsPathItem)]
            lines = [i for i in orange.canvas.items() if isinstance(i, QGraphicsLineItem)]
            assert sum(path.elementCount() // 2 for path in paths) == len(lines) > 0
            for start in ("χ²=", "N = "):
                (text,) = (text for text in texts(w.canvas) if text.startswith(start))
                assert text in texts(orange.canvas)
            shown = texts(w.canvas)
            cut_off = tuple(text[:-1] for text in shown if text.endswith("…"))
            for name in texts(orange.canvas):  # cut off or not, which depends on the font
                name = name.removesuffix("...")
                whole = any(text.startswith(name) for text in shown)
                assert whole or name.startswith(cut_off), (name, shown)
            if hasattr(orange.Warning, "cochran"):  # Orange 3.39 has no such warning
                assert self.messages(w) == self.messages(orange)
        self.choose(w, orange, "kind", "a")
        kinds, bins = (column.values for column in w.columns)
        places = {(kinds[x], bins[y]): r for r in orange.areas for x, y in [r.value_pair]}
        assert len(bins) == 4 and len(places) == 12  # no row has the kind "none"
        self.click_both(w, orange, places, ("p", bins[0]), ("r-s <i>", bins[3]), ("q", bins[1]))
        tooltip = w.cells["p", bins[1]].toolTip()
        assert "kind = p</b>" in tooltip and f"a in {bins[1]}</b>" in tooltip
        # In the saved workflow too.
        again, _ = self.reopened(w, self.cloud)
        assert again.selection == w.selection and self.shown(again) == ("kind", "a")
        self.assert_same_outputs(again, orange)

    def test_mouse(self):
        w = self.both()[0]
        w.show()
        self.process_events()
        view, left = w.canvas_view, Qt.MouseButton.LeftButton
        cell, item = next(iter(w.cells.items()))
        for place, keys, selected in (
            (item.rect().center(), NO_KEY, (cell,)),
            (item.rect().center(), CTRL, ()),
            (item.rect().center(), NO_KEY, (cell,)),
            (QPointF(1, 1), NO_KEY, ()),
        ):
            QTest.mouseClick(view.viewport(), left, keys, view.mapFromScene(place))
            assert w.selection == selected
        assert self.outputs(w)[0] is None
        size = item.rect().width()
        w.resize(w.width() + 200, w.height() + 200)
        self.process_events()
        assert w.cells[cell].rect().width() > size  # drawn again, larger

    def test_features(self):
        """The Features input chooses the columns, and nothing else can meanwhile."""
        w, _ = self.both()
        features = AttributeList([self.cloud.domain[name] for name in ("size", "kind", "a")])
        self.send_signal(w.Inputs.features, features, widget=w)
        self.wait(w)
        assert self.shown(w) == ("size", "kind") and not w.attr_box.isEnabled()
        assert set(w.columns[0].values) == {"10", "9", "2"}
        self.send_signal(w.Inputs.features, AttributeList([ContinuousVariable("z")]), widget=w)
        assert w.Warning.no_input_features.is_shown() and w.attr_box.isEnabled()
        self.send_signal(w.Inputs.features, None, widget=w)
        self.wait(w)
        assert not w.Warning.no_input_features.is_shown() and self.shown(w) == ("size", "kind")

    def test_ranking(self):
        w, orange = self.both()
        progress = []
        with (
            patch.object(vizrank, "MOST_SCORES", 4),  # more than one job
            patch.object(type(w.vizrank_dialog), "progressBarSet", lambda _, p: progress.append(p)),
        ):
            assert self.ranking(w) == self.ranking(orange)
        steps = list(dict.fromkeys(map(round, progress)))
        assert steps[:3] == [0, 27, 53] and 0 < steps[3] < 100, steps  # of all 15 pairs
        assert self.shown(w) == self.shown(orange)
        assert w.vizrank_dialog.rank_model.rowCount() == 15
        # A row shows its pair, and the pair that the user chooses is selected.
        w.vizrank_dialog.filter.setText("size")
        w.vizrank_dialog.rank_table.selectRow(2)
        shown = self.shown(w)
        assert "size" in shown and shown != self.shown(orange)
        self.wait(w)
        w.attr_x, w.attr_y = (self.cloud.domain[name] for name in ("size", "y"))
        w._column_chosen()
        assert self.shown(w) == ("size", "y")
        (selected,) = w.vizrank_dialog.rank_table.selectedIndexes()
        assert selected.data() == "size, y"
        self.wait(w)

    def test_ranking_paused(self):
        """Pause, closing the dialog or the widget and new data cancel the job. The
        ranking goes on with the first combination that has no score."""
        w, orange = self.both()
        submitted, slow, submit = [], [True], CloudClient.submit_job

        def submit_slow(client, kind, **kwargs):
            """After the first four scores, a job that takes a minute instead."""
            first = kwargs["params"]["first"]
            if first >= 4 and slow:
                kind, kwargs = JobKind.SLEEP, {"params": {"seconds": 60, "steps": 600}}
            submitted.append((first, submit(client, kind, **kwargs)))
            return submitted[-1][1]

        def scoring():
            """The next job runs, after four scores."""
            self.until(lambda: submitted and submitted[-1][0] == 4)
            job = submitted.pop()[1]
            self.until(lambda: self.client.job_info(job.id).state == JobState.RUNNING)
            self.until(lambda: w.vizrank_dialog.rank_model.rowCount() == 4)
            assert w.vizrank_dialog.button.text() == "Pause"
            submitted.clear()
            return job

        def assert_cancelled(job):
            self.until(lambda: self.client.job_info(job.id).state.finished, timeout=20)
            assert self.client.job_info(job.id).state == JobState.CANCELLED

        with (
            patch.object(vizrank, "MOST_SCORES", 4),
            patch.object(CloudClient, "submit_job", submit_slow),
        ):
            w.vizrank_button().click()
            job, dialog = scoring(), w.vizrank_dialog
            dialog.button.click()
            assert dialog.button.text() == "Continue" and "paused" in dialog.windowTitle()
            assert_cancelled(job)
            dialog.button.click()
            job = scoring()
            dialog.close()
            assert_cancelled(job)
            w.vizrank_button().click()
            job = scoring()
            self.send_signal(w.Inputs.data, self.cloud, widget=w)  # starts afresh
            assert_cancelled(job)
            assert w.vizrank_dialog is not dialog
            assert w.vizrank_dialog.rank_model.rowCount() == 0
            self.wait(w)
            w.vizrank_button().click()
            job = scoring()
            slow.clear()
            w.vizrank_dialog.button.click()
            w.vizrank_dialog.button.click()
            assert self.ranking(w, button=False) == self.ranking(orange)
            assert_cancelled(job)
            slow.append(True)
            self.send_signal(w.Inputs.data, self.cloud, widget=w)
            self.wait(w)
            w.vizrank_button().click()
            job = scoring()
            started = time.monotonic()
            w.onDeleteWidget()  # it doesn't wait for a job that goes on
            assert time.monotonic() - started < CANCEL_WAIT / 2
            assert_cancelled(job)

    def test_ranking_without_a_machine(self):
        """The dialog says why it stopped, and goes on with the scores it has."""
        w, orange = self.both()
        submit, calls = CloudClient.submit_job, []

        def fail(client, *args, **kwargs):
            calls.append(kwargs["params"]["first"])
            if len(calls) == 3:
                raise CloudConnectionError("It can't be reached.")
            return submit(client, *args, **kwargs)

        with (
            patch.object(vizrank, "MOST_SCORES", 4),
            patch.object(CloudClient, "submit_job", fail),
        ):
            w.vizrank_button().click()
            dialog = w.vizrank_dialog
            self.until(lambda: dialog.run_state.state == RunState.Paused)
            assert dialog.message.text() == "It can't be reached."
            assert dialog.rank_model.rowCount() == 8 and dialog.button.isEnabled()
            dialog.button.click()
            assert self.ranking(w, button=False) == self.ranking(orange)
            assert calls == [0, 4, 8, 8, 12] and not dialog.message.text()
        w, _ = self.both()
        self.session.disconnect(forget=True, wait=True)
        self.process_events()
        w.vizrank_button().click()
        assert "Not connected" in w.vizrank_dialog.message.text()
        assert w.vizrank_dialog.button.text() == "Start" and w.vizrank_dialog.task is None


class TestMosaicDisplay(CellsTest):
    __test__ = True
    cloud_class, orange_class = OWCloudMosaicDisplay, OWMosaicDisplay

    def test_color_without_values(self):
        """A target that no row has a value of yet, as in new data to predict."""
        with self.local.unlocked():
            self.local.Y[:] = np.nan
        w = self.create_widget(OWCloudMosaicDisplay)
        w.resize(1100, 700)
        w.show()
        self.send_signal(w.Inputs.data, self.upload(self.local), widget=w)
        self.wait(w)
        assert w.variable_color.name == "y" and self.outputs(w)[1].ref.n_rows == len(self.local)
        assert "0 / 0.0%" in next(iter(w.cells.values())).toolTip()

    def shown(self, w):
        return [var and var.name for var in (getattr(w, name) for name in VARIABLES)]

    def choose(self, w, orange, names, color):
        for widget, data in ((w, self.cloud), (orange, self.local)):
            columns = [data.domain[name] for name in names] + [None] * (4 - len(names))
            for setting, var in zip(VARIABLES, columns, strict=True):
                setattr(widget, setting, var)
            widget.variable_color = color and data.domain[color]
        w._color_chosen()
        orange.set_color_data()
        w._column_chosen()
        self.wait(w)
        orange.attr_changed()

    def test_same_as_orange(self):
        w, orange = self.both()
        assert w.variable_color.name == "y"
        names = ["side", "kind", "a", "size"]
        for n_columns, color in ((4, "y"), (4, None), (3, "side"), (2, None), (1, "same")):
            self.choose(w, orange, names[:n_columns], color)
            for z in (30, -20, 20):  # the cells, their colours, and "Compare with total"
                cells = rectangles(w.canvas, z)
                assert_same_rectangles(cells, rectangles(orange.canvas, z))
                assert cells or (z == 20 and color is None)
            shown = {t for t in texts(w.canvas) if t not in ("<-8", ">8")}
            assert shown >= {*names[:n_columns], "left", "right"} & set(texts(orange.canvas))
        for width in (330, 178):  # no room for the gaps, and cells of a pixel
            for widget in (w, orange):
                widget.canvas_view.resize(width, 600)
            self.choose(w, orange, names, "y")
            cells = rectangles(w.canvas, 30)
            assert_same_rectangles(cells, rectangles(orange.canvas, 30))
        assert (1, 2) in {(round(width, 6), round(height, 6)) for *_, width, height, _ in cells}
        w.use_boxes = False
        self.choose(w, orange, names, "y")
        assert not rectangles(w.canvas, 20)
        places = {tuple(values): item for _, values, item in orange.areas}
        inside = [cell for cell in w.cells if len(cell) == 4]
        left_out = next(cell for cell in w.cells if len(cell) < 4)  # a part without rows
        self.click_both(w, orange, places, inside[0], inside[30], left_out, inside[-1])
        assert "No rows" in w.cells[left_out].toolTip()
        again, _ = self.reopened(w, self.cloud)
        assert again.selection == w.selection and len(w.selection) == 4
        self.assert_same_outputs(again, orange)
        self.choose(w, orange, names[:3], None)
        again, _ = self.reopened(w, self.cloud)
        assert self.shown(again) == [*names[:3], None] and again.variable_color is None

    def test_colors(self):
        """Colours that Orange's widget mixes up: values that are numbers in no order, and
        rows without a value, which it gives the last colour."""
        w, _ = self.run_widget(OWCloudMosaicDisplay, self.cloud)
        w.resize(1100, 700)
        w.show()
        for var in ("size", "kind"):
            w.variable1, w.variable2 = self.cloud.domain[var], None
            w.variable_color = self.cloud.domain["size"]
            w._color_chosen()
            self.wait(w)
        sizes = self.local.get_column("size")
        kinds = self.local.get_column("kind")
        colors = [QColor(*color).name() for color in self.cloud.domain["size"].colors]
        for kind, name in ((0, "p"), (1, "q"), (3, "r-s <i>")):
            cell = w.cells[name,].rect()
            inside = [r for r in rectangles(w.canvas, -20) if abs(r[0] - cell.x()) < 1e-6]
            rows = np.array([np.sum(sizes[kinds == kind] == code) for code in (2, 1, 0)])
            missing = np.sum(np.isnan(sizes[kinds == kind]))
            heights = cell.height() * np.array([*rows, missing]) / np.sum(kinds == kind)
            assert missing and [r[4] for r in sorted(inside, key=lambda r: r[1])] == [
                colors[2], colors[1], colors[0], "#808080"
            ]  # fmt: skip
            np.testing.assert_allclose([r[3] for r in sorted(inside, key=lambda r: r[1])], heights)
            assert f"<b>9</b>: {rows[1]} / " in w.cells[name,].toolTip()

    def test_ranking(self):
        for color in ("y", None, "a"):
            w, orange = self.both(vizrank_attr_range_index=5)
            self.choose(w, orange, ["side", "kind"], color)
            with patch.object(vizrank, "MOST_SCORES", 30):
                got, expected = self.ranking(w), self.ranking(orange)
            if color is not None:
                assert got == expected and self.shown(w) == self.shown(orange)
                assert len(got) == 63
                continue
            # A constant column has no residuals to test: these come last here. They have
            # no place among the scores in Orange, and break its order. The others are in
            # the order that Orange gives them without that column.
            constant = ["same" in text.split(", ") for text, _ in got]
            n_others = constant.index(True)
            assert all(constant[n_others:]) and {bar for _, bar in got[n_others:]} == {0}
            assert len(got) == len(expected)
            domain = self.local.domain
            domain = Domain(domain.attributes, domain.class_var, domain.metas[1:])
            orange, _ = self.run_widget(
                OWMosaicDisplay, self.local.transform(domain), vizrank_attr_range_index=5
            )
            orange.variable_color = None
            orange.set_color_data()
            assert got[:n_others] == self.ranking(orange)
        # Another number of columns starts afresh, and the workflow saves the choice.
        dialog = w.vizrank_dialog
        dialog.attrs_combo.setCurrentIndex(1)
        dialog.on_attrs_changed()
        assert dialog.button.text() == "Restart with new settings"
        dialog.button.click()
        assert len(self.ranking(w, button=False)) == 21 and w.vizrank_attr_range_index == 1

    def test_too_many_cells(self):
        """More than can be drawn: a message instead, and no place in the ranking."""
        with (
            patch("orangecontrib.cloud.widgets.cells.MAX_CELLS", 40),
            patch("orangecontrib.cloud.widgets.owcloudmosaicdisplay.MAX_CELLS", 40),
        ):
            w, outputs = self.run_widget(OWCloudMosaicDisplay, self.cloud)  # a, b and y
            w.canvas_view.resize(700, 650)
            (message,) = self.messages(w)
            assert message.startswith("The chosen columns have 48 combinations of values")
            assert "Cloud Categories" in message and outputs == [None, None] and not w.cells
            listed = [text for text, _ in self.ranking(w)]
            # 7 columns, and the pairs of which one has at most three values or both do.
            assert "a, b" not in listed and "side, size" in listed
            left_out = 7 + 21 + 35 + 35 - len(listed)
            assert w.vizrank_dialog.message.text().startswith(f"{left_out} combinations have too")
            assert not w.Error.active and w.cells  # the best one
            w.vizrank_button().click()  # nothing left to score: the message stays
            assert w.vizrank_dialog.message.text()

    def test_other_tables(self):
        no_values = Domain([DiscreteVariable("z"), self.local.domain["kind"]])
        nobody = Values([FilterDiscrete(self.cloud.domain["kind"], ["none"])])
        for cloud, shown in (
            (nobody(self.cloud), "The table has no rows."),
            (self.upload(self.local.transform(no_values)), "'z' has no values."),
        ):
            w, outputs = self.run_widget(OWCloudMosaicDisplay, cloud)
            assert texts(w.canvas) == [shown] and not w.cells and outputs[0] is None
        only_text = self.cloud.transform(Domain([], None, [self.cloud.domain["name"]]))
        w, _ = self.run_widget(OWCloudMosaicDisplay, only_text)
        assert w.Warning.no_columns.is_shown() and not w.vizrank_button().isEnabled()
        self.send_signal(w.Inputs.data, None, widget=w)
        assert not self.messages(w) and self.outputs(w) == [None, None]


def test_counts():
    """The counts with missing values, also of a sparse table, whose zeros are values."""
    local = table()
    request = StatsRequest(kind=StatsKind.CONTINGENCY, columns=[3, 5, -2, 1])
    answer = compute_stats(local, request)
    kinds, targets, sides, numbers = (local.get_column(i) for i in ("kind", "y", "side", "b"))
    assert answer["counts"].shape == (5, 4, 3, 5) and answer["counts"].sum() == len(local)
    missing = np.isnan(numbers) & (kinds == 1) & (targets == 2) & (sides == 0)
    assert answer["counts"][1, 2, 0, -1] == missing.sum()
    low, high = answer["columns"][3]["points"][:2]
    inside = (numbers >= low) & (numbers < high)
    assert answer["counts"][..., 1].sum() == inside.sum() > 0
    rows = sp.random(300, 2, 0.4, "csr", random_state=1, data_rvs=lambda n: np.arange(n) - 30.0)
    domain = Domain([ContinuousVariable("u"), ContinuousVariable("v")])
    request = StatsRequest(kind=StatsKind.CONTINGENCY, columns=[0, 1])
    dense, sparse = (
        compute_stats(Table.from_numpy(domain, X), request) for X in (rows.toarray(), rows)
    )
    np.testing.assert_array_equal(dense["counts"], sparse["counts"])
    assert dense["columns"][0]["values"] == sparse["columns"][0]["values"]


class ScoringContext(JobContext):
    """A job on the test table, cancelled when it has checked ``stop_after`` times."""

    def __init__(self, table_id):
        params = {"plot": "mosaic", "columns": [0, 1, 3, 4], "color": 5, "sort": True}
        store = WorkerStore()
        store.tables[table_id] = table()
        super().__init__("j", "score_plots", {"data": table_id}, params, {}, store)
        self.stop_after, self.checks = math.inf, 0

    def check_cancelled(self):
        self.checks += 1
        if self.checks > self.stop_after:
            raise JobCancelled()


def test_scoring_job():
    """It can be cancelled between columns and combinations, and it first checks that the
    machine has the memory for it."""
    ctx = ScoringContext("t-1")
    ctx.params["seconds"] = 60
    result = plot_scores.score_plots(ctx)
    assert len(result["scores"]) == result["total"] == 15 and ctx.checks == 4 + 15
    ctx.params.update(columns=[3, 0, 4, 1], color=None, least=2)
    assert plot_scores.score_plots(ctx)["columns"] == [0, 1, 3, 4]  # by name
    ctx = ScoringContext("t-1")
    # The next scores, at least one however little time there is.
    ctx.params.update(columns=result["columns"], sort=False, first=6, limit=3)
    assert plot_scores.score_plots(ctx)["scores"] == result["scores"][6:9]
    ctx.params["seconds"] = 0
    with patch.object(plot_scores, "READING_SHARE", 0):
        assert plot_scores.score_plots(ctx)["scores"] == result["scores"][6:7]
    ctx = ScoringContext("t-1")
    for ctx.stop_after in (2, 10):
        ctx.checks = 0
        with pytest.raises(JobCancelled):
            plot_scores.score_plots(ctx)
        assert ctx.checks == ctx.stop_after + 1
    with (
        patch.object(plot_scores, "make_room", return_value=1000),
        pytest.raises(OperationError, match="Scoring combinations of 4 columns") as error,
    ):
        plot_scores.score_plots(ctx)
    assert error.value.code == ErrorCode.PAYLOAD_TOO_LARGE


def test_relevance_is_computed_once():
    """ReliefF can't be stopped, so the job after a cancelled one waits for its order."""
    first, second = ScoringContext("t-2"), ScoringContext("t-2")
    started, finish, relevance = threading.Event(), threading.Event(), plot_scores._relevance

    def slow(*args):
        started.set()
        finish.wait(30)
        return relevance(*args)

    with (
        patch.object(plot_scores, "_relevance", side_effect=slow) as computed,
        ThreadPoolExecutor(2) as pool,
    ):
        cancelled = pool.submit(plot_scores.score_plots, first)
        started.wait(30)
        first.stop_after = 0
        result = pool.submit(plot_scores.score_plots, second)
        finish.set()
        assert isinstance(cancelled.exception(30), JobCancelled)
        assert sorted(result.result(30)["columns"]) == [0, 1, 3, 4]
    computed.assert_called_once()


def test_smallest_p_values():
    """Those too small for a number still tell combinations apart: by their logarithms,
    which go on where the p-values end."""
    for dof in (1, 9, 300):
        chisq = 2.5 * dof + 900
        expected = np.log10(chi2.sf(chisq, dof))
        np.testing.assert_allclose(plot_scores.log10_tail(chisq, dof), expected, rtol=1e-10)
        assert plot_scores.chi2_score(chisq, dof) == chi2.sf(chisq, dof)
    scores = [plot_scores.chi2_score(*args) for args in ((1e6, 9), (1e5, 9), (1e5, 2000), (9, 9))]
    assert scores == sorted(scores) and scores[2] < 0 < scores[3]
    assert plot_scores.chi2_score(0.0, 0) == plot_scores.NO_TEST
    bars = [vizrank.JobRanking.bar_length(None, score) for score in (*scores, plot_scores.NO_TEST)]
    assert bars[:3] == [1, 1, 1] and 0 < bars[3] < 1 and bars[4] == 0


def test_rows_of_a_bin():
    """They are those that the machine counts in it: the lower limit belongs to a bin, the
    upper one to the next."""
    x = ContinuousVariable("x")
    values = np.array([0.5, 1.0, 1.5, 2.0, 2.5, np.nan])
    data = Table.from_numpy(Domain([x]), values[:, None])
    for names, points in ((("< 1", "1 - 2", "≥ 2"), [1.0, 2.0]), (("single_value",), [])):
        column = ShownColumn(x, DiscreteVariable("x", names), np.array(points))
        for i, name in enumerate(names):
            inside = (np.digitize(values, points) == i) & ~np.isnan(values)
            np.testing.assert_array_equal(Values(column.rows(name))(data).X[:, 0], values[inside])


def test_cochran():
    expected = np.full((2, 5), 5.0)
    expected[0, :2] = 4.0
    assert cochran_problem(expected) is None
    expected[0, 2] = 4.0
    assert cochran_problem(expected).startswith("more than 20%")
    expected[0, 2] = 0.9
    assert cochran_problem(expected).endswith("below 1")
