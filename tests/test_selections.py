"""Selections in the Cloud viewers: "Selected Data" and "Data" hold the same
rows and columns as those of Orange's widgets for the same selection, and the
selection is saved with the workflow and comes back with the same table. The
1M-row class (slow) checks that a selection reaches Cloud Feature Statistics.
"""

import time
import tracemalloc
from ast import literal_eval
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from AnyQt.QtCore import QEvent, QItemSelectionModel, QPoint, QPointF, QRectF, Qt
from AnyQt.QtGui import QKeyEvent
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QApplication
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.data.filter import FilterContinuous, Values
from Orange.widgets.data.owtable import OWTable
from Orange.widgets.visualize.owboxplot import ContDataRange, DiscDataRange, OWBoxPlot
from Orange.widgets.visualize.owdistributions import OWDistributions
from Orange.widgets.visualize.owscatterplot import OWScatterPlot
from orangecanvas.scheme import readwrite
from test_cloud_viewers import ViewerTest
from test_saved_settings import open_safely, saved

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.data.remote_table import is_cloud_table, resolve
from orangecontrib.cloud.protocol.jobs import JobState
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.selection import (
    RowsAt,
    SelectedRows,
    row_groups,
    row_order,
)
from orangecontrib.cloud.protocol.tables import MAX_PAGE_ROWS, StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.route import compute_stats
from orangecontrib.cloud.widgets import owcloudscatterplot
from orangecontrib.cloud.widgets.owcloudboxplot import OWCloudBoxPlot
from orangecontrib.cloud.widgets.owclouddatatable import OWCloudDataTable
from orangecontrib.cloud.widgets.owclouddistributions import OWCloudDistributions, bars
from orangecontrib.cloud.widgets.owcloudfeaturestatistics import OWCloudFeatureStatistics
from orangecontrib.cloud.widgets.owcloudscatterplot import OWCloudScatterPlot
from orangecontrib.cloud.widgets.selection import ALT, CTRL, SHIFT, RowSelection
from orangecontrib.cloud.widgets.viewer import ViewerResult

NO_KEY = Qt.KeyboardModifier.NoModifier


def pressing(modifiers):
    """The user holds these keys."""
    return patch.object(QApplication, "keyboardModifiers", return_value=modifiers)


class SelectionTest(ViewerTest):
    __test__ = False

    def outputs(self, w):
        """The two outputs of a selection, as sent."""
        outputs = w.Outputs.selected_data, w.Outputs.annotated_data
        return [self.get_output(output, widget=w) for output in outputs]

    def fetched(self, table):
        """The rows of a cloud table on this computer, computed by the machine."""
        assert is_cloud_table(table)
        table_id = resolve(table, self.client, self.machine_id)
        rows = self.client.table_rows(table_id, 0, MAX_PAGE_ROWS)
        assert table.ref.n_rows in (None, len(rows))
        assert names(table.domain) == names(rows.domain)
        return rows

    def assert_same(self, cloud, orange):
        """The outputs of a Cloud widget are those of Orange's widget."""
        for table, expected in zip(self.outputs(cloud), self.outputs(orange), strict=True):
            if expected is None:
                assert table is None
                continue
            rows = self.fetched(table)
            assert names(rows.domain) == names(expected.domain)
            for var in (*expected.domain.variables, *expected.domain.metas):
                values = expected.get_column(var)
                if var.is_discrete:  # Orange's Distributions puts rows without a
                    # value in a bin after the last one, here they have no bin
                    values = np.where(values < len(var.values), values, np.nan)
                np.testing.assert_array_equal(rows.get_column(var), values)

    def reopened(self, w, data=None):
        """The same widget in the saved workflow, with its data."""
        settings = w.settingsHandler.pack_data(w)
        if "context_settings" not in settings:
            settings = literal_eval(readwrite.literal_dumps(settings))  # needs no pickle
        elif hasattr(readwrite, "PickleFallback"):  # else this Orange doesn't ask
            settings = open_safely(type(w), saved(settings))
        return self.cloud_widget(type(w), data, **settings)


def names(domain):
    """The columns of a domain, with their types and values, by role."""
    parts = domain.attributes, domain.class_vars, domain.metas
    return [[(v.name, type(v), getattr(v, "values", ())) for v in part] for part in parts]


class TestSelections(SelectionTest):
    __test__ = True

    def orange(self, cls, data=None):
        w = self.create_widget(cls)
        self.send_signal(w.Inputs.data, self.full if data is None else data, widget=w)
        return w

    # Distributions

    def bars(self, var, cvar, bins, *clicks, cumulative=False):
        """Both widgets after the same clicks on bars, ``(index, keys, drag)``."""
        orange = self.orange(OWDistributions)
        orange.var, orange.cvar = self.full.domain[var], cvar and self.full.domain[cvar]
        orange._on_var_changed()
        w = self.cloud_widget(OWCloudDistributions)
        orange.cumulative_distr = w.cumulative_distr = cumulative
        domain = self.data.domain
        w.var, w.cvar = domain[var], cvar and domain[cvar]
        if bins is not None:
            orange.number_of_bins = w.number_of_bins = bins
            orange._on_bins_changed()
        w._bars_changed()
        self.wait(w)
        for bar, keys, drag in clicks:
            orange._on_item_clicked(orange.bar_items[bar], keys, drag)
            x = (w.bars[bar].x0 + w.bars[bar].x1) / 2
            w._plot_dragged(x, 0.01) if drag else w._plot_pressed(x, 0.01, keys)
            assert len(w.selection.selected) == len(orange.selected_bars)
        orange.apply.now()
        w.plot.released.emit()
        return w, orange

    def test_distributions(self):
        # Two groups of bars side by side, the first and the last one in them.
        w, orange = self.bars(
            "x1", "label", 1,
            (0, NO_KEY, False), (2, NO_KEY, True), (1, CTRL, False),
            (4, CTRL, False), (6, SHIFT, False),
        )  # fmt: skip
        assert sorted(w.selection.selected) == [0, 2, 4, 5, 6]
        self.assert_same(w, orange)
        again = self.reopened(w)
        assert again.selected_bars == w.selected_bars and len(again.selected_bars) == 5
        self.assert_same(again, orange)
        # Another bin width, or a click beside the bars: nothing selected.
        w.number_of_bins = orange.number_of_bins = 0
        orange._on_bins_changed()
        orange._on_bin_slider_released()
        w._bars_changed()
        self.wait(w)
        assert not w.selected_bars and self.outputs(w)[0] is None
        self.assert_same(w, orange)
        self.assert_same(*self.bars("color", None, None, (2, NO_KEY, False), (0, CTRL, False)))
        clicks = (5, NO_KEY, False), (6, NO_KEY, True)  # to the last bar
        self.assert_same(*self.bars("x1", None, 2, *clicks, cumulative=True))

    def test_distributions_arrow_keys(self):
        left, right = Qt.Key.Key_Left, Qt.Key.Key_Right
        w, orange = self.bars("x1", None, 1)
        for key, shift in (
            (right, NO_KEY), (right, NO_KEY), (right, SHIFT), (right, SHIFT), (left, SHIFT),
            (left, NO_KEY), (left, NO_KEY), (left, NO_KEY), (left, SHIFT), (right, SHIFT),
        ):  # fmt: skip
            for widget in (w, orange):
                widget.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, shift))
            assert w.selection.selected == {
                orange.ordered_values.index(value) for value in orange.selected_bars
            }
        self.assert_same(w, orange)

    def test_workflow_of_1_0_4(self):
        """Its settings have no selection, and one bin width for all data."""
        w = self.cloud_widget(OWCloudDistributions)
        w.var = self.data.domain["x2"]
        settings = w.settingsHandler.pack_data(w)
        settings["number_of_bins"] = 2
        for context in settings["context_settings"]:
            del context.values["number_of_bins"], context.values["selected_bars"]
        again = self.cloud_widget(OWCloudDistributions, **settings)
        assert (again.var.name, again.number_of_bins, again.selected_bars) == ("x2", 2, ())
        for cls in (OWCloudDataTable, OWCloudBoxPlot, OWCloudScatterPlot):
            w = self.create_widget(cls, stored_settings={"controlAreaVisible": True})
            self.send_signal(w.Inputs.data, self.data, widget=w)
            self.wait_page(w)
            assert self.outputs(w)[1].ref.n_rows == self.N_ROWS

    # Box Plot

    def test_box_plot(self):
        w = self.cloud_widget(OWCloudBoxPlot)
        domain = self.data.domain
        for attr, group, *ranges in (
            ("x1", "color", ("red",), ("blue",)),
            ("x2", None, (None,)),
            ("color", "label", ("red", "no"), ("blue", "yes")),
        ):
            orange = self.orange(OWBoxPlot)
            orange.attribute = self.full.domain[attr]
            orange.group_var = group and self.full.domain[group]
            orange.compute_box_data()
            orange.update_graph()
            w.attribute, w.group_var = domain[attr], group and domain[group]
            w._variables_changed()
            self.wait(w)
            assert self.outputs(w)[0] is None
            chosen = []
            for i, (*value, group_value) in enumerate(ranges):
                if value:
                    item = (value[0], group_value)
                    chosen.append(DiscDataRange(*item))
                else:
                    item = next(p for p in w.places if p[2] == (group_value or ""))
                    chosen.append(ContDataRange(item[0], item[1], group_value))
                center = w.places[item].center()
                w._plot_pressed(center.x(), center.y(), CTRL if i else NO_KEY)
            orange.selection = tuple(chosen)
            orange.commit()
            assert len(w.selection) == len(ranges)
            self.assert_same(w, orange)
        again = self.reopened(w)
        assert again.selection == w.selection == (("red", "no"), ("blue", "yes"))
        self.assert_same(again, orange)
        w._plot_pressed(-1e6, 0, NO_KEY)  # beside the boxes
        assert w.selection == () and self.outputs(w)[0] is None

    def test_missing_values_and_groups(self):
        """Rows without a value or a group are boxes too, and count in bars."""
        a, g = DiscreteVariable("a", values=("u", "v")), DiscreteVariable("g", values=("p", "q"))
        x, n = ContinuousVariable("x"), np.nan
        rows = [[0, 0, 1], [0, 1, 2], [1, 0, 3], [0, n, 4], [1, n, n], [n, 0, 6], [n, n, 7]]
        table = Table.from_numpy(Domain([a, g, x]), np.array(rows))
        request = StatsRequest(kind=StatsKind.DISTRIBUTION, columns=[0], group_by=1)
        orange = self.orange(OWBoxPlot, table)
        orange.attribute, orange.group_var = a, g
        orange.compute_box_data()
        w = self.create_widget(OWCloudBoxPlot)
        for model in w._column_models.values():
            model.set_domain(table.domain)
        w.attribute, w.group_var = a, g
        w.result = ViewerResult(SimpleNamespace(n_rows=7), {"stats": compute_stats(table, request)})
        w.replot()
        expected = orange.conts.array_with_unknowns
        np.testing.assert_array_equal([counts for _, counts in w.rows], expected)
        # Orange gives the rows of a value in all groups for the box of those
        # without a group; here they are the box's rows.
        for box, selected in (((None, "p"), [5]), (("u", None), [3]), ((None, None), [6])):
            w.selection = (box,)
            groups = row_groups(table, [(1, rows) for rows in w._conditions()])
            assert np.flatnonzero(groups).tolist() == selected
        numeric = request.model_copy(update={"columns": [2]})
        column = compute_stats(table, numeric)["columns"][2]
        assert sum(bar.n_rows for bar in bars(x, column, False)) == 6

    # Scatter Plot

    RECTANGLES = (
        (QRectF(2, 5, 8, 4), NO_KEY),
        (QRectF(5, 12, 3, 4), CTRL),
        (QRectF(12, 3, 4, 20), SHIFT),
        (QRectF(13, 8, 5, 5), SHIFT),
        (QRectF(3, 6, 2, 2), ALT),
    )

    def rectangles(self, w, orange):
        """Drag the same rectangles in both widgets."""
        for rectangle, keys in self.RECTANGLES:
            with pressing(keys):
                orange.graph.select_by_rectangle(rectangle)
                w.graph.select_by_rectangle(rectangle)
            if w.density is not None:
                self.wait(w)

    def orange_scatter_plot(self):
        orange = self.orange(OWScatterPlot)
        orange.attr_x, orange.attr_y = self.full.domain["x1"], self.full.domain["x3"]
        orange.attr_changed()
        return orange

    def test_scatter_plot_points(self):
        orange = self.orange_scatter_plot()
        w = self.cloud_widget(OWCloudScatterPlot)
        self.set(w, attr_x=self.data.domain["x1"], attr_y=self.data.domain["x3"])
        self.assert_same(w, orange)  # nothing selected
        self.rectangles(w, orange)
        assert w.n_groups == 3
        orange.commit.now()
        self.assert_same(w, orange)
        self.assert_same(self.reopened(w), orange)
        # Other axes keep the selection; one group more takes all of the first.
        self.set(w, attr_y=self.data.domain["x2"])
        self.assert_same(w, orange)
        with pressing(SHIFT):
            for widget in (w, orange):
                widget.graph.select_by_rectangle(QRectF(-100, -100, 111, 200))
        orange.attr_y = self.full.domain["x2"]
        orange.commit.now()
        self.set(w, attr_x=self.data.domain["x1"])
        with pressing(NO_KEY):
            w._points_clicked(None, w.plot.plotItem.listDataItems()[-1].points()[:1])
        assert w.n_groups == 1 and self.outputs(w)[0].ref.n_rows == 1
        w.graph.unselect_all()
        assert self.outputs(w)[0] is None and w.selection is None

    def test_scatter_plot_density(self):
        orange = self.orange_scatter_plot()
        with patch.object(owcloudscatterplot, "MAX_POINTS", 0):
            w = self.cloud_widget(OWCloudScatterPlot)
            self.set(w, attr_x=self.data.domain["x1"], attr_y=self.data.domain["x3"])
            self.assert_same(w, orange)
            self.rectangles(w, orange)
            assert len(w.rectangles) == 5 and w.density is not None
            orange.commit.now()
            self.assert_same(w, orange)
            assert w.selection_label.text() == f"{self.outputs(w)[0].ref.n_rows:,} rows selected"
            self.assert_same(self.reopened(w), orange)
            # A new group over everything: the earlier groups are empty and go.
            with pressing(SHIFT):
                for widget in (w, orange):
                    widget.graph.select_by_rectangle(QRectF(-100, -100, 300, 300))
            self.wait(w)
            orange.commit.now()
            assert w.n_groups == 1
            self.assert_same(w, orange)
            # Not restored on another table (here: with fewer rows).
            assert self.reopened(w, self.fewer_rows()).selection is None
            # A click beside the points while another axis is loading.
            w.attr_x = self.data.domain["x2"]
            w.refresh()
            w._select_nothing()
            assert w.selection is None and w.plot.getAxis("bottom").labelText == "x1"
            self.wait(w)
            assert w.plot.getAxis("bottom").labelText == "x2"

    def fewer_rows(self):
        """Another cloud table with the same columns."""
        bound = FilterContinuous(self.data.domain["x2"], FilterContinuous.Greater, 5)
        return Values([bound])(self.data)

    # Data Table

    def data_table(self, data=None, **settings):
        """Cloud Data Table with pages of 500 rows."""
        w = self.create_widget(OWCloudDataTable, stored_settings={"rows_per_page": 500, **settings})
        self.send_signal(w.Inputs.data, self.data if data is None else data, widget=w)
        self.wait_page(w)
        return w

    def wait_page(self, w):
        self.wait_until_finished(w, timeout=600000)
        assert not w.Error.active, [str(m) for m in w.Error.active]

    def click(self, w, row, column=0, keys=NO_KEY):
        """Click on a cell of the page, as the view handles it."""
        flags = QItemSelectionModel.SelectionFlag
        command = {
            NO_KEY: flags.ClearAndSelect, CTRL: flags.Toggle, SHIFT: flags.SelectCurrent
        }[keys]  # fmt: skip
        if w.select_rows:
            command |= flags.Rows
        index, model = w.model.index(row, column), w.view.selectionModel()
        model.setCurrentIndex(index, flags.NoUpdate)
        with pressing(keys):
            model.select(index, command)

    def orange_rows(self, rows, columns=range(6), sort=None):
        """Orange's Data Table with rows selected, by position in the table."""
        orange = self.orange(OWTable)
        if sort is not None:
            orange.set_sort_columns([sort])
        orange.set_selection(list(rows), list(columns))
        orange.commit.now()
        return orange

    def test_data_table(self):
        w = self.data_table()
        selected, annotated = self.outputs(w)
        assert selected is self.data  # nothing selected: all rows
        self.assert_same(w, self.orange_rows([]))
        # From row 11 of the first page to row 1,006 on the third.
        self.click(w, 10)
        w.go_to(1000)
        self.wait_page(w)
        self.click(w, 5, keys=SHIFT)
        assert w.selection.layers[0].selected == [(10, 1006)]
        assert w.selection_label.text() == "996 rows selected"
        self.click(w, 2, keys=CTRL)  # deselects it
        self.click(w, 20, keys=CTRL)
        rows = [*range(10, 1002), *range(1003, 1006), 1020]
        self.assert_same(w, self.orange_rows(rows))
        assert w.view.selected_blocks()[0] == [(0, 2), (3, 6), (20, 21)]
        # Sorted: the machine says which rows of the page are selected, the
        # output is in the order shown, and more rows are picked there.
        w.sort_by("x2", descending=True)
        self.wait_page(w)
        sort = ("x2", -1)
        self.assert_same(w, self.orange_rows(rows, sort=sort))
        order = np.argsort(-self.full.get_column("x2"), kind="stable")
        on_page = np.isin(order[:500], rows)
        assert np.array_equal(shown_rows(w), np.flatnonzero(on_page))
        unselected = np.flatnonzero(~on_page)[0]
        self.click(w, unselected, keys=CTRL)
        rows = sorted([*rows, order[unselected]])
        assert w.n_selected == len(rows)
        self.assert_same(w, self.orange_rows(rows, sort=sort))
        # The workflow keeps it all.
        again = self.data_table(**w.settingsHandler.pack_data(w))
        assert readwrite.literal_dumps(again.stored_selection) and again.n_selected == len(rows)
        assert np.array_equal(shown_rows(again), shown_rows(w))
        self.assert_same(again, self.orange_rows(rows, sort=sort))
        # All rows are one range; then nothing, sorted, and in the table's order.
        w.view.selectAll()
        assert w.stored_selection["layers"] == [(None, [(0, self.N_ROWS)], [])]
        assert len(shown_rows(w)) == 500
        self.assert_same(w, self.orange_rows(range(self.N_ROWS), sort=sort))
        w.clear_button.click()
        self.assert_same(w, self.orange_rows([], sort=sort))
        w.restore_button.click()
        self.wait_page(w)
        assert self.outputs(w)[0] is self.data and w.stored_sort is None

    def test_data_table_cancels_the_steps_before_it(self):
        """New input stops the machine's work on the rows of the old one."""
        cancelled, info, end = [], CloudClient.job_info, time.monotonic() + 4

        def running(client, job_id):
            found = info(client, job_id)
            if time.monotonic() > end:
                return found
            return found.model_copy(update={"state": JobState.RUNNING})

        w = self.create_widget(OWCloudDataTable)
        with (
            patch.object(CloudClient, "job_info", running),
            patch.object(CloudClient, "cancel_job", lambda _, job_id, *a: cancelled.append(job_id)),
        ):
            self.send_signal(w.Inputs.data, self.fewer_rows(), widget=w)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                self.process_events()
            self.send_signal(w.Inputs.data, self.data, widget=w)
            self.wait_page(w)
        assert len(cancelled) == 1 and w.model.rowCount() > 0

    def test_data_table_columns(self):
        """Without "Select full rows": the selected rows of the selected columns."""
        w = self.data_table(select_rows=False)
        self.click(w, 3, 1)  # the target, a meta, x1, x2, x3, color
        self.click(w, 4, 3, keys=CTRL)
        w.next_page()
        self.wait_page(w)
        self.click(w, 7, 0, keys=CTRL)
        assert w.selected_columns == ["label", "id", "x2"]
        self.assert_same(w, self.orange_rows([3, 4, 507], [0, 1, 3]))
        again = self.data_table(**w.settingsHandler.pack_data(w))
        self.assert_same(again, self.orange_rows([3, 4, 507], [0, 1, 3]))
        # Not on another table; and full rows select all columns.
        other = self.data_table(self.fewer_rows(), **again.settingsHandler.pack_data(again))
        assert not other.selection and other.stored_selection is None
        w.controls.select_rows.click()
        self.assert_same(w, self.orange_rows([3, 4, 507]))

    def test_mouse(self):
        """Clicks and drags in the windows get to the selections."""
        w = self.window(OWCloudDistributions, number_of_bins=1)
        drag(w.plot, [on_plot(w.plot, (w.bars[i].x0 + w.bars[i].x1) / 2, 5) for i in (4, 5, 6)])
        assert w.selection.selected == {4, 5, 6} and self.outputs(w)[0].ref.n_rows
        w = self.window(OWCloudBoxPlot)
        center = next(iter(w.places.values())).center()
        drag(w.plot, [on_plot(w.plot, center.x(), center.y())])
        assert len(w.selection) == 1
        w = self.window(OWCloudScatterPlot)
        drag(w.plot, [on_plot(w.plot, x, y) for x, y in ((5, 5), (8, 8), (10, 12))])
        x, y = self.full.get_column("x1"), self.full.get_column("x2")
        expected = np.count_nonzero((x > 5) & (x < 10) & (y > 5) & (y < 12))
        assert abs(self.outputs(w)[0].ref.n_rows - expected) < 40  # to a pixel
        # The table: from the first page to the second, then back a bit there.
        w = self.data_table()
        w.show()
        self.click_row(w, 3)
        w.next_page()
        self.wait_page(w)
        for row in (9, 5):
            self.click_row(w, row, SHIFT)
            assert w.selection.ranges(None, self.N_ROWS) == [(3, 500 + row + 1)]
        header = w.view.verticalHeader()
        drag(header, [QPoint(5, header.sectionViewportPosition(row) + 5) for row in (1, 2, 4)])
        assert w.selection.ranges(None, self.N_ROWS) == [(501, 505)]
        QTest.qWait(200)  # it is sent once the button is up
        assert self.outputs(w)[0].ref.n_rows == 4
        # A click counts while the next page is on its way.
        w.next_page()
        self.click_row(w, 2)
        assert w.task is not None and self.outputs(w)[0].ref.n_rows == 1
        self.wait_page(w)
        assert shown_rows(w) == [] and w.page_start == 1000

    def window(self, cls, **settings):
        w = self.cloud_widget(cls, **settings)
        w.resize(900, 560)
        w.show()
        self.process_events()
        return w

    def click_row(self, w, row, keys=NO_KEY):
        position = w.view.visualRect(w.model.index(row, 0)).center()
        QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, keys, position)

    def test_between_other_steps(self):
        """A selection in rows that Select Rows chose, whose rows go on to
        another viewer and to Select Columns."""
        rows, full = self.select_rows(self.data), self.select_rows(self.full)
        w = self.cloud_widget(OWCloudDistributions, rows)
        w._plot_pressed((w.bars[1].x0 + w.bars[1].x1) / 2, 0.01, NO_KEY)
        w.plot.released.emit()
        selected, annotated = self.outputs(w)
        x1, bar = full.get_column("x1"), w.bars[1]
        expected = full[(bar.x0 <= x1) & (x1 < bar.x1)]
        w = self.data_table(annotated)
        self.click(w, 7)
        assert len(self.fetched(self.outputs(w)[0])) == 1
        fewer = self.fetched(self.select_columns(selected))
        assert [v.name for v in fewer.domain.attributes] == ["x1", "x2", "color"]
        np.testing.assert_array_equal(fewer.get_column("id"), expected.get_column("id"))

    def test_unchanged_outputs_are_not_sent_again(self):
        """The widgets after a viewer would compute everything again."""
        w = self.data_table()
        self.click(w, 1)
        with patch.object(type(w.Outputs.selected_data), "send") as send:
            w.next_page()
            self.wait_page(w)
            w.commit.now()
            assert not send.called
            self.click(w, 1)
            assert send.call_count == 2


def on_plot(plot, x, y):
    """Where the plot shows a point."""
    return plot.mapFromScene(plot.getViewBox().mapViewToScene(QPointF(x, y)))


def drag(view, positions):
    """Drag the mouse over a view's positions, or click on the only one."""
    left = Qt.MouseButton.LeftButton
    QTest.mousePress(view.viewport(), left, NO_KEY, positions[0])
    for position in positions[1:]:
        QTest.qWait(50)
        QTest.mouseMove(view.viewport(), position)
    QTest.mouseRelease(view.viewport(), left, NO_KEY, positions[-1])


def shown_rows(w):
    """The rows of the page that the view shows as selected."""
    return [row for start, stop in w.view.selected_blocks()[0] for row in range(start, stop)]


# --------------------------------------------------------------------------
# Without a machine


def test_order_of_texts():
    """Missing ones last and equal ones in the table's order, both ways, without the
    memory of the longest text for every row."""
    texts = ["b", "", "é", "a", None, "b", "B", "10", "9", np.nan, "a"]
    metas = np.array([*texts, "x" * 100_000] * 200, dtype=object)[:, None]
    data = Table.from_numpy(
        Domain([], None, [StringVariable("s")]), np.empty((2400, 0)), metas=metas
    )
    tracemalloc.start()
    up, down = (row_order(data, "s", descending) for descending in (False, True))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    known = [i for i, (text,) in enumerate(metas) if isinstance(text, str) and text]
    missing = [i for i in range(len(metas)) if i not in set(known)]
    assert list(up) == sorted(known, key=lambda i: metas[i, 0]) + missing
    backwards = sorted(known, key=lambda i: metas[i, 0], reverse=True)  # also stable
    assert list(down) == backwards + missing
    assert peak < 5_000_000  # 960,000,000 as an array of NumPy's strings
    # Other objects, as Feature Constructor may give, go by their texts.
    others = np.array([{"b": 1}, 1.0, "1", {"a": 1}], dtype=object)[:, None]
    data = Table.from_numpy(data.domain, np.empty((4, 0)), metas=others)
    assert list(row_order(data, "s")) == [2, 1, 3, 0]


def test_recipes():
    """The domain that the add-on computes is the result's, the columns are
    placed as Orange does, and a million rows are one range."""
    x, c = ContinuousVariable("x"), DiscreteVariable("c", values=("a", "b"))
    X = np.array([[3.0, 0], [np.nan, 1], [1, 0], [2, 1], [1, np.nan]])
    for domain in (Domain([x], c), Domain([x, c]), Domain([x, c], None, [StringVariable("s")])):
        n_features = len(domain.attributes)
        table = Table.from_numpy(
            domain, X[:, :n_features], X[:, 1] if domain.class_var else None,
            np.array([["e"], [""], ["d"], ["a"], ["d"]], dtype=object) if domain.metas else None,
        )  # fmt: skip
        recipe = loads(
            dumps(
                SelectedRows(
                    [(1, RowsAt([(0, 2)], "x")), (2, RowsAt([(1, 2)], "x")), (0, RowsAt([(3, 4)]))],
                    name="x",
                    values=("G1", "G2"),
                    order=("x", True),
                )
            )  # fmt: skip
        )
        result = recipe(table)
        assert names(result.domain) == names(recipe.domain(domain))
        assert result.X[:, 0].tolist() == [1, 1] and result.get_column("x (1)").tolist() == [0, 1]
    ascending = RowsAt([(0, 5)], "s").indices(table).tolist()
    assert ascending == [3, 2, 4, 0, 1]
    assert RowsAt([(0, 5)], "s", True).indices(table).tolist() == [0, 2, 4, 3, 1]
    everything = RowSelection()
    everything.replace([(0, 1_000_000)], None)
    assert len(dumps(everything.marks())) < 1_000


@pytest.mark.slow
class TestSelectionsMillionRows(SelectionTest):
    """A selection of each viewer on 1,000,000 rows shows in Cloud Feature Statistics."""

    __test__ = True
    N_ROWS = 1_000_000

    def test_feature_statistics(self):
        x1, x2 = pd.read_csv(self.csv, usecols=["x1", "x2"]).to_numpy().T
        timings = {}

        def check(w, select, selected):
            started = time.monotonic()
            select()
            self.wait_until_finished(w, timeout=600000)
            statistics = self.cloud_widget(OWCloudFeatureStatistics, self.outputs(w)[0])
            timings[w.name] = round(time.monotonic() - started, 2)
            assert statistics.result.info.n_rows == np.count_nonzero(selected) > 10_000

        w = self.create_widget(OWCloudDataTable)
        self.send_signal(w.Inputs.data, self.data, widget=w)
        self.wait_until_finished(w, timeout=600000)
        check(w, w.view.selectAll, np.ones(self.N_ROWS))

        w = self.cloud_widget(OWCloudDistributions)
        bar = w.bars[1]

        def click():
            w._plot_pressed((bar.x0 + bar.x1) / 2, 1, NO_KEY)
            w.plot.released.emit()

        check(w, click, (bar.x0 <= x1) & (x1 < bar.x1))

        w = self.cloud_widget(OWCloudBoxPlot)
        w.group_var = None
        w._variables_changed()
        self.wait(w)
        center = next(iter(w.places.values())).center()
        q25, q75 = np.nanquantile(x1, [0.25, 0.75], method="midpoint")
        check(w, lambda: w._plot_pressed(center.x(), center.y(), NO_KEY), (q25 <= x1) & (x1 <= q75))

        w = self.cloud_widget(OWCloudScatterPlot)
        assert w.density is not None
        check(
            w,
            lambda: w.graph.select_by_rectangle(QRectF(5, 5, 5, 5)),
            (x1 >= 5) & (x1 <= 10) & (x2 >= 5) & (x2 <= 10),
        )
        print(timings)
