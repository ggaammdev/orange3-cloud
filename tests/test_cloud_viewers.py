"""Cloud viewers: Feature Statistics, Distributions, Box Plot and Scatter
Plot on a cloud table show the numbers that Orange's own widgets show on
the same table on this computer; the 1M-row class (slow) checks that they,
Cloud Violin Plot and Cloud Line Plot work on a big table.
"""

import time
from unittest.mock import patch

import numpy as np
import pytest
import scipy.stats
from AnyQt.QtGui import QColor
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets.data.owfeaturestatistics import OWFeatureStatistics
from Orange.widgets.visualize.owboxplot import OWBoxPlot
from Orange.widgets.visualize.owdistributions import OWDistributions
from Orange.widgets.visualize.owscatterplot import OWScatterPlot
from step_widgets import StepWidgetTest, small_table
from test_derive import CloudTableTest

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.data.remote_table import is_cloud_table, resolve
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.server.ops.stats.histogram2d import histogram2d_stats
from orangecontrib.cloud.widgets import owcloudbarplot, owcloudscatterplot
from orangecontrib.cloud.widgets.owcloudbarplot import OWCloudBarPlot
from orangecontrib.cloud.widgets.owcloudboxplot import OWCloudBoxPlot
from orangecontrib.cloud.widgets.owclouddistributions import OWCloudDistributions
from orangecontrib.cloud.widgets.owcloudfeaturestatistics import (
    OWCloudFeatureStatistics,
    histogram_scene,
)
from orangecontrib.cloud.widgets.owcloudfreeviz import OWCloudFreeViz
from orangecontrib.cloud.widgets.owcloudlinearprojection import OWCloudLinearProjection
from orangecontrib.cloud.widgets.owcloudlineplot import OWCloudLinePlot
from orangecontrib.cloud.widgets.owcloudmosaicdisplay import OWCloudMosaicDisplay
from orangecontrib.cloud.widgets.owcloudradviz import OWCloudRadviz
from orangecontrib.cloud.widgets.owcloudscatterplot import OWCloudScatterPlot
from orangecontrib.cloud.widgets.owcloudsievediagram import OWCloudSieveDiagram
from orangecontrib.cloud.widgets.owcloudsilhouetteplot import OWCloudSilhouettePlot
from orangecontrib.cloud.widgets.owcloudviolinplot import OWCloudViolinPlot
from orangecontrib.cloud.widgets.plots import MISSING_COLOR, density_image


class ViewerTest(CloudTableTest):
    __test__ = False

    def cloud_widget(self, cls, data=None, **settings):
        """A Cloud viewer on the cloud table, after its first result."""
        w = self.create_widget(cls, stored_settings=settings or None)
        self.send_signal(w.Inputs.data, self.data if data is None else data, widget=w)
        self.wait(w)
        return w

    def wait(self, w):
        self.wait_until_finished(w, timeout=600000)
        assert not w.Error.active, [str(m) for m in w.Error.active]
        assert w.result is not None

    def set(self, w, **values):
        """Change the viewer's choices and wait for the machine."""
        for name, value in values.items():
            setattr(w, name, value)
        w.refresh()
        self.wait(w)


class TestViewers(ViewerTest):
    __test__ = True

    def test_feature_statistics(self):
        orange = self.create_widget(OWFeatureStatistics)
        self.send_signal(orange.Inputs.data, self.full, widget=orange)
        expected = self.get_output(orange.Outputs.statistics, widget=orange)
        w = self.cloud_widget(OWCloudFeatureStatistics)
        stats = self.get_output(w.Outputs.statistics, widget=w)
        assert stats.domain == expected.domain
        np.testing.assert_allclose(stats.X, expected.X, rtol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(stats.metas, expected.metas)
        assert w.model.n_instances == self.N_ROWS
        assert "From all 3,000 rows." in w.cloud_status
        # The selected columns go out as a recorded step on the cloud table.
        w.selected_vars = [self.data.domain["x2"]]
        w.commit()
        reduced = self.get_output(w.Outputs.reduced_data, widget=w)
        assert is_cloud_table(reduced) and [v.name for v in reduced.domain.variables] == ["x2"]

    def orange_distributions(self, var, cvar, bins=None):
        w = self.create_widget(OWDistributions)
        self.send_signal(w.Inputs.data, self.full, widget=w)
        w.var, w.cvar = self.full.domain[var], cvar and self.full.domain[cvar]
        w._on_var_changed()
        if bins is not None:
            w.number_of_bins = bins
            w._on_bins_changed()
        w.apply.now()
        return self.get_output(w.Outputs.histogram_data, widget=w)

    def test_histogram_of_many_values(self):
        """It has 100 bars at most: with one for each of a million values, Orange was
        busy for most of a minute."""
        scenes = [histogram_scene(np.ones(n), None) for n in (100, 100_000)]
        few, many = ([bar.rect() for bar in scene.items()] for scene in scenes)
        assert few == many and len(few) == 100 and few[0].width() > 0

    def test_distributions(self):
        domain = self.data.domain
        w = self.cloud_widget(OWCloudDistributions)
        for var, cvar, bins in (("x1", None, 3), ("x1", "label", 0), ("color", "label", None)):
            expected = self.orange_distributions(var, cvar, bins)
            changes = {"var": domain[var], "cvar": cvar and domain[cvar]}
            self.set(w, **changes, **({} if bins is None else {"number_of_bins": bins}))
            table = self.get_output(w.Outputs.histogram_data, widget=w)
            assert table.domain.attributes[0].values == expected.domain.attributes[0].values
            np.testing.assert_array_equal(table.X, expected.X)
        # A fitted normal curve: the parameters Orange fits on all rows.
        self.set(w, var=domain["x2"], cvar=None, fitted_distribution=1)
        column = next(iter(w.result.stats["distribution"]["columns"].values()))
        x2 = self.full.get_column("x2")
        np.testing.assert_allclose(column["curves"][0]["params"], scipy.stats.norm.fit(x2))

    def orange_box_plot(self, attr, group):
        w = self.create_widget(OWBoxPlot)
        self.send_signal(w.Inputs.data, self.full, widget=w)
        w.attribute, w.group_var = self.full.domain[attr], self.full.domain[group]
        w.compute_box_data()
        w.update_graph()
        return w

    def test_box_plot(self):
        domain = self.data.domain
        w = self.cloud_widget(OWCloudBoxPlot)
        for attr, group in (("x1", "label"), ("x2", "color")):
            orange = self.orange_box_plot(attr, group)
            self.set(w, attribute=domain[attr], group_var=domain[group])
            assert [b.label for b in w.boxes] == orange.label_txts
            for box, expected in zip(w.boxes, orange.stats, strict=True):
                for name in ("n", "a_min", "a_max", "mean", "dev", "median"):
                    np.testing.assert_allclose(getattr(box, name), getattr(expected, name))
                for name in ("q25", "q75"):  # Orange's is None where it equals the median
                    np.testing.assert_allclose(
                        getattr(box, name), getattr(expected, name) or expected.median
                    )
            assert w.stat_test == orange.stat_test and w.stat_test
        orange = self.orange_box_plot("color", "label")
        self.set(w, attribute=domain["color"], group_var=domain["label"])
        assert w.stat_test == orange.stat_test and w.stat_test.startswith("χ²")
        expected = orange.conts.array_with_unknowns  # its last column: values missing
        expected = expected[expected.sum(axis=1) > 0]
        np.testing.assert_array_equal(np.array([c for _, c in w.rows]), expected)

    def test_scatter_plot(self):
        domain = self.data.domain
        orange = self.create_widget(OWScatterPlot)
        self.send_signal(orange.Inputs.data, self.full, widget=orange)
        orange.attr_x, orange.attr_y = self.full.domain["x1"], self.full.domain["x3"]
        orange.attr_changed()
        w = self.cloud_widget(OWCloudScatterPlot)
        self.set(w, attr_x=domain["x1"], attr_y=domain["x3"])
        assert w.result.rows is not None and w.density is None  # small: every point
        np.testing.assert_array_equal(np.vstack(w.points), orange.get_coordinates_data())

    def test_scatter_plot_density(self):
        owcloudscatterplot.MAX_POINTS, previous = 0, owcloudscatterplot.MAX_POINTS
        try:
            w = self.cloud_widget(OWCloudScatterPlot, resolution=40)
        finally:
            owcloudscatterplot.MAX_POINTS = previous
        assert w.points is None and w.result.rows is None
        x, y = self.full.get_column("x1"), self.full.get_column("x2")
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        edges = [np.linspace(v.min(), v.max(), 41) for v in (x, y)]
        np.testing.assert_array_equal(w.density, np.histogram2d(x, y, edges)[0])
        group_counts = w.result.stats["density"]["group_counts"]
        np.testing.assert_array_equal(group_counts.sum(axis=0), w.density)

    def test_density_of_what_can_be_drawn(self):
        """Rows with an infinite value have no place, and a colour column without any value
        colours nothing: the others are drawn, as Orange does."""
        x, y = np.random.default_rng(0).normal(size=(2, 50))
        x[3], y[7], x[9] = np.inf, -np.inf, np.nan
        nothing = DiscreteVariable("nothing", values=())
        domain = Domain([ContinuousVariable("x"), ContinuousVariable("y")], nothing)
        data = Table.from_numpy(domain, np.column_stack([x, y]), np.full(50, np.nan))
        request = StatsRequest(kind=StatsKind.HISTOGRAM2D, columns=[0, 1], group_by=2, grid=20)
        stats = histogram2d_stats(data, request)
        drawn = np.isfinite(x) & np.isfinite(y)
        assert stats["n_rows"] == 50 and stats["n_valid"] == 47 == drawn.sum()
        expected = np.histogram2d(x[drawn], y[drawn], 20)[0]
        np.testing.assert_array_equal(stats["counts"], expected)
        assert stats["group_counts"].shape == (0, 20, 20)

    def test_local_data_and_bad_requests(self):
        w = self.create_widget(OWCloudBoxPlot)
        self.send_signal(w.Inputs.data, self.full, widget=w)
        assert "local data" in str(w.Error.cloud_error)
        table_id = resolve(self.data, self.client, self.machine_id)
        with pytest.raises(CloudError, match="no column 99"):
            self.client.stats(table_id, StatsRequest(kind=StatsKind.BASIC, columns=[99]))
        with pytest.raises(CloudError, match="isn't numeric"):
            self.client.stats(table_id, StatsRequest(kind=StatsKind.QUANTILES, columns=[3]))


def test_color_of_cells_without_groups():
    """Rows that all miss the colour's value are gray, not of its first value."""
    counts, first = np.array([[2.0, 3.0]]), QColor(255, 0, 0)
    image = density_image(counts, np.array([[[2.0, 0.0]]]), [first])
    assert image[0, :, :3].tolist() == [[255, 0, 0], list(MISSING_COLOR.getRgb()[:3])]


class TestChosenColumns(StepWidgetTest):
    """The columns of a viewer's choices, for tables that have none for some of them."""

    __test__ = True

    def choices(self, w):
        chosen = {name: str(getattr(w, name)) for name in w._column_models}
        return chosen, str(getattr(w, "selected_vars", None))

    def test_table_after_one_without_columns(self):
        """Its choices are those of a new widget, also in a workflow that an earlier version
        saved with an empty choice."""
        local = small_table(60, infinity=2.0)
        domain, cloud = local.domain, self.upload(local)
        texts = [var for var in domain.metas if var.is_string]
        categories = self.upload(local.transform(Domain([domain["kind"]], domain["y"])))
        only_texts = self.upload(local.transform(Domain([], None, texts)))
        need_numbers = (
            OWCloudBarPlot, OWCloudLinearProjection, OWCloudScatterPlot, OWCloudViolinPlot,
        )  # fmt: skip
        others = (
            OWCloudBoxPlot, OWCloudDistributions, OWCloudFreeViz, OWCloudLinePlot,
            OWCloudMosaicDisplay, OWCloudRadviz, OWCloudSieveDiagram,
        )  # fmt: skip
        cases = [(cls, categories) for cls in need_numbers]
        cases += [(cls, only_texts) for cls in need_numbers + others]
        for cls, table in cases:
            with self.subTest(cls.__name__, columns=str(table.domain)):
                new, _ = self.run_widget(cls, cloud)
                w, _ = self.run_widget(cls, table)
                settings = w.settingsHandler.pack_data(w)
                self.send_signal(w.Inputs.data, cloud, widget=w)
                self.wait_until_finished(w, timeout=60000)
                assert self.choices(w) == self.choices(new)
                assert self.messages(w) == self.messages(new)
                nothing = {name: (None, -2) for name in w._column_models}
                for context in settings["context_settings"]:
                    context.values = {**nothing, **context.values}
                old, _ = self.run_widget(cls, cloud, **settings)
                assert old.result is not None and not old.Error.active

    def test_label_of_the_selection(self):
        """It says that no rows are selected once the data is gone."""
        cloud = self.upload(small_table(60, infinity=2.0))
        for cls in (OWCloudBarPlot, OWCloudLinePlot, OWCloudScatterPlot, OWCloudSilhouettePlot):
            w, _ = self.run_widget(cls, cloud)
            nothing = w.selection_label.text()
            w.selection_label.setText("3 rows selected")
            self.send_signal(w.Inputs.data, None, widget=w)
            assert w.selection_label.text() == nothing

    def test_too_many_colors(self):
        """Orange would take seconds to minutes for a legend of thousands of values."""
        cloud = self.upload(small_table(60, infinity=2.0))
        for module, cls, name in (
            (owcloudbarplot, OWCloudBarPlot, "color_var"),
            (owcloudscatterplot, OWCloudScatterPlot, "attr_color"),
        ):
            with patch.object(module, "MAX_GROUPS", 2):
                w, _ = self.run_widget(cls, cloud)
                combo = getattr(w.controls, name)
                names = [getattr(var, "name", None) for var in combo.model()]
                for column in ("kind", "y", "kind", None):
                    combo.setCurrentIndex(names.index(column))
                    combo.activated.emit(combo.currentIndex())
                    self.wait_until_finished(w, timeout=60000)
                    refused = column == "kind"
                    assert w.Error.too_many_groups.is_shown() == refused
                    assert (w.result is None) == refused == (self.outputs(w)[1] is None)


@pytest.mark.slow
class TestViewersMillionRows(ViewerTest):
    """The viewers on 1,000,000 rows (density, not points)."""

    __test__ = True
    N_ROWS = 1_000_000

    def test_all_viewers(self):
        domain = self.data.domain
        timings = {}
        for cls, settings in (
            (OWCloudFeatureStatistics, {}),
            (OWCloudDistributions, {}),
            (OWCloudBoxPlot, {}),
            (OWCloudViolinPlot, {}),
            (OWCloudLinePlot, {}),
            (OWCloudScatterPlot, {}),
        ):
            started = time.monotonic()
            w = self.cloud_widget(cls, **settings)
            timings[cls.name] = time.monotonic() - started
            assert w.result.info.n_rows == self.N_ROWS
        assert w.density is not None and w.density.sum() > 0.9 * self.N_ROWS
        started = time.monotonic()
        self.set(w, attr_color=domain["color"], resolution=200)
        timings["Cloud Scatter Plot, by color, 200×200"] = time.monotonic() - started
        print("\n" + "\n".join(f"{name}: {s:.1f} s" for name, s in timings.items()))
