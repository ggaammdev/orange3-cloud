"""What the Cloud widgets show and send when the connection to the machine is lost, and that
they go on by themselves when the same machine is back."""

from conftest import SPEC
from Orange.base import Learner
from Orange.classification import MajorityLearner
from Orange.data import Domain
from Orange.data.filter import FilterContinuous, Values
from Orange.projection import Projector
from Orange.widgets.data.owdiscretize import DefaultKey, Methods
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.data.cloud_model import CloudModel
from orangecontrib.cloud.data.remote_table import is_cloud_table
from orangecontrib.cloud.protocol.pickles import digest
from orangecontrib.cloud.protocol.recipes.categories import Merge
from orangecontrib.cloud.protocol.recipes.found import UsesFound
from orangecontrib.cloud.widgets.owcloudboxplot import OWCloudBoxPlot
from orangecontrib.cloud.widgets.owcloudcategories import OWCloudCategories
from orangecontrib.cloud.widgets.owcloudcorrelations import OWCloudCorrelations
from orangecontrib.cloud.widgets.owcloudcorrespondenceanalysis import (
    OWCloudCorrespondenceAnalysis,
)
from orangecontrib.cloud.widgets.owcloudcreateclass import OWCloudCreateClass
from orangecontrib.cloud.widgets.owclouddatatable import OWCloudDataTable
from orangecontrib.cloud.widgets.owclouddbscan import OWCloudDBSCAN
from orangecontrib.cloud.widgets.owclouddiscretize import OWCloudDiscretize
from orangecontrib.cloud.widgets.owclouddistributions import OWCloudDistributions
from orangecontrib.cloud.widgets.owcloudfeatureaspredictor import OWCloudFeatureAsPredictor
from orangecontrib.cloud.widgets.owcloudfeaturestatistics import OWCloudFeatureStatistics
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudlouvainclustering import OWCloudLouvainClustering
from orangecontrib.cloud.widgets.owcloudmanifoldlearning import OWCloudManifoldLearning
from orangecontrib.cloud.widgets.owcloudneighbors import OWCloudNeighbors
from orangecontrib.cloud.widgets.owcloudoutliers import OWCloudOutliers
from orangecontrib.cloud.widgets.owcloudpca import OWCloudPCA
from orangecontrib.cloud.widgets.owcloudpurgedomain import OWCloudPurgeDomain
from orangecontrib.cloud.widgets.owcloudrank import OWCloudRank
from orangecontrib.cloud.widgets.owcloudselforganizingmap import OWCloudSelfOrganizingMap
from orangecontrib.cloud.widgets.owcloudsilhouetteplot import OWCloudSilhouettePlot
from orangecontrib.cloud.widgets.owcloudtsne import OWCloudTSNE
from orangecontrib.cloud.widgets.owcloudvenndiagram import OWCloudVennDiagram


def merge(w):
    w.merge, w.keep = int(Merge.ALL_BUT), 1
    w.merged_name += "x"
    w.commit.now()


def rename_class(w):
    w.class_name += "x"
    w.apply()


def discretize(w):
    now = w.var_hints[DefaultKey][0]
    w.varview.select_default()
    method = Methods.EqualFreq if now != Methods.EqualFreq else Methods.EqualWidth
    w.button_group.button(method).click()


def score(w):
    w.methodSelectionChanged(2, "Chi2" if "ANOVA" in w.selected_methods else "ANOVA")


def other_group(name):
    """Take the setting's column away, or choose it again."""

    def change(w):
        setattr(w, name, None if getattr(w, name) else w.data.domain["kind"])
        w.refresh()

    return change


def other_embedding(w):
    method = 2 if w.manifold_method_index != 2 else 4  # Isomap, Spectral Embedding
    w.controls.manifold_method_index.setCurrentIndex(method)
    w.controls.manifold_method_index.activated.emit(method)


def other_grid(w):
    w.shape_combo.setCurrentIndex(w.hexagonal)  # hexagons or squares
    w.shape_combo.activated.emit(w.hexagonal)
    w.run_button.click()


def other_distance(w):
    w.distance_idx = 1 - w.distance_idx
    w._compute_again()


def other_method(w):
    method = 0 if w.outlier_method else 2  # One class SVM, Local Outlier Factor
    w.method_combo.setCurrentIndex(method)
    w.method_combo.activated.emit(method)


def other_metric(w):
    w._metric_index = 1 - w._metric_index  # Euclidean, normalized or not
    w._metric_changed()


def other_columns(w):
    w.counts = None  # else it needs no machine
    model = w.varview.selectionModel()
    model.select(w.varlist.index(0), model.SelectionFlag.Toggle)


def other_resolution(w):
    w.controls.resolution.setValue(0.2 if w.resolution > 0.5 else 1.0)
    w.commit.now()


def other_column(w):
    index = 1 - w.column_combo.currentIndex()
    w.column_combo.setCurrentIndex(index)
    w.column_combo.activated.emit(index)


#: Widgets, and a change of their settings for which the machine has to compute.
CHANGES = {
    OWCloudCategories: merge,
    OWCloudCorrelations: lambda w: w.controls.impute_missing.click(),
    OWCloudCorrespondenceAnalysis: other_columns,
    OWCloudCreateClass: rename_class,
    OWCloudDBSCAN: lambda w: w.controls.normalize.click(),
    OWCloudDiscretize: discretize,
    OWCloudFeatureAsPredictor: other_column,
    OWCloudLouvainClustering: other_resolution,
    OWCloudManifoldLearning: other_embedding,
    OWCloudNeighbors: other_metric,
    OWCloudOutliers: other_method,
    OWCloudPCA: lambda w: w.controls.normalize.click(),
    OWCloudPurgeDomain: lambda w: w.controls.sortValues.click(),
    OWCloudRank: score,
    OWCloudDataTable: lambda w: w.sort_by("z", not w.descending),
    OWCloudFeatureStatistics: other_group("color_var"),
    OWCloudDistributions: other_group("cvar"),
    OWCloudBoxPlot: other_group("group_var"),
    OWCloudSelfOrganizingMap: other_grid,
    OWCloudSilhouettePlot: other_distance,
}


def content(table):
    """What a table has, to compare it: a cloud table's steps, or the rows. Cloud PCA's
    projector has only the settings, and needs no machine."""
    if table is None or isinstance(table, Projector):
        return None
    if isinstance(table, (CloudModel, Learner)):
        return table.name
    if not is_cloud_table(table):
        return str(list(table))
    recipe = table.ref.steps[-1][1] if table.ref.steps else None
    if isinstance(recipe, UsesFound):
        # Each run leaves what it found under another ID; their numbers tell them apart.
        return type(recipe).__name__, table.ref.n_rows
    return digest(table.ref.steps)


class TestLostConnection(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.cloud = self.upload(small_table(120, infinity=2.0))
        #: What a widget needs besides Data, by its name.
        self.more = {OWCloudNeighbors.name: {"reference": self.with_z(1, 5)}}

    def with_z(self, low, high):
        """Some of the rows."""
        condition = FilterContinuous("z", FilterContinuous.Between, low, high)
        return Values([condition])(self.cloud)

    def disconnect(self):
        self.session.disconnect(forget=False, wait=True)
        self.process_events()

    def reconnect(self, w):
        self.session.start_machine(wait=True, spec=SPEC)  # the same machine
        self.process_events()
        self.wait_until_finished(w, timeout=60000)

    def contents(self, w):
        """What the widget sends, without what is no result: Cloud Correlations' own input."""
        no_result = self.cloud if isinstance(w, OWCloudCorrelations) else None
        return [None if table is no_result else content(table) for table in self.outputs(w)]

    def assert_goes_on(self, w):
        """Without a machine, the widget sends nothing; with it, what a new widget with the
        same settings does."""
        assert set(self.contents(w)) == {None}
        self.reconnect(w)
        assert not w.Error.active, self.messages(w)
        sent = self.contents(w)
        assert set(sent) != {None}
        more, settings = self.more.get(w.name), w.settingsHandler.pack_data(w)
        again, _ = self.run_widget(type(w), self.cloud, more, **settings)
        assert sent == self.contents(again)

    def test_no_results_of_other_settings(self):
        """After a change that the machine couldn't compute, and one whose job was cut off."""
        for cls, change in CHANGES.items():
            with self.subTest(cls.__name__):
                w, _ = self.run_widget(cls, self.cloud, self.more.get(cls.name))
                assert set(self.contents(w)) != {None}, self.messages(w)
                self.disconnect()
                change(w)
                assert w.Error.not_connected.is_shown()
                self.assert_goes_on(w)
                change(w)
                assert w.task is not None
                self.disconnect()
                assert w.Error.connection_lost.is_shown()
                self.assert_goes_on(w)

    def test_regions_of_a_venn_diagram(self):
        """The rows of the region before aren't sent for the one that is selected."""
        w = self.create_widget(OWCloudVennDiagram)
        for i, low in enumerate((-1, 0)):
            self.send_signal(w.Inputs.data, self.with_z(low, 5), i, widget=w)
        self.wait_until_finished(w, timeout=60000)

        def select(region):
            for i, area in enumerate(w.vennwidget.vennareas()):
                area.setSelected(i == region)

        select(1)
        self.wait_until_finished(w, timeout=60000)
        first, _ = self.contents(w)
        assert first is not None
        select(3)
        assert w.task is not None
        self.disconnect()
        assert self.contents(w)[0] is None
        self.reconnect(w)
        selected, _ = self.contents(w)
        assert selected not in (None, first) and not w.Error.active

    def test_only_what_ran(self):
        """What waits for the user doesn't start when the machine is back."""
        w = self.create_widget(OWCloudLearner, stored_settings={"auto_apply": False})
        signals = [(w.Inputs.data, self.cloud), (w.Inputs.learner, MajorityLearner())]
        self.send_signals(signals, widget=w)
        self.disconnect()
        self.reconnect(w)
        assert w.model is None and not w.Error.active

        w, (sent,) = self.run_widget(OWCloudDBSCAN, self.cloud, auto_commit=False)
        self.disconnect()
        w.controls.normalize.click()  # the machine compares the rows, for the plot
        assert w.compared is None and w.waits_for_machine
        self.reconnect(w)
        assert w.compared is not None and self.outputs(w) == [sent]

        numbers = Domain([self.cloud.domain["z"], self.cloud.domain["x"]])
        w, _ = self.run_widget(OWCloudTSNE, self.cloud.transform(numbers))
        w.run()
        self.disconnect()
        w.controls.exaggeration.setValue(3)  # it waits for Start now
        self.reconnect(w)
        assert w.output is None and w.Information.modified.is_shown()
