"""Cloud Louvain Clustering: communities among the rows of a cloud table, found on the machine
among all its rows.

The options are those of Orange's Louvain Clustering. A ``neighbor_graph`` job connects each row
with its nearest rows, after computing the rows' principal components if the user wants, and a
``louvain`` job finds the communities in this graph, so another resolution needs only the
second job (:mod:`~orangecontrib.cloud.widgets.clustering`).

Orange's widget has a second output, Network, if the Network add-on is installed. Here the
graph stays on the machine: with a million rows it has some 20 million connections.
"""

from __future__ import annotations

from AnyQt.QtCore import Qt
from Orange.widgets import gui
from Orange.widgets.settings import Setting

# Not its widget class: Orange would register it again, as this module's widget.
from Orange.widgets.unsupervised import owlouvainclustering
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg
from orangewidget.report import bool_str

from orangecontrib.cloud.protocol.jobs import JobKind, LouvainParams, NeighborGraphParams
from orangecontrib.cloud.protocol.recipes.clusters import CommunityColumn
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.clustering import Compared, OWCloudClusteringWidget

__all__ = ["OWCloudLouvainClustering"]

#: Orange's limits and defaults.
MAX_COMPONENTS, DEFAULT_COMPONENTS = (
    owlouvainclustering._MAX_PCA_COMPONENTS,
    owlouvainclustering._DEFAULT_PCA_COMPONENTS,
)
MAX_NEIGHBORS, DEFAULT_NEIGHBORS = (
    owlouvainclustering._MAX_K_NEIGBOURS,
    owlouvainclustering._DEFAULT_K_NEIGHBORS,
)
#: The distances, by Orange's names and by those of the job.
METRICS = {"Euclidean": "euclidean", "Manhattan": "manhattan", "Cosine": "cosine"}


class OWCloudLouvainClustering(OWCloudClusteringWidget):
    """Finds communities in the graph of a cloud table's nearest rows."""

    name = "Cloud Louvain Clustering"
    description = (
        "Detect communities in a network of nearest neighbors among all rows of a cloud table, "
        "on the cloud machine."
    )
    icon = "icons/CloudLouvainClustering.svg"
    category = sections.UNSUPERVISED
    priority = 2110
    keywords = "cloud louvain clustering, community, clusters, graph, network"
    working_text = "Finding the clusters"

    compare_kind, cluster_kind = JobKind.NEIGHBOR_GRAPH, JobKind.LOUVAIN
    left_as, recipe_class = "graph", CommunityColumn

    class Information(OWCloudClusteringWidget.Information):
        modified = Msg("Press Apply to recompute clusters and send new data")

    # Orange's settings, with its names.
    apply_pca: bool = Setting(True)
    pca_components: int = Setting(DEFAULT_COMPONENTS)
    normalize: bool = Setting(True)
    metric_idx: int = Setting(0)
    k_neighbors: int = Setting(DEFAULT_NEIGHBORS)
    resolution: float = Setting(1.0)
    auto_commit: bool = Setting(False)

    def __init__(self):
        super().__init__()
        box = gui.vBox(self.controlArea, "Preprocessing")
        fitted = {"attribute": Qt.WidgetAttribute.WA_LayoutUsesWidgetRect}
        gui.checkBox(
            box, self, "normalize", label="Normalize data", callback=self._changed, **fitted
        )
        gui.checkBox(
            box, self, "apply_pca", label="Apply PCA preprocessing", callback=self._pca_changed,
            **fitted,
        )  # fmt: skip
        self.components_slider = gui.hSlider(
            box, self, "pca_components", label="PCA Components: ", minValue=2,
            maxValue=MAX_COMPONENTS, callback=self._changed, tracking=False,
        )  # fmt: skip
        self.components_slider.setEnabled(self.apply_pca)

        box = gui.vBox(self.controlArea, "Graph parameters")
        gui.comboBox(
            box, self, "metric_idx", label="Distance metric", items=list(METRICS),
            callback=self._changed, orientation=Qt.Orientation.Horizontal,
        )  # fmt: skip
        self.neighbors_spin = gui.spin(
            box, self, "k_neighbors", minv=1, maxv=MAX_NEIGHBORS, label="k neighbors",
            controlWidth=80, alignment=Qt.AlignmentFlag.AlignRight, callback=self._changed,
            keyboardTracking=False,
        )  # fmt: skip
        slider = gui.hSlider(
            box, self, "resolution", minValue=0, maxValue=5.0, step=1e-1, label="Resolution",
            intOnly=False, labelFormat="%.1f", callback=self._changed, tracking=False,
        )  # fmt: skip
        slider.parent().setToolTip(
            "The resolution affects the number of clusters. It is usually the smallest with a "
            "resolution around 1. Larger values give more and smaller clusters."
        )

        box = gui.vBox(self.controlArea, "Result")
        self.info_label = gui.widgetLabel(box, "")
        self.add_run_button(box)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        self.clusters_changed()

    # ------------------------------------------------------------------
    # The settings

    def data_changed(self) -> None:
        """Offer no more components than there are features, and fewer neighbors than rows."""
        super().data_changed()
        n_features = 0 if self.data is None else len(self.data.domain.attributes)
        self.components_slider.setMaximum(min(MAX_COMPONENTS, n_features or MAX_COMPONENTS))
        # Unknown after a filter: the job takes no more neighbors than there are.
        n_rows = self.data.ref.n_rows if self.can_compute() else None
        most = MAX_NEIGHBORS if n_rows is None else max(1, min(MAX_NEIGHBORS, n_rows - 1))
        self.neighbors_spin.setMaximum(most)

    def _pca_changed(self) -> None:
        self.components_slider.setEnabled(self.apply_pca)
        self._changed()

    def _changed(self) -> None:
        self.commit.deferred()
        self.Information.modified(shown=not self.auto_commit and self.data is not None)

    # ------------------------------------------------------------------
    # The run

    def compare_params(self) -> NeighborGraphParams:
        return NeighborGraphParams(
            metric=list(METRICS.values())[self.metric_idx],
            normalize=self.normalize,
            components=self.pca_components if self.apply_pca else None,
            neighbors=self.k_neighbors,
        )

    def cluster_settings(self) -> float:
        """The resolution."""
        return float(self.resolution)

    def cluster_params(self, settings: float, compared: Compared) -> LouvainParams:
        return LouvainParams(resolution=settings)

    # ------------------------------------------------------------------
    # The result

    def clusters_changed(self) -> None:
        """Say how many clusters there are."""
        text = "No clusters found yet."
        if self.found is not None:
            n_rows, n = self.found.values["rows"], self.found.values["clusters"]
            text = f"{n:,} cluster{'' if n == 1 else 's'} in {n_rows:,} rows"
        self.info_label.setText(text)

    def send_report(self) -> None:
        """Report the settings, as Orange's Louvain Clustering does, and the clusters."""
        components = f", {self.pca_components} components" if self.apply_pca else ""
        self.report_items(
            (
                ("Normalize data", bool_str(self.normalize)),
                ("PCA preprocessing", bool_str(self.apply_pca) + components),
                ("Metric", list(METRICS)[self.metric_idx]),
                ("k neighbors", self.k_neighbors),
                ("Resolution", f"{self.resolution:.1f}"),
            )
        )
        if self.found is not None:
            self.report_paragraph("Clusters", self.info_label.text())


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudLouvainClustering).run()
