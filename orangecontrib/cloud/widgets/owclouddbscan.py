"""Cloud DBSCAN: density-based clusters of the rows of a cloud table, found on the machine
among all its rows.

The options and the plot are those of Orange's DBSCAN. A ``k_distances`` job finds how far the
nearest rows of each row are. The widget plots these distances for all rows, where Orange's
plots those of 1,000 random ones, and proposes the same point of the curve for the neighborhood
distance. A ``dbscan`` job then finds the clusters. Moving the line in the plot, or another
distance, needs only the second job (:mod:`~orangecontrib.cloud.widgets.clustering`).

It differs from Orange's widget where that surprises: the distance that a workflow was saved
with is used again when it is opened (Orange proposes another one), and the plot's axis has the
number of the neighbor that it shows, one more than the core point neighbors.
"""

from __future__ import annotations

import numpy as np
from AnyQt.QtCore import QTimer
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QLabel
from Orange.widgets import gui
from Orange.widgets.settings import Setting

# Not its widget class: Orange would register it again, as this module's widget.
from Orange.widgets.unsupervised import owdbscan
from Orange.widgets.utils.slidergraph import SliderGraph
from Orange.widgets.utils.widgetpreview import WidgetPreview

from orangecontrib.cloud.protocol.jobs import DBSCANParams, JobKind, KDistancesParams
from orangecontrib.cloud.protocol.recipes.clusters import DensityColumns
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.clustering import Compared, OWCloudClusteringWidget

__all__ = ["OWCloudDBSCAN"]

#: The distances, by Orange's names and by those of the job.
METRICS = {"Euclidean": "euclidean", "Manhattan": "manhattan", "Cosine": "cosine"}
#: The least and, unless the rows are farther apart, the largest neighborhood distance.
LEAST_EPS, LARGEST_EPS = owdbscan.EPS_BOTTOM_LIMIT, 1000.0
#: How long the widget waits for another distance before it finds the clusters (ms).
WAIT = 300


def _ordinal(n: int) -> str:
    """E.g. "5th"."""
    ending = "th" if n % 100 in (11, 12, 13) else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{ending}"


class OWCloudDBSCAN(OWCloudClusteringWidget):
    """Finds density-based clusters among the rows of a cloud table."""

    name = "Cloud DBSCAN"
    description = "Density-based clustering of all rows of a cloud table, on the cloud machine."
    icon = "icons/CloudDBSCAN.svg"
    category = sections.UNSUPERVISED
    priority = 2150
    keywords = "cloud dbscan, density based clustering, clusters, noise"
    working_text = "Finding the clusters"

    want_main_area = True
    resizing_enabled = True
    graph_name = "plot.plotItem"

    compare_kind, cluster_kind = JobKind.K_DISTANCES, JobKind.DBSCAN
    left_as, recipe_class = "neighbors", DensityColumns

    # Orange's settings, with its names.
    min_samples: int = Setting(4)
    eps: float = Setting(0.5)
    metric_idx: int = Setting(0)
    normalize: bool = Setting(True)
    auto_commit: bool = Setting(True)
    #: Whether ``eps`` belongs to the workflow's data.
    eps_is_known: bool = Setting(False, schema_only=True)

    def __init__(self):
        super().__init__()
        #: Whether to take the distance that the machine proposes, as for new data.
        self._takes_proposal = not self.eps_is_known
        self._is_first_data = True
        #: The distance of the last run; ``None``: the proposed one.
        self._asked_for: float | None = None
        #: Whether the user is not the one who moves the plot's line.
        self._moving_line = False
        self._wait = QTimer(self, singleShot=True, interval=WAIT)
        self._wait.timeout.connect(self._eps_chosen)

        box = gui.vBox(self.controlArea, "Parameters")
        gui.spin(
            box, self, "min_samples", 1, 100, 1, label="Core point neighbors",
            callback=self._neighbors_changed, keyboardTracking=False,
        )  # fmt: skip
        self.eps_spin = gui.doubleSpin(
            box, self, "eps", LEAST_EPS, max(LARGEST_EPS, self.eps), 0.01, decimals=3,
            label="Neighborhood distance", callback=self._eps_changed,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Distance Metric")
        gui.comboBox(box, self, "metric_idx", items=list(METRICS), callback=self._rows_changed)
        gui.checkBox(box, self, "normalize", "Normalize features", callback=self._rows_changed)
        box = gui.vBox(self.controlArea, "Result")
        self.info_label = QLabel()
        box.layout().addWidget(self.info_label)
        self.add_run_button(box)
        gui.rubber(self.controlArea)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        self.plot = SliderGraph("Data items sorted by score", "", callback=self._line_moved)
        self.mainArea.layout().addWidget(self.plot)
        self._draw()
        self.clusters_changed()

    # ------------------------------------------------------------------
    # The settings

    def data_changed(self) -> None:
        super().data_changed()
        self._wait.stop()
        self._draw()
        if self.data is None:
            return
        if not self._is_first_data:
            self._take_proposal()
        self._is_first_data = False

    def _take_proposal(self) -> None:
        """The distance isn't that of these rows: take the one that the machine proposes, also
        if the workflow is saved and opened before it has."""
        self._takes_proposal, self.eps_is_known = True, False

    def _neighbors_changed(self) -> None:
        """Another number of neighbors: the distance stays, as in Orange."""
        self.compared = None
        self._draw()
        self._wait.stop()
        self.commit.deferred()
        if not self.auto_commit:  # the plot is there to choose a distance before Apply
            self.compare_only()

    def _rows_changed(self) -> None:
        """The rows are compared in another way."""
        self._take_proposal()
        self._neighbors_changed()

    def _eps_changed(self) -> None:
        self._takes_proposal, self.eps_is_known = False, True
        self._move_line()
        self._wait.start()

    def _line_moved(self, rank: int) -> None:
        if self._moving_line or self.compared is None:
            return
        ranks, distances = self._curve()
        self.eps = max(float(distances[np.searchsorted(ranks, rank)]), LEAST_EPS)
        self._takes_proposal, self.eps_is_known = False, True
        self._wait.start()

    def _eps_chosen(self) -> None:
        """Find the clusters for another distance. While the rows are being compared, that
        goes on, and :meth:`on_compared` looks at the distance again."""
        comparing = self.task is not None and self.compared is None
        if not (comparing and self.auto_commit):
            self.commit.deferred()

    # ------------------------------------------------------------------
    # The run

    def toggle_run(self) -> None:
        """Also don't start the run for a distance that was chosen just before."""
        self._wait.stop()
        super().toggle_run()

    def compare_params(self) -> KDistancesParams:
        metric = list(METRICS.values())[self.metric_idx]
        return KDistancesParams(
            metric=metric, normalize=self.normalize, min_samples=self.min_samples
        )

    def cluster_settings(self) -> float | None:
        """The distance, or ``None`` for the one that the first job proposes."""
        self._asked_for = None if self._takes_proposal else max(float(self.eps), LEAST_EPS)
        return self._asked_for

    def cluster_params(self, settings: float | None, compared: Compared) -> DBSCANParams:
        return DBSCANParams(eps=compared.values["eps"] if settings is None else settings)

    def on_compared(self, compared: Compared) -> None:
        """Show the distances, and take the one that the machine proposes."""
        largest = float(np.ceil(compared.values["distances"][0]))
        self.eps_spin.setMaximum(max(LARGEST_EPS, self.eps, largest))
        if self._takes_proposal:
            self._takes_proposal, self.eps_is_known = False, True
            self.eps = compared.values["eps"]
        elif self.eps != self._asked_for:  # changed meanwhile
            self._wait.start()
        self._draw()

    # ------------------------------------------------------------------
    # The plot

    def _curve(self) -> tuple[np.ndarray, np.ndarray]:
        values = self.compared.values
        return np.array(values["ranks"]), np.array(values["distances"])

    def _rank(self) -> int:
        """Where in the plot the distance is."""
        ranks, distances = self._curve()
        return min(int(ranks[np.abs(distances - self.eps).argmin()]), self.compared.values["last"])

    def _draw(self) -> None:
        """Draw how far the nearest rows of all rows are, the farthest first."""
        number = self.min_samples + 1
        if self.compared is not None:
            number = self.compared.values["neighbor"]
        axis = self.plot.getAxis("left")
        axis.setLabel(f"Distance to the {_ordinal(number)} nearest neighbor")
        if self.compared is None:
            self.plot.clear_plot()
            return
        ranks, distances = self._curve()
        self.plot.update(
            ranks,
            [distances],
            colors=[QColor("red")],
            cutpoint_x=self._rank(),
            selection_limit=(0, self.compared.values["last"]),
        )

    def _move_line(self) -> None:
        if self.compared is None:
            return
        self._moving_line = True
        try:
            self.plot.set_cut_point(self._rank())
        finally:
            self._moving_line = False

    # ------------------------------------------------------------------
    # The result

    def clusters_changed(self) -> None:
        """Say how many clusters there are, and how many rows are in none."""
        text = "No clusters found yet."
        if self.found is not None:
            n_rows, n, core, others = (
                self.found.values[name] for name in ("rows", "clusters", "core", "unclustered")
            )
            text = (
                f"{n:,} cluster{'' if n == 1 else 's'} in {n_rows:,} rows\n"
                f"{core:,} core rows\n{others:,} rows in no cluster"
            )
        self.info_label.setText(text)

    def send_report(self) -> None:
        """Report the settings, the plot and the clusters."""
        self.report_items(
            "Settings",
            (
                ("Core point neighbors", self.min_samples),
                ("Neighborhood distance", f"{self.eps:.3f}"),
                ("Distance metric", list(METRICS)[self.metric_idx]),
                ("Normalize features", "Yes" if self.normalize else "No"),
            ),
        )
        if self.compared is not None:
            self.report_plot()
        if self.found is not None:
            self.report_paragraph("Clusters", self.info_label.text().replace("\n", ", "))

    def onDeleteWidget(self) -> None:
        self._wait.stop()
        super().onDeleteWidget()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDBSCAN).run()
