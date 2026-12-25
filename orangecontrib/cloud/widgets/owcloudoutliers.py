"""Cloud Outliers: which rows of a cloud table are outliers, found on the machine among all
its rows.

The methods, their parameters (Orange's own editors) and the outputs are those of Orange's
Outliers. The machine finds the outliers in an ``outliers`` job and keeps which rows they
are; the outputs are recorded steps that use this
(:mod:`~orangecontrib.cloud.protocol.recipes.outliers`), so they are made when a widget needs
them. What an earlier job found is deleted at the next run, when no output uses it any more.

One class SVM and Local Outlier Factor compare rows with each other, so their time grows much
faster than the table. Therefore the first job only says how long it would take if that is more
than a minute (``most_seconds``). The widget shows it and starts another job, which the user
can stop.

The parameters differ from Orange's widget where that offers values with which its methods
fail: the contamination is 1 to 50% for all of them, and the support fraction at most 1.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from AnyQt.QtWidgets import QDoubleSpinBox, QLabel, QSlider
from Orange.data import Table
from Orange.widgets import gui

# Not its widget class: Orange would register it again, as this module's widget.
from Orange.widgets.data import owoutliers
from Orange.widgets.data.owoutliers import (
    CovarianceEditor,
    IsolationForestEditor,
    LocalOutlierFactorEditor,
    SVMEditor,
)
from Orange.widgets.settings import Setting, SettingProvider
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, recorded
from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.jobs import JobKind, OutliersParams
from orangecontrib.cloud.protocol.recipes.outliers import OutlierColumns, OutlierRows
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.owclouddistances import free
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudOutliers"]

#: The widget says how long a run takes if it is longer than this (seconds).
LONG_RUNTIME = 60.0
#: The most features for the covariance, as in Orange.
MAX_FEATURES = owoutliers.OWOutliers.MAX_FEATURES
#: The methods of the job, in the order of Orange's.
SVM, COVARIANCE, LOF, ISOLATION_FOREST = range(4)
METHODS = ("svm", "covariance", "lof", "isolation_forest")


class _Request(NamedTuple):
    """What the machine has to do."""

    params: OutliersParams
    #: Objects of earlier runs on the machine that nothing uses any more.
    unused: list[str]


class _Found(NamedTuple):
    """The three outputs, and the job's object and values."""

    inliers: RemoteTable
    outliers: RemoteTable
    data: RemoteTable
    object_id: str
    machine_id: str | None
    values: dict[str, Any]


class OWCloudOutliers(OWCloudStepWidget):
    """Finds the outliers among the rows of a cloud table."""

    name = "Cloud Outliers"
    description = "Detect the outliers among all rows of a cloud table, on the cloud machine."
    icon = "icons/CloudOutliers.svg"
    priority = 70
    keywords = "cloud outliers, inlier, anomaly, novelty, isolation forest, svm"
    working_text = "Finding the outliers"

    class Outputs:
        inliers = Output("Inliers", Table, doc="The rows that aren't outliers, a cloud table.")
        outliers = Output("Outliers", Table, doc="The rows that are outliers, a cloud table.")
        data = Output("Data", Table, doc="All rows, with a column that says which are outliers.")

    class Warning(OWCloudBaseWidget.Warning):
        disabled_cov = Msg("Too many features for covariance estimation.")
        long_runtime = Msg("{} takes {} for {:,} rows (a rough estimate). Press Stop to cancel.")

    class Information(OWCloudBaseWidget.Information):
        stopped = Msg('Stopped. Press "Start" to find the outliers with these settings.')
        without_target = Msg(
            "The method learned only from the {:,} rows with a target value, as in Orange, "
            "and judged the other {:,} by them."
        )
        few_outliers = Msg(
            "There are far fewer outliers than the contamination says: each row counts as its "
            "own nearest neighbor, as in Orange. Choose more neighbors."
        )

    svm_editor = SettingProvider(SVMEditor)
    cov_editor = SettingProvider(CovarianceEditor)
    lof_editor = SettingProvider(LocalOutlierFactorEditor)
    isf_editor = SettingProvider(IsolationForestEditor)

    outlier_method: int = Setting(LOF)
    auto_commit: bool = Setting(True)

    def __init__(self):
        super().__init__()
        #: The last run's result, while its outputs are sent.
        self.found: _Found | None = None
        #: Objects on the machine to delete at the next run: (machine ID, ID).
        self._unused: list[tuple[str | None, str]] = []
        box = gui.vBox(self.controlArea, "Method")
        self.method_names = [method.name for method in owoutliers.OWOutliers.METHODS]
        self.method_combo = gui.comboBox(
            box, self, "outlier_method", items=self.method_names, callback=self._method_changed
        )
        self._init_editors()
        self.info_label = QLabel()
        box = gui.vBox(self.controlArea, "Result")
        box.layout().addWidget(self.info_label)
        self.run_button = gui.button(box, self, "Stop", callback=self.toggle_run)
        self.run_button.setVisible(False)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        self._show_editor()
        self._update_info()

    def _init_editors(self) -> None:
        box = gui.vBox(self.controlArea, "Parameters")
        self.svm_editor = SVMEditor(self)
        self.cov_editor = CovarianceEditor(self)
        self.lof_editor = LocalOutlierFactorEditor(self)
        self.isf_editor = IsolationForestEditor(self)
        self.editors = (self.svm_editor, self.cov_editor, self.lof_editor, self.isf_editor)
        for editor in self.editors:
            editor.param_changed.connect(self.commit.deferred)
            box.layout().addWidget(editor)
        for editor in (self.cov_editor, self.isf_editor):
            editor.findChild(QSlider).setRange(1, 50)
        self.cov_editor.findChild(QDoubleSpinBox).setMaximum(1.0)

    def _show_editor(self) -> None:
        for method, editor in enumerate(self.editors):
            editor.setVisible(method == self.outlier_method)

    def _method_changed(self) -> None:
        self._show_editor()
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The run

    def data_changed(self) -> None:
        """Offer the covariance only if there aren't too many features, as Orange."""
        self.Information.clear()
        self._offer_run(None)
        possible = not self._too_many_features()
        self.method_combo.model().item(COVARIANCE).setEnabled(possible)
        if self.outlier_method == COVARIANCE and not possible:
            self.outlier_method = LOF
            self._show_editor()

    def _too_many_features(self) -> bool:
        return self.data is not None and len(self.data.domain.attributes) > MAX_FEATURES

    def check(self) -> bool:
        self.Information.clear()
        self._offer_run(None)
        self.Warning.disabled_cov(shown=self._too_many_features())
        return True

    def recipe(self) -> _Request:
        """The job for the settings."""
        handle = self.session.handle
        machine_id = handle.machine_id if handle is not None else None
        unused = [object_id for machine, object_id in self._unused if machine == machine_id]
        self._unused = [(m, object_id) for m, object_id in self._unused if m != machine_id]
        parameters = self.editors[self.outlier_method].get_parameters()
        return _Request(OutliersParams(method=METHODS[self.outlier_method], **parameters), unused)

    def compute(self, task: CloudTask, data: RemoteTable, recipe: _Request) -> _Found:
        """Find the outliers, after saying how long that takes if it is long."""
        free(task.client, recipe.unused)
        inputs, params = {"data": task.resolve(data)}, recipe.params.model_dump()
        job = task.client.submit_job(
            JobKind.OUTLIERS, inputs, {**params, "most_seconds": LONG_RUNTIME}
        )
        result = task.wait_for_job(job, of_whole_task=True)
        if "outliers" not in result.objects:
            task.send_partial((result.values["expected_seconds"], task.n_rows(data)))
            result = task.run_job(JobKind.OUTLIERS, inputs, params)
        object_id, values = result.objects["outliers"].id, result.values
        n_rows, n_outliers = values["rows"], values["outliers"]
        steps = (
            (OutlierRows(object_id, outliers=False), n_rows - n_outliers),
            (OutlierRows(object_id, outliers=True), n_outliers),
            (OutlierColumns(object_id, distances=recipe.params.method == "covariance"), n_rows),
        )
        tables = (recorded(data, step, step.domain(data.domain), n) for step, n in steps)
        return _Found(*tables, object_id, task.machine_id, values)

    def on_partial_result(self, result: tuple[float, int]) -> None:
        """How long the run will take, and the rows."""
        seconds, n_rows = result
        name = self.method_names[self.outlier_method]
        self.Warning.long_runtime(name, rough_duration(seconds), n_rows)
        self._offer_run("Stop")

    def _offer_run(self, text: str | None) -> None:
        """Show the button that stops a long run or starts it again, or hide it."""
        self.run_button.setVisible(text is not None)
        self.run_button.setText(text or "Stop")

    def toggle_run(self) -> None:
        """Stop a long run, or start it again."""
        if self.task is None:
            self.commit.now()
            return
        self.cancel()
        self.Warning.long_runtime.clear()
        self.send_output(None)
        self.Information.stopped()
        self._offer_run("Start")

    # ------------------------------------------------------------------
    # The result

    def show_result(self, result: _Found) -> None:
        """Send the outputs, and say what the user should know about them."""
        self._offer_run(None)
        self.Warning.long_runtime.clear()
        self.send_output(result.inliers, result)
        values, method = result.values, self.outlier_method
        others = values["rows"] - values["learned_from"]
        self.Information.without_target(values["learned_from"], others, shown=others > 0)
        share = values["outliers"] / values["rows"]
        few = method == LOF and share < self.lof_editor.cont / 100 / 2
        self.Information.few_outliers(shown=few)

    def send_output(self, table: Table | None, found: _Found | None = None) -> None:
        """Send the outputs that a job ``found``, or nothing."""
        if self.found is not None:
            self._unused.append((self.found.machine_id, self.found.object_id))
        self.output, self.found = table, found
        inliers, outliers, data = found[:3] if found is not None else (None, None, None)
        self.Outputs.inliers.send(inliers)
        self.Outputs.outliers.send(outliers)
        self.Outputs.data.send(data)
        self._update_info()

    def on_exception(self, ex: Exception) -> None:
        self._offer_run(None)
        self.Warning.long_runtime.clear()
        super().on_exception(ex)

    def _update_info(self) -> None:
        text = "No outliers found yet."
        if self.found is not None:
            n_rows, n_outliers = (self.found.values[name] for name in ("rows", "outliers"))
            share = 100 * n_outliers / n_rows
            text = f"{n_outliers:,} of {n_rows:,} rows are outliers ({share:.3g}%)."
        self.info_label.setText(text)

    def send_report(self) -> None:
        """Report the numbers and the parameters, as Orange's Outliers does."""
        if self.data is not None:
            if self.found is None:
                return
            n_rows, n_outliers = (self.found.values[name] for name in ("rows", "outliers"))
            self.report_items(
                "Data",
                (
                    ("Input instances", n_rows),
                    ("Inliers", n_rows - n_outliers),
                    ("Outliers", n_outliers),
                ),
            )
        editor = self.editors[self.outlier_method]
        self.report_items("Detection", editor.get_report_parameters())


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudOutliers).run()
