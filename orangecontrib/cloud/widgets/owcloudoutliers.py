"""Cloud Outliers: which rows of a cloud table are outliers, found on the machine among all
its rows.

The methods, their parameters (Orange's own editors) and the outputs are those of Orange's
Outliers. The machine finds the outliers in an ``outliers`` job and keeps which rows they
are; the outputs are recorded steps that use this
(:mod:`~orangecontrib.cloud.protocol.recipes.outliers`), so they are made when a widget needs
them. What an earlier job found is deleted at the next run, when no output uses it any more.

One class SVM and Local Outlier Factor compare rows with each other, so their time grows much
faster than the table. The widget says how long a long run takes, and the user can stop it
(:mod:`~orangecontrib.cloud.widgets.finding`).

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
from orangecontrib.cloud.protocol.jobs import JobKind, OutliersParams
from orangecontrib.cloud.protocol.recipes.outliers import OutlierColumns, OutlierRows
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.finding import OWCloudFindingWidget
from orangecontrib.cloud.widgets.task import CloudTask, free

__all__ = ["OWCloudOutliers"]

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


class OWCloudOutliers(OWCloudFindingWidget):
    """Finds the outliers among the rows of a cloud table."""

    name = "Cloud Outliers"
    description = "Detect the outliers among all rows of a cloud table, on the cloud machine."
    icon = "icons/CloudOutliers.svg"
    category = sections.UNSUPERVISED
    priority = 3000
    keywords = "cloud outliers, inlier, anomaly, novelty, isolation forest, svm"
    working_text = "Finding the outliers"

    class Outputs:
        inliers = Output("Inliers", Table, doc="The rows that aren't outliers, a cloud table.")
        outliers = Output("Outliers", Table, doc="The rows that are outliers, a cloud table.")
        data = Output("Data", Table, doc="All rows, with a column that says which are outliers.")

    class Warning(OWCloudFindingWidget.Warning):
        disabled_cov = Msg("Too many features for covariance estimation.")

    class Information(OWCloudFindingWidget.Information):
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
        box = gui.vBox(self.controlArea, "Method")
        self.method_names = [method.name for method in owoutliers.OWOutliers.METHODS]
        self.method_combo = gui.comboBox(
            box, self, "outlier_method", items=self.method_names, callback=self._method_changed
        )
        self._init_editors()
        self.info_label = QLabel()
        box = gui.vBox(self.controlArea, "Result")
        box.layout().addWidget(self.info_label)
        self.add_run_button(box)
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
        super().data_changed()
        possible = not self._too_many_features()
        self.method_combo.model().item(COVARIANCE).setEnabled(possible)
        if self.outlier_method == COVARIANCE and not possible:
            self.outlier_method = LOF
            self._show_editor()

    def _too_many_features(self) -> bool:
        return self.data is not None and len(self.data.domain.attributes) > MAX_FEATURES

    def check(self) -> bool:
        self.Warning.disabled_cov(shown=self._too_many_features())
        return super().check()

    def recipe(self) -> _Request:
        """The job for the settings."""
        parameters = self.editors[self.outlier_method].get_parameters()
        params = OutliersParams(method=METHODS[self.outlier_method], **parameters)
        return _Request(params, self.unused_objects())

    def compute(self, task: CloudTask, data: RemoteTable, recipe: _Request) -> _Found:
        """Find the outliers, and record the outputs' steps."""
        free(task.client, recipe.unused)

        def takes(duration: str, _: dict[str, Any]) -> str:
            name = self.method_names[METHODS.index(recipe.params.method)]
            return f"{name} takes {duration} for {task.n_rows(data):,} rows"

        inputs = {"data": task.resolve(data)}
        result = self.find(task, JobKind.OUTLIERS, inputs, recipe.params, takes)
        object_id, values = result.objects["outliers"].id, result.values
        n_rows, n_outliers = values["rows"], values["outliers"]
        steps = (
            (OutlierRows(object_id, outliers=False), n_rows - n_outliers),
            (OutlierRows(object_id, outliers=True), n_outliers),
            (OutlierColumns(object_id, distances=recipe.params.method == "covariance"), n_rows),
        )
        tables = (recorded(data, step, step.domain(data.domain), n) for step, n in steps)
        return _Found(*tables, object_id, task.machine_id, values)

    # ------------------------------------------------------------------
    # The result

    def show_result(self, result: _Found) -> None:
        """Send the outputs, and say what the user should know about them."""
        self.run_ended()
        self.send_output(result.inliers, result)
        values, method = result.values, self.outlier_method
        others = values["rows"] - values["learned_from"]
        self.Information.without_target(values["learned_from"], others, shown=others > 0)
        share = values["outliers"] / values["rows"]
        few = method == LOF and share < self.lof_editor.cont / 100 / 2
        self.Information.few_outliers(shown=few)

    def send_output(self, table: Table | None, found: _Found | None = None) -> None:
        """Send the outputs that a job ``found``, or nothing."""
        self.forget_found()
        self.output, self.found = table, found
        inliers, outliers, data = found[:3] if found is not None else (None, None, None)
        self.Outputs.inliers.send(inliers)
        self.Outputs.outliers.send(outliers)
        self.Outputs.data.send(data)
        self._update_info()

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
