"""Cloud Feature as Predictor: a column of a cloud table as a model.

The column has predictions (a categorical one with the target's values, or a number for a
numeric target) or probabilities, for example those that another program computed, or a score.
The options and the learner are those of Orange's Feature as Predictor. Two things need all rows,
so the machine finds them: whether the numbers can be probabilities, which decides whether they
have to go through a logistic function, and that function's coefficients, or those of a linear
one. The learner goes out for Cloud Test & Score, and the model as a :class:`CloudModel` for Cloud
Predictions.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any

from AnyQt.QtWidgets import QCheckBox, QComboBox, QLabel
from Orange.base import Learner
from Orange.data import Domain, Table, Variable
from Orange.modelling.column import ColumnLearner, valid_value_sets
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.data.cloud_model import CloudModel
from orangecontrib.cloud.data.remote_table import LOCAL_DATA, RemoteTable, is_cloud_table
from orangecontrib.cloud.protocol.jobs import JobKind, JobResult
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import (
    owcloudlearner,  # noqa: F401 (CloudModel summaries)
    sections,
)
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.task import CloudTask, free

__all__ = ["OWCloudFeatureAsPredictor"]


@dataclass(frozen=True)
class _Fitted:
    """What goes out."""

    learner: ColumnLearner
    model: CloudModel
    #: Of the function, ``None`` without one.
    intercept: float | None
    coefficient: float | None


def _fitted(
    result: JobResult, data: RemoteTable, table_id: str, learner: Learner, machine_id: str | None
) -> _Fitted:
    """What the ``fit`` job made."""
    info, values = result.objects["model"], result.values
    model = CloudModel(
        object_id=info.id,
        name=values["learner"],
        domain=data.domain,
        learner_name=type(learner).__name__,
        model_type=info.type,
        table_id=table_id,
        n_rows=values["rows"],
        machine_id=machine_id,
        size_bytes=info.size_bytes,
        training_seconds=values["training_seconds"],
    )
    return _Fitted(learner, model, values["intercept"], values["coefficient"])


def usable_columns(domain: Domain) -> Iterator[Variable]:
    """The columns that can predict the target, as in Orange's widget."""
    target = domain.class_var
    numbers = target.is_continuous or len(target.values) == 2
    for var in chain(domain.attributes, domain.metas):
        if (var.is_continuous and numbers) or (
            var.is_discrete and target.is_discrete and valid_value_sets(target, var)
        ):
            yield var


def needs_function(column: Variable, target: Variable, found: tuple[float, float]) -> bool:
    """Whether the numbers of ``column`` can't be probabilities of the ``target``: ``found`` is
    the smallest and the largest one of all rows."""
    low, high = found
    return column.is_continuous and target.is_discrete and not (low >= 0 and high <= 1)


def _range(task: CloudTask, table_id: str, index: int) -> tuple[float, float]:
    """The smallest and the largest value of a column; NaN if it has no values."""
    task.set_status("Looking at all values of the column")
    request = StatsRequest(kind=StatsKind.BASIC, columns=[index])
    found = task.client.stats(table_id, request)["columns"][index]
    return found["min"], found["max"]


class OWCloudFeatureAsPredictor(OWCloudBaseWidget):
    """Use a column of a cloud table as probabilities or predictions."""

    name = "Cloud Feature as Predictor"
    description = (
        "Use a column of a cloud table as probabilities or predictions, for Cloud Predictions "
        "and Cloud Test & Score."
    )
    icon = "icons/CloudFeatureAsPredictor.svg"
    category = sections.EVALUATE
    priority = 1000
    keywords = "cloud feature as predictor, column predictor, probabilities, score"
    want_main_area = False
    resizing_enabled = False

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")

    class Outputs:
        learner = Output("Learner", Learner, doc="For Cloud Test & Score.")
        model = Output("Model", CloudModel, doc="The model, kept on the cloud machine.")

    class Error(OWCloudBaseWidget.Error):
        no_class = Msg("Data has no target variable.")
        no_variables = Msg("No useful variables")
        no_values = Msg("'{}' has no values.")

    column_hint: str | None = Setting(None, schema_only=True)
    #: What the user chose. Whether the function is used can depend on the column.
    apply_transformation_setting: bool = Setting(False)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        self.column: Variable | None = None
        #: The smallest and the largest value of columns, by their names.
        self.ranges: dict[str, tuple[float, float]] = {}
        self.fitted: _Fitted | None = None
        #: Whether the last run made the model, and not only looked at the column.
        self._applied = True
        #: Replaced models, deleted on the machine at the next run.
        self._stale: list[CloudModel] = []

        box = gui.vBox(self.controlArea, True)
        self.column_combo = QComboBox()
        self.column_combo.setModel(VariableListModel())
        self.column_combo.activated.connect(self._column_chosen)
        box.layout().addWidget(self.column_combo)
        self.transformation_box = QCheckBox("", self)
        self.transformation_box.clicked.connect(self._transformation_chosen)
        box.layout().addWidget(self.transformation_box)
        self.info_label = QLabel()
        box.layout().addWidget(self.info_label)
        gui.auto_apply(self.buttonsArea, self, "auto_apply")
        self._update_controls()

    # ------------------------------------------------------------------
    # The data and the options

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input: offer its columns, and use one."""
        self.cancel()
        self.Error.clear()
        self.data = self.column = None
        self.ranges = {}
        self._send(None)
        columns = self.column_combo.model()
        columns.clear()
        if data is not None and self._usable(data):
            columns[:] = list(usable_columns(data.domain))
            if columns:
                self.data = data
                self._choose_column(columns)
            else:
                self.Error.no_variables()
        self._update_controls()
        self.commit.now()

    def _usable(self, data: Table) -> bool:
        if not is_cloud_table(data):
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
        elif data.domain.class_var is None:
            self.Error.no_class()
        else:
            return True
        return False

    def _choose_column(self, columns: VariableListModel) -> None:
        """The one that was used last, or the first one."""
        names = [var.name for var in columns]
        index = names.index(self.column_hint) if self.column_hint in names else 0
        self.column, self.column_hint = columns[index], names[index]
        self.column_combo.setCurrentIndex(index)

    def _column_chosen(self, index: int) -> None:
        self.column = self.column_combo.model()[index]
        self.column_hint = self.column.name
        self._use_column()

    def _transformation_chosen(self, checked: bool) -> None:
        self.apply_transformation_setting = checked
        self.commit.deferred()

    def _needs_function(self) -> bool:
        found = self.ranges.get(self.column.name, (0, 1))
        return needs_function(self.column, self.data.domain.class_var, found)

    @property
    def apply_transformation(self) -> bool:
        """Whether the column goes through the function, as far as its values are known."""
        if self.column is None or self.column.is_discrete:
            return False
        return self._needs_function() or self.apply_transformation_setting

    def _update_controls(self) -> None:
        box = self.transformation_box
        if self.column is None:
            box.setChecked(self.apply_transformation_setting)
            box.setEnabled(True)
        else:
            box.setChecked(self.apply_transformation)
            box.setEnabled(self.column.is_continuous and not self._needs_function())
        numeric = self.data is not None and self.data.domain.class_var.is_continuous
        shape = "linear" if numeric else "logistic"
        box.setText(f"Transform through {shape} function")
        box.setToolTip(f"Use {shape} regression to fit the model's coefficients")

    # ------------------------------------------------------------------
    # On the machine

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            if self._applied:
                self.commit.now()
            else:
                self._use_column()

    def drop_results(self) -> None:
        self._send(None)

    def _use_column(self) -> None:
        """Use the column that the user chose, or, if that waits for "Apply", show whether it
        needs the function."""
        self._update_controls()
        data, column = self.data, self.column
        if not self.auto_apply and column.is_continuous and column.name not in self.ranges:
            index = data.domain.index(column)
            self._applied = False
            self.run_cloud(
                lambda task: _range(task, task.resolve(data), index),
                on_done=self.on_partial_result,
            )
        self.commit.deferred()

    def on_partial_result(self, found: tuple[float, float]) -> None:
        """The range of the column."""
        self.ranges[self.column.name] = found
        self._update_controls()

    @gui.deferred
    def commit(self) -> None:
        """Make the learner, and its model on the machine (a ``fit`` job)."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.no_values.clear()
        self._send(None)
        if self.column is None:
            return
        data, column, wanted = self.data, self.column, self.apply_transformation_setting
        known, stale = self.ranges.get(column.name), self._stale
        self._applied = True

        def fit(task: CloudTask) -> _Fitted | None:
            free(task.client, [m.object_id for m in stale if m.machine_id == task.machine_id])
            table_id, target = task.resolve(data), data.domain.class_var
            found = known or (0, 1)
            if column.is_continuous and known is None:
                found = _range(task, table_id, data.domain.index(column))
                task.send_partial(found)
            if found[0] != found[0]:
                return None
            transform = column.is_continuous and (wanted or needs_function(column, target, found))
            learner = ColumnLearner(target, column, transform)
            result = task.run_job(JobKind.FIT, {"data": table_id}, objects={"learner": learner})
            return _fitted(result, data, table_id, learner, task.machine_id)

        if self.run_cloud(fit, on_done=self._done):
            self._stale = []

    def _done(self, fitted: _Fitted | None) -> None:
        if fitted is None:
            self.Error.no_values(self.column.name)
        self._send(fitted)

    def _send(self, fitted: _Fitted | None) -> None:
        """Send the learner and the model, or ``None`` for nothing."""
        if self.fitted is not None:
            self._stale.append(self.fitted.model)
        self.fitted = fitted
        self.Outputs.learner.send(fitted and fitted.learner)
        self.Outputs.model.send(fitted and fitted.model)
        text = ""
        if fitted is not None and fitted.coefficient is not None:
            text = f"Intercept: {fitted.intercept:.6g}\nCoefficient: {fitted.coefficient:.6g}"
        self.info_label.setText(text)

    def send_report(self) -> None:
        if self.column is None:
            return
        fitted: Any = self.fitted
        shape = "linear" if self.data.domain.class_var.is_continuous else "logistic"
        function = fitted is not None and fitted.coefficient is not None
        self.report_items(
            (
                ("Predict values from", self.column.name),
                ("Applied transformation", self.apply_transformation and shape),
                ("Intercept", function and fitted.intercept),
                ("Coefficient", function and fitted.coefficient),
            )
        )


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudFeatureAsPredictor).run()
