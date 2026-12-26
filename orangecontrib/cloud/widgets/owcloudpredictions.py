"""Cloud Predictions: predict a cloud table with models, on the machine.

The models are cloud models, for example from Cloud Learner, or Orange's own models on
this computer, for example from Load Model, which go to the machine first
(:mod:`~orangecontrib.cloud.widgets.local_models`). The table's ID and the models' IDs go to
the machine as a ``predict`` job (``server/ops/predict.py``). The predictions stay there as
a new cloud table, the data plus a prediction column and, for a categorical
target, probability columns per model, like the output of Orange's
Predictions widget; it goes out as a ``RemoteTable`` (view it with Cloud
Data Table). When the data has the target the models predict, the scores
table shows their scores on all rows, computed on the machine.
"""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

from AnyQt.QtCore import Qt
from AnyQt.QtGui import QBrush, QStandardItem
from AnyQt.QtWidgets import QLabel
from Orange.base import Model
from Orange.data import Table
from Orange.evaluation.scoring import Score
from Orange.widgets import gui
from Orange.widgets.evaluate.utils import ScoreTable
from Orange.widgets.settings import Setting, SettingProvider
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, MultiInput, Output

from orangecontrib.cloud.client.errors import CloudError, CloudNotFoundError
from orangecontrib.cloud.data.cloud_model import CloudModel, ModelUnavailableError
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.data.local_model import LocalModel, model_name
from orangecontrib.cloud.data.remote_table import LOCAL_DATA, RemoteTable, is_cloud_table
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.tables import TableInfo
from orangecontrib.cloud.widgets import (
    owcloudlearner,  # noqa: F401 (CloudModel summaries)
    sections,
)
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.local_models import (
    ModelsRequest,
    ModelsSent,
    NotUploaded,
    send_models,
)
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudPredictions"]

RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
#: Columns named in one message.
COLUMNS_NAMED = 5
#: A model that another version of Orange or scikit-learn saved often opens, and then fails
#: with one of these.
OTHER_VERSION_ERRORS = ("AttributeError", "TypeError", "ImportError", "ModuleNotFoundError")
OTHER_VERSION = (
    "Another version of Orange or scikit-learn may have saved this model: train it again with "
    "this one."
)


@dataclass
class _Predicted:
    """A finished ``predict`` job: its values and the output table."""

    models: ModelsSent
    values: dict[str, Any]
    table: RemoteTable | None  #: None if every model failed
    info: TableInfo | None
    machine_id: str | None


def _local(models: Iterable[CloudModel | Model]) -> list[Model]:
    """Those of the models that are on this computer."""
    return [model for model in models if isinstance(model, Model)]


def _names(names: list[str]) -> str:
    """E.g. "'a', 'b' and 3 more"."""
    named = ", ".join(f"'{name}'" for name in names[:COLUMNS_NAMED])
    more = len(names) - COLUMNS_NAMED
    return f"{named} and {more} more" if more > 0 else named


class OWCloudPredictions(OWCloudBaseWidget):
    """Predict a cloud table with models, on the machine."""

    name = "Cloud Predictions"
    description = (
        "Predict a cloud table with cloud models or models on this computer, on the "
        "machine. The predictions stay in the cloud; scores are computed on all rows."
    )
    icon = "icons/CloudPredictions.svg"
    category = sections.EVALUATE
    priority = 200
    keywords = "cloud predictions, predict, apply model, score"
    want_main_area = True

    class Inputs:
        data = Input("Data", Table, default=True, doc="A cloud table (from Cloud File).")
        predictors = MultiInput(
            "Predictors",
            (CloudModel, Model),
            filter_none=True,
            doc="Cloud models (from Cloud Learner), or models on this computer.",
        )

    class Outputs:
        predictions = Output(
            "Predictions",
            Table,
            doc="The data with predictions and probabilities, a table on the cloud machine.",
        )

    class Error(OWCloudBaseWidget.Error):
        predictor_failed = Msg("{}")

    class Warning(OWCloudBaseWidget.Warning):
        wrong_targets = Msg("Some models predict a different target (no scores):\n{}")
        missing_targets = Msg(
            "{} rows have no target value; the scores are computed on the other {} rows."
        )
        missing_columns = Msg(
            "The data hasn't all columns that the models were trained on. They count as "
            "missing values:\n{}"
        )

    class Information(OWCloudBaseWidget.Information):
        not_uploaded = Msg(
            "Not predicted: these models aren't on the machine. Press Upload to send them.\n{}"
        )

    TARGET_AVERAGE = "(Average over classes)"

    score_table = SettingProvider(ScoreTable)
    target_class: str = Setting(TARGET_AVERAGE)
    #: The keys of the models that this widget sent to a machine.
    uploaded_keys: list = Setting([], schema_only=True)

    _running = False
    #: The Cloud Predictions widgets that exist, which may use the same models.
    _widgets: ClassVar[weakref.WeakSet] = weakref.WeakSet()

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        self.predictors: list[CloudModel | Model] = []
        #: What is known of those on this computer, their copies on which machine, and
        #: those that the user has to send, or that are being sent.
        self.sent = ModelsSent({}, {}, 0.0)
        self.sent_to: str | None = None
        self.not_uploaded: list[LocalModel] = []
        self.uploading: list[LocalModel] = []
        self.predicted: _Predicted | None = None
        #: Replaced prediction tables, deleted on the machine at the next run.
        self._stale: list[_Predicted] = []

        box = gui.vBox(self.controlArea, "Scores")
        self.target_combo = gui.comboBox(
            box,
            self,
            "target_class",
            label="Target class:",
            items=[],
            sendSelectedValue=True,
            callback=self._update_scores,
        )
        box = gui.vBox(self.controlArea, "Predictions")
        self.output_label = QLabel()
        self.output_label.setWordWrap(False)
        box.layout().addWidget(self.output_label)
        self.models_box = box = gui.vBox(self.controlArea, "Models on this computer")
        self.models_label = QLabel()
        box.layout().addWidget(self.models_label)
        self.upload_button = gui.button(
            box, self, "Upload", callback=self._upload_clicked, autoDefault=False
        )
        gui.rubber(self.controlArea)
        self._widgets.add(self)

        self.score_table = ScoreTable(self)
        self.info_label = QLabel()
        self.mainArea.layout().addWidget(self.info_label)
        self.mainArea.layout().addWidget(self.score_table.view)
        self._update_target_combo()
        self._update_info()

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data
        self._update_target_combo()

    @Inputs.predictors
    def set_predictor(self, index: int, predictor: CloudModel | Model) -> None:
        """Replace the predictor at ``index``."""
        self.predictors[index] = predictor

    @Inputs.predictors.insert
    def insert_predictor(self, index: int, predictor: CloudModel | Model) -> None:
        """Receive a new Predictors input."""
        self.predictors.insert(index, predictor)

    @Inputs.predictors.remove
    def remove_predictor(self, index: int) -> None:
        """Remove a Predictors input."""
        self.predictors.pop(index)

    def handleNewSignals(self) -> None:
        self.predict()

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self.predict()

    def _ready(self) -> bool:
        return self.data is not None and bool(self.predictors)

    def _update_target_combo(self) -> None:
        combo = self.target_combo
        combo.clear()
        class_var = self.data.domain.class_var if self.data is not None else None
        if class_var is None or not class_var.is_discrete:
            combo.setEnabled(False)
            return
        combo.setEnabled(True)
        items = [self.TARGET_AVERAGE, *class_var.values]
        combo.addItems(items)
        if self.target_class not in items:
            self.target_class = self.TARGET_AVERAGE
        combo.setCurrentIndex(items.index(self.target_class))

    # ------------------------------------------------------------------
    # Predicting

    def _clear(self) -> None:
        if self.predicted is not None:
            self._stale.append(self.predicted)
        self.predicted = None
        self.Outputs.predictions.send(None)
        self.Error.predictor_failed.clear()
        self.Warning.clear()
        self.Information.not_uploaded.clear()
        self.not_uploaded = []

    def _models_request(self, clicked: bool, machine_id: str | None) -> ModelsRequest:
        on_this_machine = self.sent_to == machine_id
        others = (w.sent.on_machine for w in self._widgets if w is not self)
        return ModelsRequest(
            clicked=clicked,
            sent_before=frozenset(self.uploaded_keys),
            prepared=dict(self.sent.prepared),
            on_machine=dict(self.sent.on_machine) if on_this_machine else {},
            others=frozenset(key for keys in others for key in keys),
        )

    def _upload_clicked(self) -> None:
        if not self.uploading:
            self.predict(clicked=True)
            return
        models = self.uploading
        self.cancel()
        self._wait_for_upload(models)
        self._update_info()

    def _wait_for_upload(self, models: list[LocalModel]) -> None:
        """Leave it to the user to send the models."""
        self.not_uploaded = models
        lines = (f"{model.name}: {format_bytes(model.size_bytes)}" for model in models)
        self.Information.not_uploaded("\n".join(lines))

    def predict(self, clicked: bool = False) -> None:
        """Predict the cloud table with the models (a ``predict`` job). ``clicked``: the user
        wants large models on this computer sent for it."""
        self.cancel()
        self._clear_cloud_messages()
        self._clear()
        self._update_scores()
        if not self._ready():
            self._update_info()
            return
        if not is_cloud_table(self.data):
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
            self._update_info()
            return
        data, models = self.data, list(self.predictors)
        handle = self.session.handle
        machine_id = handle.machine_id if handle is not None else None
        stale, self._stale = self._stale, []
        request = self._models_request(clicked, machine_id)

        def work(task: CloudTask) -> _Predicted | NotUploaded:
            client = task.client
            for old in stale:  # free the replaced predictions (best effort)
                if old.info is not None and old.machine_id == machine_id:
                    with contextlib.suppress(CloudError):
                        client.delete_table(old.info.id)
            sent = send_models(task, _local(models), request)
            if isinstance(sent, NotUploaded):
                return sent
            table_id = task.resolve(data)
            model_ids = [
                model.resolve(machine_id)
                if isinstance(model, CloudModel)
                else sent.object_id(model)
                for model in models
            ]
            try:
                result = task.run_job(
                    JobKind.PREDICT,
                    inputs={"data": table_id, "models": model_ids},
                    params={"names": [model_name(model) for model in models]},
                    progress_range=(sent.progress, 0.95),
                )
            except CloudNotFoundError as exc:  # the table was there a moment ago
                raise ModelUnavailableError() from exc
            info = result.tables.get("table")
            table = None
            if info is not None:
                task.set_status("Fetching the predictions' columns")
                table = RemoteTable.from_info(info, client.table_domain(info.id), machine_id)
            return _Predicted(sent, result.values, table, info, machine_id)

        if self.run_cloud(work, on_done=self._worked):
            self._running = True  # after run_cloud, whose cancel() resets it
        else:
            self._stale = stale + self._stale
        self._update_info()

    def on_partial_result(self, models: list[LocalModel]) -> None:
        """These models go to the machine now."""
        self.uploading = models
        self._update_info()

    def _worked(self, result: _Predicted | NotUploaded) -> None:
        self._running, self.uploading = False, []
        if isinstance(result, NotUploaded):
            self.sent.prepared = result.prepared
            self._wait_for_upload(result.models)
        else:
            self.sent, self.sent_to = result.models, result.machine_id
            self.uploaded_keys = list(result.models.on_machine)
            self._show_predictions(result)
        self._update_info()

    def _failure(self, index: int, model: dict[str, Any]) -> str:
        """Why the model at ``index`` failed, on the machine."""
        text = f"{model['name']}: {model['failed']}"
        local = index < len(self.predictors) and isinstance(self.predictors[index], Model)
        if local and model["failed"].startswith(OTHER_VERSION_ERRORS):
            text += f"\n{OTHER_VERSION}"
        return text

    def _show_predictions(self, predicted: _Predicted) -> None:
        self.predicted = predicted
        values = predicted.values
        models = values.get("models", [])
        failed = [self._failure(i, m) for i, m in enumerate(models) if m.get("failed")]
        if failed:
            self.Error.predictor_failed("\n".join(failed))
        missing_columns = [
            f"{m['name']}: {_names(m['missing_columns'])}" for m in models if m["missing_columns"]
        ]
        if missing_columns:
            self.Warning.missing_columns("\n".join(missing_columns))
        if self.data is not None and self.data.domain.class_var is not None:
            wrong = [
                f"{m['name']} predicts '{m['target']}'"
                for m in models
                if not m.get("failed") and not m.get("scored")
            ]
            if wrong:
                self.Warning.wrong_targets("\n".join(wrong))
            missing = values.get("missing_targets", 0)
            if missing and any(m.get("scored") for m in models):
                self.Warning.missing_targets(f"{missing:,}", f"{values.get('scored_rows', 0):,}")
        self.Outputs.predictions.send(predicted.table)
        self._update_scores()

    # ------------------------------------------------------------------
    # Scores table

    def _update_scores(self) -> None:
        model = self.score_table.model
        model.removeRows(0, model.rowCount())
        predicted = self.predicted
        values = predicted.values if predicted is not None else {}
        scorers = [Score.registry.get(s["id"]) for s in values.get("scorers", [])]
        shown = [i for i, s in enumerate(scorers) if s is not None]
        self.score_table.update_header([scorers[i] for i in shown])
        key = "" if self.target_class == self.TARGET_AVERAGE else self.target_class
        scores = values.get("scores", {})
        table = scores.get(key, scores.get(""))
        for i, m in enumerate(values.get("models", [])):
            if not m.get("scored") and not m.get("failed"):
                continue  # predicts another target: no scores, as in Orange
            head = QStandardItem(m["name"])
            row = [head, QStandardItem("N/A")]
            if m.get("failed"):
                head.setText(f"{m['name']} (error)")
                head.setToolTip(m["failed"])
                head.setForeground(QBrush(Qt.GlobalColor.red))
            else:
                item = QStandardItem(f"{m['seconds']:.3f}")
                item.setTextAlignment(RIGHT)
                row.append(item)
                for col in shown:
                    item = QStandardItem()
                    item.setTextAlignment(RIGHT)
                    value = table[i][col] if table is not None and table[i] is not None else None
                    if value is not None:
                        item.setData(float(value), Qt.ItemDataRole.DisplayRole)
                    row.append(item)
            model.appendRow(row)
        self.score_table.view.setVisible(bool(shown) and model.rowCount() > 0)
        self.score_table.view.resizeColumnsToContents()

    def scores(self, target: str | None = None) -> dict[str, dict[str, float | None]]:
        """The scores for ``target`` (default: the average over classes), by
        model name and scorer ID; models without scores are left out. For
        tests and scripts."""
        if self.predicted is None:
            return {}
        values = self.predicted.values
        table = values.get("scores", {}).get(target or "")
        if table is None:
            return {}
        ids = [s["id"] for s in values["scorers"]]
        return {
            m["name"]: dict(zip(ids, table[i], strict=True))
            for i, m in enumerate(values["models"])
            if table[i] is not None
        }

    # ------------------------------------------------------------------

    def cancel(self) -> None:
        super().cancel()
        self._running, self.uploading = False, []

    def onDeleteWidget(self) -> None:
        self._widgets.discard(self)
        super().onDeleteWidget()

    def on_exception(self, ex: Exception) -> None:
        self._running, self.uploading = False, []
        super().on_exception(ex)
        self._update_info()

    def _update_info(self) -> None:
        predicted = self.predicted
        if not self._ready():
            missing = [n for n, v in (("data", self.data), ("models", self.predictors)) if not v]
            text = "No " + " and no ".join(missing) + "."
        elif self._running:
            text = "Predicting on the cloud machine…"
        elif predicted is None:
            text = "Not predicted."
        else:
            values = predicted.values
            n_models = len(values.get("models", []))
            seconds = values.get("predict_seconds")
            took = f" in {seconds:.1f} s" if seconds is not None else ""
            text = (
                f"Predicted {values.get('rows', 0):,} rows with {n_models} "
                f"model{'s' if n_models != 1 else ''}{took}."
            )
            if values.get("scorers") and any(m.get("scored") for m in values.get("models", [])):
                text += f" Scores on {values.get('scored_rows', 0):,} rows."
        self.info_label.setText(text)

        info = predicted.info if predicted is not None else None
        if info is None:
            output = "No predictions."
        else:
            n_columns = info.n_attributes + info.n_class_vars + info.n_metas
            output = (
                f"{info.n_rows:,} rows, {n_columns:,} columns,\n"
                "on the cloud machine (view with Cloud Data Table)."
            )
        self.output_label.setText(output)
        self._show_local_models()

    def _show_local_models(self) -> None:
        """The models on this computer, how large they are, and the button to send them."""
        models = list({id(model): model for model in _local(self.predictors)}.values())
        lines = []
        for model in models:
            known = self.sent.prepared.get(id(model))
            text = model_name(model)
            if known is not None:
                there = known.key in self.sent.on_machine and known not in self.not_uploaded
                text += f": {format_bytes(known.size_bytes)}{', on the machine' if there else ''}"
            lines.append(text)
        self.models_label.setText("\n".join(lines))
        self.models_box.setVisible(bool(models))
        self.upload_button.setText("Cancel upload" if self.uploading else "Upload")
        self.upload_button.setVisible(bool(self.uploading or self.not_uploaded))

    def send_report(self) -> None:
        if self.predicted is not None:
            self.report_items((("Predictions", self.info_label.text()),))
            if self.score_table.view.isVisible():
                self.report_table("Scores", self.score_table.view)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudPredictions).run()
