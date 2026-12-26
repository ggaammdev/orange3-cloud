"""Cloud Parameter Fitter: a learner's parameter tried over a range of values.

The options, the plot and the scores are those of Orange's Parameter Fitter: each value is scored
on the rows that the learner was trained on, and with 7-fold cross-validation. A ``validate`` job
(``server/ops/validate.py``) trains all values on all folds side by side, on all rows, and gives
the scores of each value as soon as they are there. The widget keeps them for this learner and
data, so another range computes only the values that are new, and so does Start after Stop.

Orange's widget makes the learner anew for each value, and leaves out the preprocessors that are
connected to the learner's widget. :func:`with_value` keeps them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from AnyQt.QtCore import Qt
from AnyQt.QtGui import QStandardItem, QStandardItemModel
from AnyQt.QtWidgets import QGridLayout, QLabel
from Orange.base import Learner
from Orange.data import Domain, Table
from Orange.evaluation.scoring import Score
from Orange.modelling import Fitter
from Orange.widgets import gui
from Orange.widgets.evaluate.owparameterfitter import (
    MIN_MAX_SPIN,
    N_FOLD,
    FitterPlot,
    RangePreview,
)
from Orange.widgets.settings import Setting
from Orange.widgets.utils import userinput
from Orange.widgets.utils.multi_target import check_multiple_targets_input
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg
from orangewidget.utils.itemmodels import signal_blocking
from orangewidget.utils.visual_settings_dlg import KeyType, ValueType, VisualSettingsDialog

from orangecontrib.cloud.data.remote_table import LOCAL_DATA, is_cloud_table
from orangecontrib.cloud.protocol.jobs import JobKind, ValidateParams, ValidateResult
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.training import OWCloudTrainingWidget

__all__ = ["OWCloudParameterFitter", "range_values", "with_value"]

#: More bars than this can't be told apart.
MAX_VALUES = 1000

#: The scores of a value of a parameter: on the training data, and cross-validated.
Scores = tuple[float | None, float | None]
#: Those that are known, by the parameter's name and the value.
Known = dict[tuple[str, int], Scores]


def range_values(minimum: int, maximum: int) -> tuple[int, ...]:
    """The values to try from ``minimum`` to ``maximum``: 10 to 15 for a wide range, as in
    Orange's widget."""
    if minimum == maximum:
        return (minimum,)
    exponent = max(0, int(np.ceil(np.log10((maximum - minimum) / 1.5))) - 1)
    step = 10**exponent
    return (minimum, *range((minimum // step + 1) * step, maximum, step), maximum)


def params_of(learner: Learner, domain: Domain | None) -> dict[str, Any]:
    """The learner's parameters, for the target of ``domain``."""
    if isinstance(learner, Fitter):
        return learner.get_params(Fitter.CLASSIFICATION if domain is None else domain)
    return learner.params


def with_value(learner: Learner, domain: Domain, name: str, value: int) -> Learner:
    """The same learner, with its preprocessors, but with ``value`` for the parameter ``name``."""
    params = {**params_of(learner, domain), name: value}
    # Those that the user has connected. Without any, the learner's class has its own.
    given = learner.kwargs if isinstance(learner, Fitter) else vars(learner)
    if given.get("preprocessors"):
        params["preprocessors"] = given["preprocessors"]
    changed = type(learner)(**params)
    changed.use_default_preprocessors = learner.use_default_preprocessors
    return changed


@dataclass(frozen=True)
class _Shown:
    """What the plot shows, or what the present run computes."""

    parameter: Learner.FittedParameter
    values: tuple[int, ...]


@dataclass(frozen=True)
class _Found:
    """Scores that a run has found, and the ones that it adds to."""

    known: Known
    new: Known


class OWCloudParameterFitter(OWCloudTrainingWidget):
    """Score a learner on a cloud table with several values of a parameter."""

    name = "Cloud Parameter Fitter"
    description = (
        "Fit a learner with various values of a parameter, in parallel on the cloud machine, "
        "with scores computed on all rows."
    )
    icon = "icons/CloudParameterFitter.svg"
    category = sections.EVALUATE
    priority = 1110
    keywords = "cloud parameter fitter, tuning, hyperparameter, number of trees, components"
    want_main_area = True
    graph_name = "graph.plotItem"

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")
        learner = Input("Learner", Learner, doc="Random Forest or PLS.")

    class Error(OWCloudTrainingWidget.Error):
        missing_target = Msg("Data has no target.")
        incompatible_learner = Msg("{}")
        manual_steps_error = Msg("Invalid values for '{}': {}")
        min_max_error = Msg("Minimum must be less than maximum.")
        too_many_values = Msg(f"At most {MAX_VALUES:,} values can be compared, not {{:,}}.")

    class Warning(OWCloudTrainingWidget.Warning):
        no_parameters = Msg("{} has no parameters to fit.")
        no_scores = Msg("Some scores could not be computed.")

    class Information(OWCloudTrainingWidget.Information):
        without_target = Msg("Rows without a target value aren't used ({:,}).")

    DEFAULT_MINIMUM, DEFAULT_MAXIMUM = 1, 9
    FROM_RANGE, MANUAL = range(2)
    parameter_index: int = Setting(0, schema_only=True)
    type: int = Setting(FROM_RANGE)
    minimum: int = Setting(DEFAULT_MINIMUM, schema_only=True)
    maximum: int = Setting(DEFAULT_MAXIMUM, schema_only=True)
    manual_steps: str = Setting("", schema_only=True)
    auto_commit: bool = Setting(True)
    visual_settings: dict = Setting({}, schema_only=True)

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        self.learner: Learner | None = None
        self.known: Known = {}
        self.shown: _Shown | None = None
        #: The values of the last job with this learner and data.
        self.result: ValidateResult | None = None
        self.parameters_model = QStandardItemModel()

        self.graph = FitterPlot()
        self.mainArea.layout().addWidget(self.graph)
        self._add_settings()
        box = gui.vBox(self.controlArea, "Scores")
        self.info_label = QLabel()
        box.layout().addWidget(self.info_label)
        self.add_run_button(box)
        gui.rubber(self.controlArea)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        VisualSettingsDialog(self, self.graph.parameter_setter.initial_settings)
        self._read_values()
        self.show_run()

    def _add_settings(self) -> None:
        layout = QGridLayout()
        gui.widgetBox(self.controlArea, "Settings", orientation=layout)
        self.parameter_combo = gui.comboBox(
            None,
            self,
            "parameter_index",
            model=self.parameters_model,
            callback=self._parameter_chosen,
        )
        layout.addWidget(self.parameter_combo, 0, 0, 1, 2)
        buttons = gui.radioButtons(None, self, "type", callback=self._settings_changed)
        layout.addWidget(gui.appendRadioButton(buttons, "Range:"), 1, 0)
        self.spins = []
        for row, (name, label) in enumerate((("minimum", "From:"), ("maximum", "To:")), 1):
            box = gui.hBox(None)
            spin = gui.spin(
                box,
                self,
                name,
                -MIN_MAX_SPIN,
                MIN_MAX_SPIN,
                label=label,
                alignment=Qt.AlignmentFlag.AlignRight,
                callback=lambda: self._typed(self.FROM_RANGE),
            )
            self.spins.append(spin)
            layout.addWidget(box, row, 1)
        self.range_preview = RangePreview()
        layout.addWidget(self.range_preview, 3, 0, 1, 2)
        gui.appendRadioButton(buttons, "Manual:")
        layout.addWidget(buttons, 4, 0)
        self.manual_edit = gui.lineEdit(
            None,
            self,
            "manual_steps",
            placeholderText="e.g. 10, 20, ..., 50",
            callback=lambda: self._typed(self.MANUAL),
        )
        # Its callback isn't called for a text that hasn't changed.
        self.manual_edit.returnPressed.connect(self._use_manual)
        layout.addWidget(self.manual_edit, 4, 1)

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.data
    @check_multiple_targets_input
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    @Inputs.learner
    def set_learner(self, learner: Learner | None) -> None:
        """Receive the Learner input. The range stays if the learner has the same parameters as
        the last one, or if a workflow has another one than the default."""
        before, self.learner = self.learner, learner
        parameters = self.fitted_parameters
        self.parameters_model.clear()
        for parameter in parameters:
            self.parameters_model.appendRow(QStandardItem(parameter.label))
        self.Warning.no_parameters.clear()
        if not parameters:
            if learner is not None:
                self.Warning.no_parameters(learner.name)
            return
        if before is not None:
            new = parameters != before.fitted_parameters
        else:
            now = (self.parameter_index, self.minimum, self.maximum)
            new = now == (0, self.DEFAULT_MINIMUM, self.DEFAULT_MAXIMUM)
        if new or self.parameter_index >= len(parameters):
            self.parameter_index = 0
        self.parameter_combo.setCurrentIndex(self.parameter_index)
        self._limit_range(new)

    def handleNewSignals(self) -> None:
        self.known, self.result = {}, None
        self._read_values()
        self.commit.now()

    @property
    def fitted_parameters(self) -> list[Learner.FittedParameter]:
        """The parameters that Orange's widget can fit. It knows only whole numbers."""
        if self.learner is None:
            return []
        return [parameter for parameter in self.learner.fitted_parameters if parameter.type is int]

    @property
    def parameter(self) -> Learner.FittedParameter | None:
        """The chosen one."""
        parameters = self.fitted_parameters
        return parameters[self.parameter_index] if parameters else None

    # ------------------------------------------------------------------
    # The values to try

    def _parameter_chosen(self) -> None:
        self._limit_range(new=True)
        self._settings_changed()

    def _typed(self, kind: int) -> None:
        self.type = kind
        self._settings_changed()

    def _use_manual(self) -> None:
        if self.type != self.MANUAL:
            self._typed(self.MANUAL)

    def _settings_changed(self) -> None:
        self._read_values()
        self.commit.deferred()

    def _limit_range(self, new: bool) -> None:
        """Keep the range within the parameter's limits. For a ``new`` parameter it goes from
        one limit to the other, or to the learner's own value where there is none."""
        parameter = self.parameter
        domain = None if self.data is None else self.data.domain
        own = params_of(self.learner, domain)[parameter.name]
        low, high = parameter.min, parameter.max
        with signal_blocking(self.spins[0]), signal_blocking(self.spins[1]):
            for spin in self.spins:
                spin.setRange(
                    -MIN_MAX_SPIN if low is None else low, MIN_MAX_SPIN if high is None else high
                )
            if new:
                self.minimum = own if low is None else low
                self.maximum = own if high is None else high
            else:
                self.minimum = self.minimum if low is None else max(self.minimum, low)
                self.maximum = self.maximum if high is None else min(self.maximum, high)
        limits = {
            (False, False): f"Enter a list of values between {low} and {high}.",
            (False, True): f"Enter a list of values greater or equal to {low}.",
            (True, False): f"Enter a list of values smaller or equal to {high}.",
        }
        self.manual_edit.setToolTip(limits.get((low is None, high is None), ""))

    def _read_values(self) -> tuple[int, ...]:
        """The values to try, or none with an error."""
        self.Error.min_max_error.clear()
        self.Error.manual_steps_error.clear()
        self.Error.too_many_values.clear()
        values: tuple[int, ...] = ()
        if self.type == self.FROM_RANGE:
            if self.maximum < self.minimum:
                self.Error.min_max_error()
            else:
                values = range_values(self.minimum, self.maximum)
        elif self.parameter is not None:
            values = self._manual_values(self.parameter)
        self.range_preview.set_steps(values if self.type == self.FROM_RANGE else None)
        if len(values) > MAX_VALUES:
            self.Error.too_many_values(len(values))
            return ()
        return values

    def _manual_values(self, parameter: Learner.FittedParameter) -> tuple[int, ...]:
        try:
            values = userinput.numbers_from_list(
                self.manual_steps, int, parameter.min, parameter.max
            )
        except ValueError as exc:
            self.Error.manual_steps_error(parameter.label, exc)
            return ()
        if values and "..." not in self.manual_steps:
            self.manual_steps = ", ".join(map(str, values))
        return values

    # ------------------------------------------------------------------
    # On the machine

    def start_run(self) -> None:
        if self.waits_for_machine:  # it is back: go on with the values that were cut off
            self.begin_run()
            self._fit(self.shown)
        else:
            self.commit.now()

    def _check(self) -> bool:
        """Show why the inputs can't be used, without the machine."""
        self.Error.missing_target.clear()
        self.Error.incompatible_learner.clear()
        if self.data is None or self.learner is None:
            return False
        if not is_cloud_table(self.data):
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
            return False
        if self.data.domain.class_var is None:
            self.Error.missing_target()
            return False
        reason = self.learner.incompatibility_reason(self.data.domain)
        if reason:
            self.Error.incompatible_learner(reason)
            return False
        return self.parameter is not None

    @gui.deferred
    def commit(self) -> None:
        """Show the scores for the present settings."""
        self.begin_run()
        shown = None
        if self._check() and (values := self._read_values()):
            shown = _Shown(self.parameter, values)
        self._fit(shown)

    def _fit(self, shown: _Shown | None) -> None:
        """Show these scores, after computing those that aren't known yet."""
        self.shown = shown
        if shown is not None:
            name = shown.parameter.name
            missing = tuple(value for value in shown.values if (name, value) not in self.known)
            if missing:
                self._compute(_Shown(shown.parameter, missing))
        self._draw()
        self.show_run()

    def _compute(self, wanted: _Shown) -> None:
        """Compute the scores of these values on the machine (a ``validate`` job)."""
        data, learner, known = self.data, self.learner, self.known
        name, label = wanted.parameter.name, wanted.parameter.label
        learners = [with_value(learner, data.domain, name, value) for value in wanted.values]
        names = [f"{label}: {value}" for value in wanted.values]
        params = ValidateParams(folds=N_FOLD, names=names).model_dump()

        def found(scores: list[Scores | None]) -> _Found:
            pairs = zip(wanted.values, scores, strict=True)
            return _Found(known, {(name, v): tuple(pair) for v, pair in pairs if pair is not None})

        def done(result: ValidateResult) -> None:
            self.result = result
            self.on_partial_result(found(result.scores))

        def work(task: CloudTask) -> ValidateResult:
            job = {
                "inputs": {"data": task.resolve(data)},
                "params": params,
                "objects": {"learners": learners},
            }
            result = self.run_training(
                task,
                JobKind.VALIDATE,
                job,
                "Fitting",
                on_values=lambda values: task.send_partial(found(values["scores"])),
            )
            return ValidateResult.model_validate(result.values)

        if self.run_cloud(work, on_done=done):
            self.running = "validate"  # after run_cloud, whose cancel() resets it

    def on_partial_result(self, result: Any) -> None:
        """Scores, or how long the run will take."""
        if not isinstance(result, _Found):
            super().on_partial_result(result)
            return
        result.known.update(result.new)
        if result.known is self.known:
            self._draw()
            self.show_run()

    # ------------------------------------------------------------------
    # What the widget shows

    def scores(self) -> dict[int, Scores]:
        """The scores in the plot, by the parameter's value."""
        if self.shown is None:
            return {}
        name = self.shown.parameter.name
        found = {value: self.known.get((name, value)) for value in self.shown.values}
        return {value: scores for value, scores in found.items() if scores is not None}

    def _draw(self) -> None:
        self.graph.clear_all()
        scores = self.scores()
        self.Warning.no_scores(shown=any(None in pair for pair in scores.values()))
        if not scores:
            self.graph.legend.hide()
            return
        scorer = Score.registry["AUC" if self.data.domain.has_discrete_class else "R2"]
        bars = [
            (value, tuple(np.nan if score is None else score for score in pair))
            for value, pair in scores.items()
        ]
        self.graph.set_data(bars, scorer.name, self.shown.parameter.label)

    def show_run(self) -> None:
        super().show_run()
        skipped = self.result.rows_without_target if self.result is not None else 0
        self.Information.without_target(skipped, shown=bool(skipped))
        self.info_label.setText(self._info_text())

    def _info_text(self) -> str:
        if self.data is None or self.learner is None:
            missing = [n for n, v in (("data", self.data), ("learner", self.learner)) if v is None]
            return "No " + " and no ".join(missing) + "."
        if self.shown is None:
            return "Nothing to compute."
        n_known, n_values = len(self.scores()), len(self.shown.values)
        if self.running or n_known < n_values:
            text = f"{n_known} of {n_values} values are done."
            if self.running:
                takes = self.takes and f", {self.takes}"
                text = f"Fitting on the cloud machine{takes}…\n{text}"
            return text
        text = f"On the training data, and with\n{N_FOLD}-fold cross-validation"
        result = self.result
        if result is None:
            return text + "."
        return (
            f"{text}.\n{result.rows:,} rows, {result.parts} parts, up to {result.parallel} "
            "at a time."
        )

    def set_visual_settings(self, key: KeyType, value: ValueType) -> None:
        """Change how the plot looks. The dialog of Orange's plots calls this."""
        self.graph.parameter_setter.set_parameter(key, value)
        self.visual_settings[key] = value

    def send_report(self) -> None:
        if self.shown is None:
            return
        self.report_items(
            "Settings",
            [
                ("Learner", self.learner.name),
                ("Parameter", self.shown.parameter.label),
                ("Range", ", ".join(map(str, self.shown.values))),
                ("Scores", self.info_label.text().replace("\n", " ")),
            ],
        )
        self.report_name("Plot")
        self.report_plot()


if __name__ == "__main__":  # pragma: no cover
    from Orange.modelling import RandomForestLearner

    WidgetPreview(OWCloudParameterFitter).run(set_learner=RandomForestLearner())
