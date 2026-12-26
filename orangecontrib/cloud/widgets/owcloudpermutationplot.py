"""Cloud Permutation Plot: does a learner find more in the data than chance?

The options, the plot and the numbers are those of Orange's Permutation Plot: the target is
shuffled many times, and the learner is scored on each such table, on the rows that it was
trained on and with 7-fold cross-validation. A ``permute`` job (``server/ops/permute.py``) does
it on all rows, side by side, and gives the scores of a permutation as soon as they are there.

A permutation has a number, and the machine makes the same one for it every time. So the widget
keeps the scores for this learner and data: more permutations compute only the new ones, and so
does Start after Stop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from AnyQt.QtCore import Qt, QTimer
from AnyQt.QtWidgets import QLabel
from Orange.base import Learner
from Orange.data import Table
from Orange.evaluation.scoring import Score
from Orange.widgets import gui
from Orange.widgets.evaluate.owpermutationplot import N_FOLD, PermutationPlot
from Orange.widgets.settings import Setting
from Orange.widgets.utils.multi_target import check_multiple_targets_input
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg
from orangewidget.utils.visual_settings_dlg import KeyType, ValueType, VisualSettingsDialog

from orangecontrib.cloud.data.remote_table import LOCAL_DATA, is_cloud_table
from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.jobs import JobKind, PermuteParams, PermuteResult
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.finding import LONG_RUNTIME
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.training import OWCloudTrainingWidget

__all__ = ["OWCloudPermutationPlot", "line_through"]

#: Another number of permutations starts a run when it has stayed for this time
#: (milliseconds): an arrow of the box changes it one by one.
WAIT = 400

#: A cell of the table that shows where the lines begin and end.
CELL = '<{0} style="padding: 2px 4px" align=right>{1}</{0}>'


@dataclass(frozen=True)
class Point:
    """A permutation in the plot: how much its target is like the true one (percent), and the
    scores on the training data and cross-validated."""

    correlation: float
    train: float | None
    tested: float | None


#: The permutations that are scored, by their number. 0 is the target as it is.
Known = dict[int, Point]


@dataclass(frozen=True)
class _Found:
    """Points that a run has found, and the ones that it adds to."""

    known: Known
    new: Known
    #: About how long the run takes in all.
    seconds: float = 0.0


def line_through(correlations: Sequence[float], scores: Sequence[float]) -> tuple[float, float]:
    """Orange's line: its value at a correlation of 0, and its slope. It goes through the first
    point, that of the true target, and the mean of the others."""
    x, y = np.mean(correlations[1:]), np.mean(scores[1:])
    if x == correlations[0]:  # a few rows, always shuffled to the same target
        return float("nan"), float("nan")
    slope = (scores[0] - y) / (correlations[0] - x)
    return float(y - slope * x), float(slope)


class OWCloudPermutationPlot(OWCloudTrainingWidget):
    """Compare a learner's scores on a cloud table with those for a shuffled target."""

    name = "Cloud Permutation Plot"
    description = (
        "Compare a learner's scores with those for a shuffled target, in parallel on the cloud "
        "machine, computed on all rows."
    )
    icon = "icons/CloudPermutationPlot.svg"
    category = sections.EVALUATE
    priority = 1100
    keywords = "cloud permutation plot, permutation test, overfitting, shuffled target, chance"
    want_main_area = True
    graph_name = "graph.plotItem"

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")
        learner = Input("Learner", Learner, doc="The learner to test.")

    class Error(OWCloudTrainingWidget.Error):
        missing_target = Msg("Data has no target.")
        incompatible_learner = Msg("{}")

    class Warning(OWCloudTrainingWidget.Warning):
        no_scores = Msg("Some scores could not be computed.")

    class Information(OWCloudTrainingWidget.Information):
        without_target = Msg("Rows without a target value aren't used ({:,}).")

    n_permutations: int = Setting(20)
    visual_settings: dict = Setting({}, schema_only=True)

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        self.learner: Learner | None = None
        self.known: Known = {}
        #: The values of the last job with this learner and data.
        self.result: PermuteResult | None = None
        self._wait = QTimer(self, singleShot=True, interval=WAIT)
        self._wait.timeout.connect(self.start_run)

        self.graph = PermutationPlot()
        self.mainArea.layout().addWidget(self.graph)
        box = gui.vBox(self.controlArea, "Settings")
        gui.spin(
            box, self, "n_permutations", 1, 1000, label="Permutations:",
            callback=self._wait.start, keyboardTracking=False,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Info")
        self.lines_label = QLabel(textFormat=Qt.TextFormat.RichText)
        self.info_label = QLabel()
        box.layout().addWidget(self.lines_label)
        box.layout().addWidget(self.info_label)
        self.add_run_button(box)
        gui.rubber(self.controlArea)
        VisualSettingsDialog(self, self.graph.parameter_setter.initial_settings)
        self._draw()
        self.show_run()

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.data
    @check_multiple_targets_input
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    @Inputs.learner
    def set_learner(self, learner: Learner | None) -> None:
        """Receive the Learner input."""
        self.learner = learner

    def handleNewSignals(self) -> None:
        self.known, self.result = {}, None
        self.start_run()

    # ------------------------------------------------------------------
    # On the machine

    def _check(self) -> bool:
        """Show why the inputs can't be used, without the machine."""
        self.Error.missing_target.clear()
        self.Error.incompatible_learner.clear()
        if self.data is None or self.learner is None:
            return False
        if not is_cloud_table(self.data):
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
            return False
        reason = self.learner.incompatibility_reason(self.data.domain)
        if reason:
            self.Error.incompatible_learner(reason)
            return False
        if self.data.domain.class_var is None:
            self.Error.missing_target()
            return False
        return True

    def toggle_run(self) -> None:
        """Also don't start the run for a number that was chosen just before."""
        self._wait.stop()
        super().toggle_run()

    def start_run(self) -> None:
        """Score the permutations that aren't known yet."""
        self._wait.stop()
        self.begin_run()
        if self._check():
            missing = [i for i in range(self.n_permutations + 1) if i not in self.known]
            if missing:
                self._compute(missing)
        self._draw()
        self.show_run()

    def _compute(self, numbers: list[int]) -> None:
        """Score these permutations on the machine (a ``permute`` job)."""
        data, learner, known = self.data, self.learner, self.known
        params = PermuteParams(permutations=numbers, folds=N_FOLD).model_dump()

        def found(values: dict[str, Any]) -> _Found:
            scored = zip(numbers, values["correlations"], values["scores"], strict=True)
            new = {n: Point(like, *pair) for n, like, pair in scored if pair is not None}
            return _Found(known, new, values.get("expected_seconds", 0.0))

        def done(result: PermuteResult) -> None:
            self.result = result
            self.on_partial_result(found(result.model_dump()))

        def work(task: CloudTask) -> PermuteResult:
            job = {
                "inputs": {"data": task.resolve(data)},
                "params": params,
                "objects": {"learner": learner},
            }
            result = self.run_training(
                task,
                JobKind.PERMUTE,
                job,
                "A permutation test with",
                on_values=lambda values: task.send_partial(found(values)),
            )
            return PermuteResult.model_validate(result.values)

        if self.run_cloud(work, on_done=done):
            self.running = "permute"  # after run_cloud, whose cancel() resets it

    def on_partial_result(self, result: Any) -> None:
        """Points, or how long the run will take."""
        if not isinstance(result, _Found):
            super().on_partial_result(result)
            return
        result.known.update(result.new)
        if result.known is not self.known:
            return
        self.takes = rough_duration(result.seconds) if result.seconds > LONG_RUNTIME else ""
        self.Warning.long_runtime(f"The permutations take {self.takes}", shown=bool(self.takes))
        self._draw()
        self.show_run()

    # ------------------------------------------------------------------
    # What the widget shows

    def points(self) -> Known:
        """The points for the present number of permutations, by the permutations' numbers."""
        return {n: self.known[n] for n in sorted(self.known) if n <= self.n_permutations}

    def lines(self) -> dict[str, tuple[float, float]]:
        """The two lines in the plot (:func:`line_through`), by the names of their points."""
        points = self._drawn()
        if not points:
            return {}
        correlations = [point.correlation for point in points]
        return {
            "Train": line_through(correlations, [point.train for point in points]),
            "CV": line_through(correlations, [point.tested for point in points]),
        }

    def _drawn(self) -> list[Point]:
        """The points that can be drawn, that of the true target first. Without it, or without
        any other, there are no lines, and none are drawn."""
        points = {n: p for n, p in self.points().items() if None not in (p.train, p.tested)}
        return list(points.values()) if 0 in points and len(points) > 1 else []

    def _draw(self) -> None:
        self.Warning.no_scores(
            shown=any(None in (p.train, p.tested) for p in self.points().values())
        )
        points, lines = self._drawn(), self.lines()
        self.lines_label.setVisible(bool(lines))
        if not lines:
            self.graph.clear()
            self.graph.legend.hide()
            return
        scorer = Score.registry["AUC" if self.data.domain.has_discrete_class else "R2"]
        self.graph.set_data(
            np.array([point.correlation for point in points]),
            [point.train for point in points],
            *lines["Train"],
            [point.tested for point in points],
            *lines["CV"],
            scorer.name,
        )
        rows = [["", "Corr = 0", "Corr = 100"]]
        rows += [
            [name, f"{start:.4f}", f"{start + 100 * slope:.4f}"]
            for name, (start, slope) in lines.items()
        ]
        cells = [
            "".join(CELL.format("td" if i and j else "th", text) for j, text in enumerate(row))
            for i, row in enumerate(rows)
        ]
        self.lines_label.setText(f"<table><tr>{'</tr><tr>'.join(cells)}</tr></table>")

    def show_run(self) -> None:
        super().show_run()
        skipped = self.result.rows_without_target if self.result is not None else 0
        self.Information.without_target(skipped, shown=bool(skipped))
        self.info_label.setText(self._info_text())

    def _info_text(self) -> str:
        if self.data is None or self.learner is None:
            missing = [n for n, v in (("data", self.data), ("learner", self.learner)) if v is None]
            return "No " + " and no ".join(missing) + "."
        n_all, n_known = self.n_permutations, len(self.points().keys() - {0})
        if self.running or n_known < n_all:
            text = f"{n_known:,} of {n_all:,} permutations are done."
            if self.running:
                takes = self.takes and f", {self.takes}"
                text = f"Training on the cloud machine{takes}…\n{text}"
            return text
        text = f"{n_all:,} permutations, with {N_FOLD}-fold\ncross-validation"
        result = self.result
        if result is None:
            return text + "."
        return (
            f"{text}.\n{result.rows:,} rows, {result.parts:,} parts, up to {result.parallel} "
            "at a time."
        )

    def set_visual_settings(self, key: KeyType, value: ValueType) -> None:
        """Change how the plot looks. The dialog of Orange's plots calls this."""
        self.graph.parameter_setter.set_parameter(key, value)
        self.visual_settings[key] = value

    def send_report(self) -> None:
        if self.data is None or self.learner is None:
            return
        self.report_items(
            "Settings", [("Learner", self.learner.name), ("Permutations", self.n_permutations)]
        )
        if self._drawn():
            self.report_raw("Info", self.lines_label.text())
            self.report_name("Plot")
            self.report_plot()

    def onDeleteWidget(self) -> None:
        self._wait.stop()
        super().onDeleteWidget()


if __name__ == "__main__":  # pragma: no cover
    from Orange.classification import LogisticRegressionLearner

    WidgetPreview(OWCloudPermutationPlot).run(set_learner=LogisticRegressionLearner())
