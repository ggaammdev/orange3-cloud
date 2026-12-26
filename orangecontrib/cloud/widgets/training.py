"""The base of the Cloud widgets that train Orange's learners on the machine: Cloud Learner,
Cloud Test & Score, Cloud Parameter Fitter and Cloud Permutation Plot.

* **Stop.** Training can take long with any learner, and nothing says how long beforehand. So
  these widgets always have a button that stops the run, and starts it again after that.
* **CN2 Rule Induction** takes seconds for 1,000 rows and hours for 100,000. So
  :meth:`OWCloudTrainingWidget.run_training` first asks the machine for the time (the param
  ``most_seconds``) when that is long. The widget shows it. If it is more than
  :data:`VERY_LONG`, it doesn't start the run: the user does, with the button.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from AnyQt.QtWidgets import QWidget
from Orange.widgets import gui
from Orange.widgets.widget import Msg

from orangecontrib.cloud.client.providers.base import MachineHandle
from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.jobs import JobKind, JobResult
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget, machine_label
from orangecontrib.cloud.widgets.finding import LONG_RUNTIME, LONG_RUNTIME_TEXT
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["VERY_LONG", "NotStarted", "OWCloudTrainingWidget"]

#: Longer training only starts when the user says so (seconds).
VERY_LONG = 7200.0


class NotStarted(Exception):
    """The training would take very long: a text that says so, and the time, as words."""


class OWCloudTrainingWidget(OWCloudBaseWidget, openclass=True):
    """Base class of these widgets (see the module's documentation). A subclass adds the
    button with :meth:`add_run_button`, and has :meth:`start_run` and :meth:`show_run`. A run
    begins with :meth:`begin_run`, and :attr:`running` says what runs."""

    class Warning(OWCloudBaseWidget.Warning):
        long_runtime = Msg(LONG_RUNTIME_TEXT)
        not_started = Msg(
            "Not started: {} (a rough estimate). It is much faster on some of the rows (Cloud "
            'Data Sampler), or with a higher "Minimum rule coverage" or "Laplace accuracy" in '
            "CN2 Rule Induction. Press Start to train anyway."
        )

    class Information(OWCloudBaseWidget.Information):
        stopped = Msg("Stopped. Press Start to run it again.")

    #: What runs: "" for nothing, and "download" for a download of what was computed.
    running = ""
    #: How long the run takes, or the one that wasn't started, if that is long: "about 3 hours".
    takes = ""
    #: Whether the user wants the next run, or the present one, however long it takes.
    _anyway_next = _anyway = False

    def add_run_button(self, box: QWidget) -> None:
        """The button that stops a run, and starts it again."""
        self.run_button = gui.button(box, self, "Stop", self.toggle_run, autoDefault=False)

    def start_run(self) -> None:
        """Train with the present inputs and settings. Override."""
        raise NotImplementedError

    def show_run(self) -> None:
        """Show what runs, or what the last run found. Override, and call this one."""
        waits = self.Information.stopped.is_shown() or self.Warning.not_started.is_shown()
        self.run_button.setText("Start" if waits else "Stop")
        self.run_button.setEnabled(waits or bool(self.running))

    def begin_run(self) -> None:
        """Stop the present run, and take back what the widget said about it."""
        self.cancel()
        self._anyway, self._anyway_next = self._anyway_next, False
        self._clear_cloud_messages()
        self._clear_run_messages()

    def _clear_run_messages(self) -> None:
        self.takes = ""
        self.Warning.long_runtime.clear()
        self.Warning.not_started.clear()
        self.Information.stopped.clear()

    def toggle_run(self) -> None:
        """Stop what runs, or start the run again."""
        running = self.running
        if not running:
            self._anyway_next = self.Warning.not_started.is_shown()
            self.start_run()
            return
        self.cancel()
        self._clear_run_messages()
        if running != "download":
            self.Information.stopped()
        self.show_run()

    def run_training(
        self,
        task: CloudTask,
        kind: JobKind,
        job: Mapping[str, Any],
        verb: str,
        progress_range: tuple[float, float] = (0.0, 1.0),
        on_values: Callable[[dict[str, Any]], None] | None = None,
    ) -> JobResult:
        """The result of the job, with the ``inputs``, ``params`` and ``objects`` of ``job``,
        after saying how long it takes if that is long: "``verb`` CN2 Rule Induction on 100,000
        rows takes about 3 hours". Raises :class:`NotStarted` if it is very long. ``on_values``
        is as for :meth:`~.task.CloudTask.wait_for_job`."""

        def run(params: Mapping[str, Any]) -> JobResult:
            started = task.client.submit_job(kind, **{**job, "params": params})
            return task.wait_for_job(
                started, progress_range=progress_range, of_whole_task=True, on_values=on_values
            )

        params = job.get("params", {})
        result = run({**params, "most_seconds": LONG_RUNTIME})
        values = result.values
        if result.objects or "expected_seconds" not in values:
            return result
        duration = rough_duration(values["expected_seconds"])
        text = f"{verb} {values['learner']} on {values['rows']:,} rows takes {duration}"
        if values["expected_seconds"] > VERY_LONG and not self._anyway:
            raise NotStarted(text, duration)
        task.send_partial((text, duration))
        return run(params)

    # ------------------------------------------------------------------

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self._anyway_next = self._anyway
            self.start_run()

    def cancel(self) -> None:
        super().cancel()
        self.running = ""

    def on_partial_result(self, result: tuple[str, str]) -> None:
        """How long the run will take."""
        text, self.takes = result
        self.Warning.long_runtime(text)
        self.show_run()

    def on_done(self, outcome: Any) -> None:
        self.Warning.long_runtime.clear()
        super().on_done(outcome)
        self.running = ""
        self.show_run()

    def on_exception(self, ex: Exception) -> None:
        self.running = self.takes = ""
        self.Warning.long_runtime.clear()
        if isinstance(ex, NotStarted):
            text, self.takes = ex.args
            self.Warning.not_started(text)
        else:
            super().on_exception(ex)
        self.show_run()

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        if self.running == "download":
            return f"Downloaded from {machine_label(info, handle)}."
        return super().cloud_status_text(info, handle, runtime)
