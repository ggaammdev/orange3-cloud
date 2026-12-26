"""The base of the Cloud widgets whose job finds something for each row, leaves it on the
machine for the steps of the widget's outputs, and may take many minutes: Cloud Outliers,
Cloud Neighbors, Cloud Manifold Learning, and those of
:mod:`~orangecontrib.cloud.widgets.clustering`. A viewer with such a job, Cloud Self-Organizing
Map, only has the mixin :class:`KeepsFound`.

* **Long runs.** :meth:`KeepsFound.find` runs the job, which first only says how long it would
  take if that is more than a minute (the param ``most_seconds``). The widget shows it with a
  Stop button, and starts another job without this limit.
* **What was found** stays in :attr:`KeepsFound.found`, with the ID of the object on the
  machine. The outputs' steps name it
  (:class:`~orangecontrib.cloud.protocol.recipes.found.UsesFound`), so it stays there while the
  widget sends them, also during a run that finds something else.
* **Memory.** If the machine then has no room for both, the widget sends nothing any more, and
  the run begins again without what was found before (:meth:`~KeepsFound.on_exception`).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from AnyQt.QtCore import QTimer
from AnyQt.QtWidgets import QWidget
from Orange.widgets import gui
from Orange.widgets.widget import Msg
from pydantic import BaseModel

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.data.cloud_distances import DistancesTooLargeError
from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobKind, JobResult
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["LONG_RUNTIME", "LONG_RUNTIME_TEXT", "Found", "KeepsFound", "OWCloudFindingWidget"]

#: The widget says how long a run takes if it is longer than this (seconds).
LONG_RUNTIME = 60.0
LONG_RUNTIME_TEXT = "{} (a rough estimate). Press Stop to cancel."


def _is_too_large(ex: Exception) -> bool:
    """Whether a run didn't begin because the machine has too little free memory for it."""
    refused = isinstance(ex, CloudError) and ex.code == ErrorCode.PAYLOAD_TOO_LARGE
    return refused or isinstance(ex, DistancesTooLargeError)


class Found(Protocol):
    """What a job found: an object on the machine."""

    object_id: str
    machine_id: str | None


class KeepsFound:
    """A mixin for a Cloud widget that uses what its last job left on the machine (see the
    module's documentation)."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        #: What the last job found, while it can be used.
        self.found: Found | None = None

    @property
    def machine_id(self) -> str | None:
        """The machine that the widget is connected to."""
        handle = self.session.handle
        return handle.machine_id if handle is not None else None

    def forget_found(self) -> None:
        """What was found isn't used any more, unless an output still needs it."""
        self.found = None

    def still_used(self) -> set[str]:
        """What was found. Extend it with other objects."""
        return set() if self.found is None else {self.found.object_id}

    @abstractmethod
    def sends_found(self) -> bool:
        """Whether an output needs what an earlier run found."""

    @abstractmethod
    def send_nothing(self) -> None:
        """Clear the outputs, whether or not they wait for the user, and forget what they
        need."""

    @abstractmethod
    def run_again(self) -> None:
        """Do what the last run was to do."""

    def on_exception(self, ex: Exception) -> None:
        """Also try again, once, without what the outputs need, if that took the memory."""
        again = self.sends_found() and _is_too_large(ex)
        super().on_exception(ex)
        if again:
            self.send_nothing()
            QTimer.singleShot(0, self.run_again)  # a task can't start while the last one ends

    def find(
        self,
        task: CloudTask,
        kind: JobKind,
        inputs: Mapping[str, str],
        params: BaseModel,
        takes: Callable[[str, dict[str, Any]], str],
    ) -> JobResult:
        """The result of the job, after saying how long it takes if that is long.
        ``takes(duration, values)`` says it, for the ``values`` of the first job."""
        given = params.model_dump()
        job = task.client.submit_job(kind, inputs, {**given, "most_seconds": LONG_RUNTIME})
        result = task.wait_for_job(job, of_whole_task=True)
        if not result.objects and "expected_seconds" in result.values:
            duration = rough_duration(result.values["expected_seconds"])
            task.send_partial(takes(duration, result.values))
            result = task.run_job(kind, inputs, given)
        return result


class OWCloudFindingWidget(KeepsFound, OWCloudStepWidget, openclass=True):
    """Base class of these widgets (see the module's documentation). A subclass adds the
    button with :meth:`add_run_button`."""

    class Warning(OWCloudBaseWidget.Warning):
        long_runtime = Msg(LONG_RUNTIME_TEXT)

    class Information(OWCloudBaseWidget.Information):
        stopped = Msg('Stopped. Press "Start" to compute with these settings.')

    def add_run_button(self, box: QWidget) -> None:
        """The button that stops a long run, or starts it again."""
        self.run_button = gui.button(box, self, "Stop", callback=self.toggle_run)
        self.run_button.setVisible(False)

    def on_partial_result(self, result: str) -> None:
        """How long the run will take."""
        self.Warning.long_runtime(result)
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
        self.run_ended()
        self.send_output(None)
        self.delete_unused()
        self.Information.stopped()
        self._offer_run("Start")

    def sends_found(self) -> bool:
        return self.output is not None

    def send_nothing(self) -> None:
        self.send_output(None)
        self.forget_found()

    def run_again(self) -> None:
        self._apply_to_new_data()

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self.run_again()

    def run_ended(self) -> None:
        """Take back what the widget said about the run."""
        self.Warning.long_runtime.clear()
        self._offer_run(None)

    # Overriding these two, call them.

    def data_changed(self) -> None:
        self.Information.clear()
        self.run_ended()

    def check(self) -> bool:
        self.Information.clear()
        self.run_ended()
        return True

    def on_exception(self, ex: Exception) -> None:
        self.run_ended()
        super().on_exception(ex)
