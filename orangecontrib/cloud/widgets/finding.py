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
  (:class:`~orangecontrib.cloud.protocol.recipes.found.UsesFound`), so it stays there until
  :meth:`~KeepsFound.forget_found`. The next run deletes all objects of the widget's jobs that
  it doesn't use any more, also those of a run that was cut off.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from AnyQt.QtWidgets import QWidget
from Orange.widgets import gui
from Orange.widgets.widget import Msg
from pydantic import BaseModel

from orangecontrib.cloud.protocol.durations import rough_duration
from orangecontrib.cloud.protocol.jobs import JobKind, JobResult
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["LONG_RUNTIME", "LONG_RUNTIME_TEXT", "Found", "KeepsFound", "OWCloudFindingWidget"]

#: The widget says how long a run takes if it is longer than this (seconds).
LONG_RUNTIME = 60.0
LONG_RUNTIME_TEXT = "{} (a rough estimate). Press Stop to cancel."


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
        #: All objects that the widget's jobs left on a machine: (machine ID, ID).
        self._left: list[tuple[str | None, str]] = []

    @property
    def machine_id(self) -> str | None:
        """The machine that the widget is connected to."""
        handle = self.session.handle
        return handle.machine_id if handle is not None else None

    def forget_found(self) -> None:
        """What was found isn't used any more: the next run deletes it."""
        self.found = None

    def used_objects(self) -> set[str]:
        """The objects that the widget still uses. Override to add others."""
        return set() if self.found is None else {self.found.object_id}

    def unused_objects(self) -> list[str]:
        """The objects of this machine to delete now."""
        here, used = self.machine_id, self.used_objects()
        unused = [left for left in self._left if left[0] == here and left[1] not in used]
        for left in unused:  # not a new list: a run that was cut off may still add to it
            self._left.remove(left)
        return [object_id for _, object_id in unused]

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
        self._left += [(task.machine_id, info.id) for info in result.objects.values()]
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
        self.Information.stopped()
        self._offer_run("Start")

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
