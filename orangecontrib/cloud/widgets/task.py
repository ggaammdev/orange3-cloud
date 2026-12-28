"""What a Cloud widget's background work gets: the calls to the machine, wired to the
widget's progress bar, status text and cancelling.

:meth:`~orangecontrib.cloud.widgets.base.OWCloudBaseWidget.run_cloud` runs a function in a
worker thread and gives it a :class:`CloudTask`.

**The progress bar.** A task gives the progress of its own work, from 0 to 1. The steps
that the machine replays first to get a cloud table (:meth:`CloudTask.resolve`) take half of
what is left of the bar, and the task's work goes on in the rest. A table that is on the
machine already takes nothing. The bar never goes back.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from Orange.widgets.utils.concurrent import TaskState

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import (
    CloudCancelled,
    CloudConnectionError,
    CloudError,
    CloudNotFoundError,
)
from orangecontrib.cloud.data.remote_table import (
    CloudRef,
    RemoteTable,
    is_cloud_table,
    n_replays,
    preprocessed,
    resolve,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobInfo, JobResult, JobState
from orangecontrib.cloud.widgets.left_on_machine import LeftOnMachine

__all__ = ["CloudTask", "run_again_if_gone"]

log = logging.getLogger(__name__)

#: The share of what is left of the progress bar that replaying a table's steps takes, when
#: the task goes on with the table.
REPLAY_SHARE = 0.5


class CloudTask:
    """What a function run by :meth:`OWCloudBaseWidget.run_cloud` gets. It
    runs in a worker thread: don't touch the widget's GUI from it.

    * :attr:`client`: the machine's :class:`CloudClient`,
    * :meth:`run_job`: submit a job and wait for it, with progress, status
      text and cancelling wired to the widget, and :meth:`job_object` for a job
      whose answer is an object,
    * :meth:`resolve` / :meth:`n_rows` / :meth:`preprocessed`: a cloud
      table's ID on the machine, its number of rows, and the table with one
      more step that the machine computes,
    * :meth:`set_progress` / :meth:`set_status` for other steps,
    * :meth:`send_partial`: hand something to the widget before the end,
    * :meth:`free`: delete what the task doesn't need any more on the machine,
    * :meth:`is_cancelled`: check it in long loops of your own.
    """

    def __init__(
        self,
        client: CloudClient,
        state: TaskState,
        machine_id: str | None = None,
        lost_jobs: list[str] | None = None,
        left: LeftOnMachine | None = None,
    ):
        self.client = client
        #: The machine's ``MachineHandle.machine_id``.
        self.machine_id = machine_id
        self._state = state
        #: Gets the jobs that go on without the task, because the connection broke.
        self._lost_jobs = [] if lost_jobs is None else lost_jobs
        #: Gets what the jobs leave on the machine, except for replayed tables.
        self._left = LeftOnMachine() if left is None else left
        #: Where the task's own work begins on the progress bar (0 to 1), and where the bar is.
        self._begin = self._bar = 0.0
        #: Results of the jobs run so far (for the status line's runtime).
        self.job_results: list[JobResult] = []
        #: Cloud tables whose rows the machine has counted (after a filter), and their number.
        self.counted: list[tuple[CloudRef, int]] = []
        #: The rows of the largest cloud table that the task used or made, as far as known.
        self.most_rows: int | None = None

    def _saw_rows(self, *rows: int) -> None:
        self.most_rows = max((*rows, self.most_rows or 0)) if rows else self.most_rows

    def is_cancelled(self) -> bool:
        """True once the user cancelled the task."""
        return self._state.is_interruption_requested()

    # Once cancelled, these do nothing: the widget may be gone with the state.

    def set_progress(self, fraction: float) -> None:
        """Progress of the task's own work, from 0 to 1 (see the module's documentation)."""
        self._move_bar(self._begin + (1 - self._begin) * max(0.0, min(1.0, fraction)))

    def _move_bar(self, to: float) -> None:
        self._bar = max(self._bar, to)
        if not self.is_cancelled():
            self._state.set_progress_value(100 * self._bar)

    def begin_here(self) -> None:
        """What the task does next has all that is left of the progress bar."""
        self._begin = self._bar

    def set_status(self, text: str) -> None:
        """Show ``text`` as the task's status."""
        if not self.is_cancelled():
            self._state.set_status(text)

    def send_partial(self, value: Any) -> None:
        """Hand ``value`` to the widget's ``on_partial_result`` (GUI thread),
        e.g. something learned before the job finishes."""
        if not self.is_cancelled():
            self._state.set_partial_result(value)

    def run_job(
        self,
        kind: str,
        inputs: Mapping[str, str | list[str]] | None = None,
        params: Mapping[str, Any] | None = None,
        objects: Mapping[str, Any] | None = None,
        *,
        progress_range: tuple[float, float] = (0.0, 1.0),
    ) -> JobResult:
        """Submit a job and wait until it finishes; returns its result.

        The job's progress fills ``progress_range`` of the widget's progress
        bar. If the task is cancelled (new run, :meth:`~OWCloudBaseWidget.
        cancel`, closing the widget), the job is cancelled on the machine
        and :class:`CloudCancelled` is raised. Failed jobs raise their
        :class:`CloudError`.
        """
        if self.is_cancelled():
            raise CloudCancelled(ErrorCode.CANCELLED, "The job was cancelled.")
        self.set_status("Sending the job to the cloud machine")
        job = self.client.submit_job(kind, inputs=inputs, params=params, objects=objects)
        return self.wait_for_job(job, progress_range=progress_range)

    def wait_for_job(
        self,
        job: JobInfo,
        *,
        progress_range: tuple[float, float] = (0.0, 1.0),
        of_whole_task: bool = False,
        on_values: Callable[[dict[str, Any]], None] | None = None,
    ) -> JobResult:
        """Wait for a job started otherwise (e.g. ``POST /v1/tables/{id}/export``), as
        :meth:`run_job` does, and return its result. ``of_whole_task``: the job does a part
        of the task's work, but says how far all of it is. ``on_values`` gets what the job
        has found so far, whenever that is more (``JobInfo.values``)."""
        low, high = progress_range

        def show(fraction: float) -> None:
            if fraction < 1 or not of_whole_task:  # the machine sets 1 for every job that ends
                self.set_progress(low + (high - low) * fraction)

        try:
            result = self._wait(job, show, on_values)
        except CloudConnectionError:
            self._lost_jobs.append(job.id)
            raise
        self._left.add(self.machine_id, result)
        if not of_whole_task:
            self.set_progress(high)
        return result

    def _wait(
        self,
        job: JobInfo,
        on_progress: Callable[[float], None],
        on_values: Callable[[dict[str, Any]], None] | None = None,
    ) -> JobResult:
        def report(fraction: float, text: str) -> None:
            on_progress(fraction)
            if text:
                self.set_status(text)

        result = self.client.wait_for_job(job, report, self.is_cancelled, on_values=on_values)
        self.job_results.append(result)
        self._saw_rows(*(table.n_rows for table in result.tables.values()))
        return result

    def cancel_lost_jobs(self) -> None:
        """Cancel the jobs of earlier tasks that go on, for nobody, since the connection
        to the machine broke, and note what those left that are done. Those that replay a
        table's steps go on: other widgets may wait for them, and this one needs the table
        again."""
        while self._lost_jobs:
            job_id = self._lost_jobs[-1]
            try:
                if self.client.cancel_job(job_id).state is JobState.DONE:
                    self._left.add(self.machine_id, self.client.job_result(job_id))
            except CloudNotFoundError as exc:
                log.debug("The job is gone, as is its machine: %s", exc)
            self._lost_jobs.pop()

    def _replaying(self, ref: CloudRef, share: float) -> Callable[[JobInfo], JobResult]:
        """Waits for the jobs that replay the steps of the cloud table ``ref``. Those that
        the machine has to do take ``share`` of what is left of the progress bar."""
        left = n_replays(ref)
        end = self._begin + (1 - self._begin) * share

        def wait(job: JobInfo) -> JobResult:
            nonlocal left
            begin, jobs, left = self._begin, max(left, 1), left - 1
            if job.state.finished:  # the machine had the table already
                return self._wait(job, lambda _: None)
            part = (end - begin) / jobs
            result = self._wait(job, lambda f: self._move_bar(begin + part * f))
            self._begin = begin + part
            self._move_bar(self._begin)
            return result

        return wait

    def wait_for_file(
        self, job: JobInfo, *, progress_range: tuple[float, float] = (0.0, 1.0)
    ) -> dict[str, Any]:
        """The values of a job that writes a file for ``GET /v1/downloads``, whose
        ``download_id`` is among them. The file goes if the task is cancelled."""
        try:
            return self.wait_for_job(job, progress_range=progress_range).values
        except CloudCancelled:
            try:
                written = self.client.job_result(job.id).values
            except CloudError as exc:  # as it should be: the job was cancelled too
                log.debug("The cancelled job wrote no file: %s", exc)
            else:
                self.delete_file(written["download_id"])
            raise

    def delete_file(self, download_id: str) -> None:
        """Delete a file that a job wrote. If that fails, the machine does it later,
        before it writes others."""
        try:
            self.client.delete_download(download_id)
        except CloudError as exc:
            log.info("A file is still on the machine: %s", exc)

    def resolve(self, data: Any, used_as: str | None = None, *, share: float = REPLAY_SHARE) -> str:
        """The ID on the machine of the cloud table ``data``, with its steps
        replayed (:func:`~orangecontrib.cloud.data.remote_table.resolve`), which takes
        ``share`` of what is left of the progress bar."""
        if not is_cloud_table(data):
            return resolve(data, self.client)  # raises
        if data.ref.n_rows is not None:
            self._saw_rows(data.ref.n_rows)
        replaying, last = self._replaying(data.ref, share), None

        def wait(job: JobInfo) -> JobResult:
            nonlocal last
            last = replaying(job)
            return last

        table_id = resolve(data, self.client, self.machine_id, wait, used_as)
        if last is not None:  # the last job made the table itself
            self.counted.append((data.ref, last.tables["table"].n_rows))
        return table_id

    def n_rows(self, data: RemoteTable) -> int:
        """The rows of the cloud table ``data``, from the machine if they aren't
        known here (after a filter)."""
        if data.ref.n_rows is not None:
            return data.ref.n_rows
        return self.client.table_info(self.resolve(data)).n_rows

    def preprocessed(self, data: Any, recipe: Any, *, share: float = 1.0) -> RemoteTable:
        """The cloud table ``data`` with one more step, ``recipe``, computed on
        all rows (:func:`~orangecontrib.cloud.data.remote_table.preprocessed`), which
        takes ``share`` of what is left of the progress bar."""
        wait = None
        if is_cloud_table(data):
            wait = self._replaying(data.ref.add("preprocess", recipe), share)
        return preprocessed(data, recipe, self.client, self.machine_id, wait)

    def get_object(
        self, object_id: str, *, progress_range: tuple[float, float] = (0.0, 1.0)
    ) -> Any:
        """Download a stored object; the download fills ``progress_range`` of
        the progress bar and stops with :class:`CloudCancelled` when the task
        is cancelled."""
        low, high = progress_range

        def on_progress(received: int, total: int | None) -> None:
            if self.is_cancelled():
                raise CloudCancelled(ErrorCode.CANCELLED, "The download was cancelled.")
            if total:
                self.set_progress(low + (high - low) * received / total)

        return self.client.get_object(object_id, on_progress)

    def has_object(self, object_id: str) -> bool:
        """Whether the machine still has an object. Ask before you use the ID of an earlier
        job's object in a step: nothing else notices that it is gone, for example after the
        machine's worker restarted, until a widget needs the step's table."""
        try:
            self.client.object_info(object_id)
        except CloudNotFoundError as exc:
            log.info("An object of an earlier job is gone: %s", exc)
            return False
        return True

    def job_object(
        self, kind: str, inputs: Mapping[str, str | list[str]], params: Mapping[str, Any], name: str
    ) -> Any:
        """The object ``name`` of a job's result, for what is too large for its values. It is
        deleted on the machine then."""
        result = self.run_job(kind, inputs, params, progress_range=(0.0, 0.95))
        object_id = result.objects[name].id
        try:
            return self.get_object(object_id, progress_range=(0.95, 1.0))
        finally:
            self.free([object_id])

    def free(self, ids: Iterable[str]) -> None:
        """Delete tables and objects that nothing uses any more on the machine (best effort)."""
        self._left.delete(self.client, ids)


def run_again_if_gone(fn: Callable[[CloudTask], Any], task: CloudTask) -> Any:
    """``fn(task)``, and once more if something it used on the machine was
    gone (``not_found``): the machine may drop a derived table to make room
    after ``fn`` got its ID, and resolving the cloud table makes it again."""
    try:
        return fn(task)
    except CloudError as exc:
        if not any(isinstance(e, CloudNotFoundError) for e in (exc, exc.__cause__)):
            raise
        log.info("Something the task used is gone, running it again: %s", exc)
    task.begin_here()
    return fn(task)
