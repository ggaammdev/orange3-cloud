"""The base class of the Cloud widgets.

:class:`OWCloudBaseWidget` gives every Cloud widget the same behaviour:

* a **Cloud box** at the top of the control area: a connection indicator (a
  coloured dot and a short text that follow the shared
  :class:`~orangecontrib.cloud.client.session.CloudSession`), the
  "Cloud settings…" and "Stop machine" buttons (Stop asks first, then does
  what Stop in the Cloud settings does), and a **status line** that says,
  after a run, where and with which versions the result was computed, and
  about what its jobs cost (recorded by the session);
* the question when Orange quits while a cloud machine runs
  (:mod:`~orangecontrib.cloud.gui.quit_question`, installed when a Cloud
  widget is created);
* :meth:`~OWCloudBaseWidget.run_cloud_job` and the more general
  :meth:`~OWCloudBaseWidget.run_cloud`, which run calls to the machine off the
  GUI thread (with Orange's :class:`~Orange.widgets.utils.concurrent.
  ConcurrentWidgetMixin`), wired to the widget's progress bar and status text;
* cancelling: a new run, :meth:`cancel` and closing the widget stop the
  running task, and the job on the machine is cancelled too. Closing the
  widget (Orange closes them all when it quits) waits at most
  :data:`CANCEL_WAIT` seconds for that: a machine that can't be reached
  cancels the job itself once Orange has been silent for its idle timeout;
* Orange's error messages for "not connected", lost connections, errors on
  the machine (with the machine's traceback in the message's details),
  running out of memory, and jobs the machine cancelled (e.g. when Orange
  hadn't been in touch for its idle timeout, as after a long sleep);
* **lost connections**: a run that found no machine, or whose connection broke,
  leaves the widget waiting (:attr:`~OWCloudBaseWidget.waits_for_machine`), and
  :meth:`~OWCloudBaseWidget.on_cloud_connected` lets it go on once the machine can be
  reached (again), whether or not the session noticed that it was gone. Whatever ends a
  run without a result calls :meth:`~OWCloudBaseWidget.drop_results` first, so that the
  widget keeps nothing that belongs to other settings than its present ones;
* the anonymous usage statistics (:mod:`~orangecontrib.cloud.client.usage`): which widget
  showed a result, how large the largest table was, and the codes of errors; and the notice
  about them (:mod:`~orangecontrib.cloud.gui.usage_notice`);
* **memory**: a widget whose jobs leave something on the machine says what it uses of it
  (:meth:`~OWCloudBaseWidget.still_used`), and the rest is deleted
  (:mod:`~orangecontrib.cloud.widgets.left_on_machine`).

Writing a Cloud widget::

    class OWCloudSomething(OWCloudBaseWidget):
        name = "Cloud Something"

        def __init__(self):
            super().__init__()
            ...  # own controls, below the Cloud box

        @Inputs.data
        def set_data(self, data):
            self.cancel()  # a new input makes the running job obsolete
            self.data = data
            self.commit()

        def commit(self):
            self.run_cloud_job("something", inputs={"table": self.data.table_id},
                               params={"k": self.k})

        def on_cloud_result(self, result):  # a JobResult, in the GUI thread
            self.Outputs.data.send(...)

        def drop_results(self):  # there is no result for the present settings
            self.Outputs.data.send(None)

        def on_cloud_connected(self):  # a machine is there (again)
            if self.waits_for_machine:
                self.commit()

        def onDeleteWidget(self):  # if overridden, call super()
            ...
            super().onDeleteWidget()

For several calls in one task (e.g. a job and then downloading its result),
use :meth:`OWCloudBaseWidget.run_cloud` with a function that gets a
:class:`~orangecontrib.cloud.widgets.task.CloudTask`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from AnyQt.QtCore import QEvent, QObject, Qt
from AnyQt.QtWidgets import QHBoxLayout, QLabel
from Orange.widgets import gui
from Orange.widgets.utils.concurrent import ConcurrentMixin, ConcurrentWidgetMixin, TaskState
from Orange.widgets.widget import Msg, OWWidget

from orangecontrib.cloud.client.costs import format_price, format_usd
from orangecontrib.cloud.client.errors import (
    CloudCancelled,
    CloudConnectionError,
    CloudError,
    CloudOutOfMemoryError,
)
from orangecontrib.cloud.client.providers.base import (
    ClusterProvider,
    MachineHandle,
    MachineType,
    ProviderError,
)
from orangecontrib.cloud.client.session import CloudSession, SessionState
from orangecontrib.cloud.data.remote_table import CloudRef
from orangecontrib.cloud.gui.machine_size import size_hints
from orangecontrib.cloud.gui.quit_question import install_quit_question
from orangecontrib.cloud.gui.relay import receiver
from orangecontrib.cloud.gui.settings_dialog import show_settings_dialog
from orangecontrib.cloud.gui.stop_machine import can_stop, confirm_stop
from orangecontrib.cloud.gui.usage_notice import usage_notice
from orangecontrib.cloud.protocol.jobs import JobResult
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.widgets.left_on_machine import LeftOnMachine
from orangecontrib.cloud.widgets.summaries import show_counted_rows
from orangecontrib.cloud.widgets.task import CloudTask, run_again_if_gone

__all__ = ["OWCloudBaseWidget", "computed_with"]

log = logging.getLogger(__name__)

#: Seconds that closing a widget, or quitting Orange, waits for its task to
#: cancel its job on the machine.
CANCEL_WAIT = 3.0

#: How often in a row a widget runs again by itself after its connection broke, while the
#: session kept its own: whatever breaks it each time doesn't go on for ever.
MAX_RETRIES = 3

MACHINE_GONE = "the machine was stopped or can't be reached."

#: Colour of the connection dot, per session state.
STATE_COLORS = {
    SessionState.CONNECTED: "#2e9e44",
    SessionState.STARTING: "#e0a000",
    SessionState.CONNECTING: "#e0a000",
    SessionState.RECONNECTING: "#e0a000",
    SessionState.STOPPING: "#e0a000",
    SessionState.DISCONNECTED: "#9e9e9e",
    SessionState.ERROR: "#d32f2f",
}

STATE_TEXTS = {
    SessionState.STARTING: "Starting the machine…",
    SessionState.CONNECTING: "Connecting…",
    SessionState.RECONNECTING: "Reconnecting…",
    SessionState.STOPPING: "Stopping the machine…",
    SessionState.DISCONNECTED: "Not connected",
    SessionState.ERROR: "Connection error",
}


def machine_label(info: InfoResponse | None, handle: MachineHandle | None) -> str:
    """A short description of the machine, e.g. ``n2-standard-16 (16 CPUs)``."""
    name = (info.machine if info is not None else None) or (handle.name if handle else None)
    if name == "local" or (handle is not None and handle.provider == "local"):
        name = "the local machine"
    name = name or "the cloud machine"
    if info is not None:
        name += f" ({info.cpu_count} CPU{'s' if info.cpu_count != 1 else ''})"
    return name


def computed_with(
    info: InfoResponse | None,
    handle: MachineHandle | None,
    runtime_seconds: float | None = None,
) -> str:
    """The status line: "Computed with Orange 3.x and scikit-learn 1.y on
    <machine> in 3.2 s." (versions on the machine)."""
    packages = info.packages if info is not None else {}
    versions = [
        f"{label} {packages[name]}"
        for name, label in (("orange3", "Orange"), ("scikit-learn", "scikit-learn"))
        if name in packages
    ]
    text = "Computed"
    if versions:
        text += " with " + " and ".join(versions)
    text += " on " + machine_label(info, handle)
    if runtime_seconds is not None:
        text += f" in {_duration(runtime_seconds)}"
    return text + "."


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {seconds} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


class _KeepControlsWide(QObject):
    """Makes room for a widget's controls when they get wider, such as by a longer status
    line. The scroll area that Orange puts around them says how wide it wants to be only
    when it is resized itself, and would cut them off until then."""

    def eventFilter(self, controls: QObject, event: QEvent) -> bool:
        """Something in the control area has another size."""
        if event.type() == QEvent.Type.LayoutRequest:
            area = controls.parentWidget()
            while area is not None and not area.isWindow():
                area.updateGeometry()
                area = area.parentWidget()
        return False


@dataclass
class _Outcome:
    """What a finished task hands to the GUI thread."""

    value: Any
    callback: Callable[[Any], None]
    info: InfoResponse | None
    handle: MachineHandle | None
    job_results: list[JobResult] = field(default_factory=list)
    counted: list[tuple[CloudRef, int]] = field(default_factory=list)
    most_rows: int | None = None  #: of the largest table, for the usage statistics

    @property
    def runtime_seconds(self) -> float | None:
        times = [r.runtime_seconds for r in self.job_results if r.runtime_seconds is not None]
        return sum(times) if times else None


class OWCloudBaseWidget(OWWidget, ConcurrentWidgetMixin, openclass=True):
    """Base class of the Cloud widgets (see the module's documentation)."""

    class Error(OWWidget.Error):
        not_connected = Msg("Not connected to a cloud machine. Open Cloud settings… to start one.")
        connection_lost = Msg("Lost the connection to the cloud machine: {}")
        cloud_error = Msg("{}")
        out_of_memory = Msg(
            "The cloud machine ran out of memory. Use a machine with more memory "
            "(Cloud settings…) or less data.\n{}"
        )
        #: The job was cancelled on the machine, not by the widget.
        job_cancelled = Msg("{} Run it again.")

    def __init__(self):
        super().__init__()  # also of Orange's mixins that a widget has besides this class
        ConcurrentWidgetMixin.__init__(self)
        #: The shared session (tests may put their own in ``CloudSession._instance``).
        self.session: CloudSession = CloudSession.instance()
        #: The status line's text after the last successful run.
        self.cloud_status = ""
        #: USD the last run's jobs cost (``None``: unknown or nothing ran).
        self.cloud_cost: float | None = None
        #: Details (the machine's traceback) of the last error message.
        self.cloud_error_details: str | None = None
        #: The tasks started, including cancelled ones that are still ending.
        self._task_futures: list[concurrent.futures.Future] = []
        #: Whether the last run found no machine or lost its connection, so that the
        #: widget goes on when the machine is there. :meth:`cancel` ends the waiting.
        self.waits_for_machine = False
        #: Runs in a row that the widget started by itself, and whether it starts one now.
        self._n_retries, self._goes_on = 0, False
        #: Whether the last run was one that only the user starts (``once``).
        self._once = False
        #: Jobs that may still run on the machine, because the connection broke.
        self._lost_jobs: list[str] = []
        #: What the widget's jobs left on machines.
        self._left = LeftOnMachine()
        self._init_cloud_box()
        self._keep_controls_wide = _KeepControlsWide(self)
        self.controlArea.installEventFilter(self._keep_controls_wide)
        self._connect_session()
        self._update_connection_indicator()
        install_quit_question(self.session)
        self.session.usage.widget_opened()
        usage_notice(self.session).widget_opened(self)

    # ------------------------------------------------------------------
    # GUI

    def _init_cloud_box(self) -> None:
        self.cloud_box = box = gui.vBox(self.controlArea, "Cloud")
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.connection_dot = QLabel()
        self.connection_dot.setTextFormat(Qt.TextFormat.RichText)
        self.connection_label = QLabel()
        row.addWidget(self.connection_dot)
        row.addWidget(self.connection_label, 1)
        box.layout().addLayout(row)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        self.settings_button = gui.button(
            None, self, "Cloud settings…", callback=self.open_cloud_settings, autoDefault=False
        )
        self.stop_button = gui.button(
            None, self, "Stop machine", callback=self.stop_cloud_machine, autoDefault=False
        )
        self.stop_button.setToolTip("Stop and delete the machine, as Stop in Cloud settings does")
        buttons.addWidget(self.settings_button)
        buttons.addWidget(self.stop_button)
        box.layout().addLayout(buttons)
        # No word wrap: wrapped labels don't resize fixed-size widgets well.
        self.cloud_status_label = QLabel()
        self.cloud_status_label.setVisible(False)
        box.layout().addWidget(self.cloud_status_label)

    def open_cloud_settings(self) -> None:
        """Open the Cloud settings dialog."""
        self.settings_dialog = show_settings_dialog(self, session=self.session)

    def stop_cloud_machine(self) -> None:
        """Stop the machine after the user confirms, as Stop in Cloud settings
        does (on the session's background thread)."""
        if not can_stop(self.session) or not confirm_stop(self, self.session):
            return
        future = self.session.stop_machine()
        future.add_done_callback(receiver(self, OWCloudBaseWidget._on_stopped))
        self._update_connection_indicator()

    def _on_stopped(self, future: concurrent.futures.Future) -> None:
        exc = None if future.cancelled() else future.exception()
        if exc is not None:
            self._show_error(self.Error.cloud_error, f"Couldn't stop the machine: {exc}")

    def _connect_session(self) -> None:
        s = self.session
        s.statusChanged.connect(self._update_connection_indicator)
        s.messageChanged.connect(self._update_connection_indicator)
        s.infoChanged.connect(self._on_machine_answered)
        s.connected.connect(self._on_session_connected)
        s.disconnected.connect(self._on_session_disconnected)

    def _disconnect_session(self) -> None:
        s = self.session
        for signal, slot in (
            (s.statusChanged, self._update_connection_indicator),
            (s.messageChanged, self._update_connection_indicator),
            (s.infoChanged, self._on_machine_answered),
            (s.connected, self._on_session_connected),
            (s.disconnected, self._on_session_disconnected),
        ):
            with contextlib.suppress(TypeError, RuntimeError):
                signal.disconnect(slot)

    def _update_connection_indicator(self, *_: Any) -> None:
        s = self.session
        state = s.state
        color = STATE_COLORS.get(state, "#9e9e9e")
        self.connection_dot.setText(f'<span style="color:{color}; font-size:14px">●</span>')
        if s.is_connected and state is SessionState.CONNECTED:
            text = "Connected to " + machine_label(s.last_info, s.handle)
        else:
            text = STATE_TEXTS.get(state, state.value)
        self.connection_label.setText(text)
        self.connection_label.setToolTip(s.message or text)
        self.connection_dot.setToolTip(s.message or text)
        self.stop_button.setEnabled(can_stop(s))

    def _set_cloud_status(self, text: str) -> None:
        self.cloud_status = text
        self.cloud_status_label.setText(
            text.replace(" on ", "\non ", 1).replace(" Cost ", "\nCost ", 1)
        )
        self.cloud_status_label.setVisible(bool(text))

    # ------------------------------------------------------------------
    # Session events

    def _on_session_connected(self) -> None:
        self.Error.not_connected.clear()
        self._update_connection_indicator()
        self._go_on()

    def _on_session_disconnected(self) -> None:
        self._update_connection_indicator()
        if self.task is not None:
            self.cancel()
            self.on_exception(CloudConnectionError(MACHINE_GONE))

    def _on_machine_answered(self, *_: Any) -> None:
        """The machine answered the session (the first time, or as every few seconds, which
        is also how the session finds out that it can reach it again)."""
        self._update_connection_indicator()
        waits = self.waits_for_machine and self.task is None and self.session.is_connected
        if waits and self._n_retries < MAX_RETRIES:
            self._go_on()

    def _go_on(self) -> None:
        self._goes_on = True
        try:
            self.on_cloud_connected()
        finally:
            self._goes_on = False

    def on_cloud_connected(self) -> None:
        """Called when the session connects to a machine, and when the machine can be
        reached again while the widget waits for it (:attr:`waits_for_machine`). Override
        to run what couldn't run, or was cut off. Only that: not what waits for the user."""

    def drop_results(self) -> None:
        """Called when a run ends without a result: there was no machine, the connection
        broke, or it failed. Override to show and send nothing that an earlier run
        computed, if that may belong to other settings than the present ones."""

    def _end_without_result(self, waits: bool) -> None:
        if not self._once:
            self.drop_results()
            self.waits_for_machine = waits

    def cancel(self) -> None:
        """Stop the running task, and don't wait for a machine any more."""
        self.waits_for_machine = False
        super().cancel()

    # ------------------------------------------------------------------
    # What the jobs leave on the machine

    def still_used(self) -> set[str] | None:
        """The IDs of the tables and objects on the machine that the widget sends, shows or
        needs for its next run. Everything else that its jobs left there is deleted
        (:mod:`~orangecontrib.cloud.widgets.left_on_machine`). Override; ``None``: the
        widget's jobs leave nothing, or something that isn't to be deleted, as a loaded file."""
        return None

    def kept_when_deleted(self) -> set[str]:
        """The IDs of what stays on the machine when the widget is deleted, or its workflow
        closed: what the workflow uses again when it is opened. Override."""
        return set()

    def delete_unused(self) -> None:
        """Delete what the widget doesn't use any more on the machine, in the background,
        unless a run has begun, which does that first. Called at the end of each run; call it
        when the widget stops using something without a run."""
        used = self.still_used()
        if used is not None and self.task is None:
            self._delete_all_but(used)

    def _delete_all_but(self, used: set[str]) -> None:
        handle, left = self.session.handle, self._left
        unused = left.unused(handle.machine_id if handle is not None else None, used)
        if unused:
            self.session.clean_up(lambda client: left.delete(client, unused, quick=True))

    # ------------------------------------------------------------------
    # Running

    def run_cloud_job(
        self,
        kind: str,
        inputs: Mapping[str, str | list[str]] | None = None,
        params: Mapping[str, Any] | None = None,
        objects: Mapping[str, Any] | None = None,
        *,
        on_done: Callable[[JobResult], None] | None = None,
    ) -> bool:
        """Run one job on the machine, off the GUI thread.

        ``inputs`` reference tables and objects on the machine by ID,
        ``params`` are JSON options, ``objects`` are pickled and sent. The
        job's :class:`JobResult` goes to ``on_done`` (default:
        :meth:`on_cloud_result`) in the GUI thread. A running task is
        cancelled first. Returns False (and shows "not connected") when
        there's no machine.
        """
        return self.run_cloud(
            lambda task: task.run_job(kind, inputs, params, objects), on_done=on_done
        )

    def run_cloud(
        self,
        fn: Callable[[CloudTask], Any],
        *,
        on_done: Callable[[Any], None] | None = None,
        once: bool = False,
    ) -> bool:
        """Run ``fn(task)`` (a :class:`CloudTask`) off the GUI thread.

        Its return value goes to ``on_done`` (default: :meth:`on_cloud_result`)
        in the GUI thread; exceptions become the widget's error messages. A
        running task is cancelled first (and its job on the machine).
        Returns False (and shows "not connected") when there's no machine.

        ``fn`` runs a second time if something it used on the machine was gone,
        such as a derived table that was dropped to make room: resolve the
        cloud table in it, not before.

        ``once``: what only the user starts, besides the widget's results, such as
        downloading a model. Without a result, the widget keeps those that it has
        (:meth:`drop_results`) and doesn't wait for the machine.
        """
        self.cancel()
        self._clear_cloud_messages()
        self._set_cloud_status("")
        self.cloud_cost = None
        session = self.session
        self._n_retries = self._n_retries + 1 if self._goes_on else 0
        self._once = once
        if not session.is_connected:
            self._end_without_result(waits=True)
            self.Error.not_connected()
            return False
        client, info, handle = session.client, session.last_info, session.handle
        callback, used = on_done or self.on_cloud_result, self.still_used()

        def work(state: TaskState) -> _Outcome:
            machine_id = handle.machine_id if handle is not None else None
            task = CloudTask(client, state, machine_id, self._lost_jobs, self._left)
            # Once cancelled, its failed calls aren't repeated, so it ends soon.
            with client.giving_up_when(task.is_cancelled):
                task.cancel_lost_jobs()
                if used is not None:  # what a run left that ended just now, too
                    task.free(self._left.unused(machine_id, used))
                value = run_again_if_gone(fn, task)
            return _Outcome(
                value, callback, info, handle, task.job_results, task.counted, task.most_rows
            )

        self.start(work)
        self.end_before_closing(self.task)
        return True

    def end_before_closing(self, state: TaskState) -> None:
        """Closing the widget waits a moment for this task, as for those of
        :meth:`run_cloud`, so that it can cancel its job on the machine."""
        self._task_futures = [f for f in self._task_futures if not f.done()]
        self._task_futures.append(state.future)

    def on_cloud_result(self, result: Any) -> None:
        """The result of :meth:`run_cloud_job` (a :class:`JobResult`) or of
        :meth:`run_cloud`'s function, in the GUI thread. Override."""

    def cloud_provider(self) -> ClusterProvider | None:
        """The current machine's provider, else the one chosen in the Cloud
        settings (``None`` if that one isn't available)."""
        provider = self.session.machine_provider
        if provider is not None:
            return provider
        try:
            return self.session.provider
        except ProviderError:
            return None

    def size_choices(self) -> tuple[str, list[MachineType]]:
        """Where a bigger machine could run and its sizes, for suggesting one:
        the current machine's provider, or if it has no sizes (e.g. this
        computer), the one chosen in the Cloud settings. ``("", [])`` if
        neither has sizes."""
        providers = [self.session.machine_provider]
        try:
            providers.append(self.session.provider)
        except ProviderError as exc:
            log.debug("No provider chosen: %s", exc)
        for provider in providers:
            if provider is not None and provider.machine_sizes:
                return provider.label, list(provider.machine_sizes)
        return "", []

    def cloud_cost_text(self, handle: MachineHandle | None) -> str:
        """The last run's cost for the status line, e.g. "Cost about $0.0012
        at $0.14/h." or "Cost under $0.0001 at $0.15/h." (empty for free or
        unknown costs)."""
        cost = self.cloud_cost
        if not cost:
            return ""
        price = self.session.price_per_hour(handle)
        amount = format_usd(cost)
        amount = amount if amount.startswith("under") else f"about {amount}"
        return f"Cost {amount} at {format_price(price)}."

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        """The status line after a successful run."""
        text = computed_with(info, handle, runtime)
        cost = self.cloud_cost_text(handle)
        return f"{text} {cost}" if cost else text

    # ConcurrentWidgetMixin callbacks (GUI thread)

    def on_done(self, outcome: _Outcome) -> None:
        self._n_retries = 0
        self.cloud_cost = self.session.record_jobs(outcome.handle, outcome.job_results)
        self._set_cloud_status(
            self.cloud_status_text(outcome.info, outcome.handle, outcome.runtime_seconds)
        )
        show_counted_rows(self, outcome.counted)
        outcome.callback(outcome.value)
        self.session.usage.count_result(type(self), outcome.most_rows)
        usage_notice(self.session).result_shown(self)
        self.delete_unused()

    def on_partial_result(self, result: Any) -> None:
        pass

    def on_exception(self, ex: Exception) -> None:
        self._end_without_result(waits=isinstance(ex, CloudConnectionError))
        if isinstance(ex, CloudError):
            self.session.usage.count_error(ex.code)
        if isinstance(ex, CloudOutOfMemoryError):
            self._show_error(self.Error.out_of_memory, ex.message, ex.remote_traceback)
        elif isinstance(ex, CloudCancelled):
            # The widget's own cancelling never gets here, so the machine
            # cancelled the job, e.g. after Orange was silent for too long.
            self._show_error(self.Error.job_cancelled, ex.message)
        elif isinstance(ex, CloudConnectionError):
            goes_on = self.waits_for_machine and self._n_retries < MAX_RETRIES
            again = "The widget goes on" if goes_on else "Run it again"
            self._show_error(
                self.Error.connection_lost, f"{ex.message} {again} when it can be reached."
            )
        elif isinstance(ex, CloudError):
            self._show_error(self.Error.cloud_error, ex.message, ex.remote_traceback)
        else:
            self._show_error(self.Error.cloud_error, str(ex) or type(ex).__name__, exc=ex)
        if not isinstance(ex, CloudConnectionError):
            self.delete_unused()

    def _show_error(
        self,
        message: Msg,
        text: str,
        remote_traceback: str | None = None,
        exc: BaseException | None = None,
    ) -> None:
        self._clear_cloud_messages()
        message(text, exc_info=exc)
        if remote_traceback:
            # Shown under "Show details" in the widget's message bar.
            message.tb = "Traceback on the cloud machine:\n" + remote_traceback
            self.update_message_state()
        self.cloud_error_details = message.tb
        log.error("%s: %s%s", self.name, text, f"\n{message.tb}" if message.tb else "")

    def _clear_cloud_messages(self) -> None:
        for message in (
            self.Error.not_connected,
            self.Error.connection_lost,
            self.Error.cloud_error,
            self.Error.out_of_memory,
            self.Error.job_cancelled,
        ):
            message.clear()
        self.cloud_error_details = None

    # ------------------------------------------------------------------

    def onDeleteWidget(self) -> None:
        self._stop_tasks()
        if self.still_used() is not None:
            self._delete_all_but(self.kept_when_deleted())
        self._disconnect_session()
        size_hints().set(self, None)  # what its data needed
        super().onDeleteWidget()

    def _stop_tasks(self) -> None:
        """Cancel the running task and wait, at most :data:`CANCEL_WAIT`
        seconds, until the tasks have cancelled their jobs on the machine."""
        ConcurrentMixin.cancel(self)  # without the widget's "ready" updates
        _, late = concurrent.futures.wait(self._task_futures, timeout=CANCEL_WAIT)
        if late:
            # Each ends once its call to the machine fails, without retries.
            log.warning(
                "%s: the machine didn't confirm the cancel in %s s; it cancels the "
                "job itself once Orange has been silent for its idle timeout.",
                self.name,
                CANCEL_WAIT,
            )
            return
        self.shutdown()  # nothing left to wait for
