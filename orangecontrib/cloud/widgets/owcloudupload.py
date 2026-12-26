"""Cloud Upload: a table from this computer (from File, Datasets, Paint Data,
SQL Table or any other widget) as a cloud table.

The table goes to the machine as a file of its values (:mod:`~orangecontrib.
cloud.protocol.table_file`), the same way as Cloud File's local files, and its
columns through the API. The machine keeps it under a key made of its columns
and values (:mod:`~orangecontrib.cloud.data.local_table`), so the same table is
found there again and not sent twice: also under another name, in another
widget, or when the workflow is opened again while the machine runs.

A table that isn't there is uploaded when it arrives if it is small, or if this
widget uploaded it before (as Cloud File loads its file when a workflow opens).
Otherwise the user clicks Upload. The workflow saves the last table's key and
ID, and no data.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import ClassVar

from AnyQt.QtWidgets import QLabel, QSizePolicy
from Orange.data import Table
from Orange.data.sql.table import SqlTable
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import CloudCancelled, CloudError, CloudNotFoundError
from orangecontrib.cloud.client.providers.base import MachineHandle, StorageMissingError
from orangecontrib.cloud.data.estimate import MemoryEstimate, estimate_table, format_bytes
from orangecontrib.cloud.data.local_table import LocalTable, prepare
from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table, is_placeholder
from orangecontrib.cloud.gui.machine_size import SizeNeed, size_hints
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.protocol.tables import TableFileRequest, TableInfo
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import machine_label
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.uploads import FileTarget, NeedsStorage, OWCloudUploadingWidget

__all__ = ["AUTOMATIC_BYTES", "OWCloudUpload"]

log = logging.getLogger(__name__)

#: Tables up to this size (in memory) are uploaded when they arrive.
AUTOMATIC_BYTES = 100 * 1024**2
#: Rows that Orange's SQL Table widget downloads at most.
SQL_ROWS = 1_000_000
#: Columns named in one message.
COLUMNS_NAMED = 5

#: The parts of the progress bar: finding out what to send, writing the file,
#: uploading it, and loading it on the machine.
PREPARED, WRITTEN, UPLOADED = 0.1, 0.25, 0.7


@dataclass
class _Request:
    """What an upload needs, collected in the GUI thread for the worker."""

    table: Table
    target: FileTarget
    #: The table on this machine that the new one replaces ("": none).
    previous: str
    #: The key of the table that this widget uploaded last.
    uploaded_key: str
    #: The machine's memory (``None``: unknown).
    memory: int | None
    automatic: bool  #: "Upload automatically" is on
    clicked: bool  #: the user clicked Upload
    anyway: bool  #: ... although the table is too big

    def may_upload(self, key: str, estimate: MemoryEstimate) -> bool:
        """Whether to upload a table that isn't on the machine."""
        if self.memory is not None and not estimate.fits(self.memory) and not self.anyway:
            return False
        if self.clicked:
            return True
        small = estimate.table_bytes <= AUTOMATIC_BYTES
        return self.automatic and (small or key == self.uploaded_key)


@dataclass
class _Stopped:
    """The upload didn't begin: the user decides."""

    estimate: MemoryEstimate


@dataclass
class _Uploaded:
    """The table is on the machine."""

    table: RemoteTable
    info: TableInfo
    key: str
    without_formula: list[str]
    as_text: list[str]
    #: Where its file is in the provider's storage (``None``: it went straight
    #: to the machine, or nothing was uploaded).
    uri: str | None = None
    found: bool = False  #: it was on the machine already

    def describe(self) -> list[str]:
        """The info text's lines."""
        info = self.info
        columns = info.n_attributes + info.n_class_vars + info.n_metas
        where = "It was on the machine already" if self.found else "On the machine"
        lines = [
            f"{info.n_rows:,} rows and {columns:,} columns.",
            f"{where}, using {format_bytes(info.memory_bytes)} of memory.",
        ]
        return [*lines, f"Uploaded to {self.uri}."] if self.uri else lines


def _names(names: list[str]) -> str:
    """E.g. "'a', 'b' and 3 more"."""
    named = ", ".join(f"'{name}'" for name in names[:COLUMNS_NAMED])
    more = len(names) - COLUMNS_NAMED
    return f"{named} and {more} more" if more > 0 else named


def _find(client: CloudClient, key: str) -> TableInfo | None:
    """The table on the machine with this key."""
    return next((info for info in client.list_tables() if info.content_key == key), None)


def _in_memory(table: Table) -> Table:
    """In the worker thread: the rows of a table in a database, which come to
    this computer first; other tables as they are."""
    if not isinstance(table, SqlTable):
        return table
    n_rows = len(table)
    if n_rows > SQL_ROWS:
        raise CloudError(
            None,
            f"The database table has {n_rows:,} rows, and Orange downloads at most "
            f"{SQL_ROWS:,}. Export it to a CSV or Parquet file and load that with Cloud File.",
        )
    rows = table.copy()
    rows.download_data()
    return Table(rows)


class OWCloudUpload(OWCloudUploadingWidget):
    """Send a table from this computer to the cloud machine."""

    name = "Cloud Upload"
    description = "Send a table from this computer to the cloud machine, as a cloud table."
    icon = "icons/CloudUpload.svg"
    category = sections.DATA
    priority = 20
    keywords = "cloud upload, send, local, datasets, paint data, sql table"
    want_main_area = False
    resizing_enabled = False

    class Inputs:
        data = Input("Data", Table, doc="Any table on this computer.")

    class Outputs:
        data = Output("Data", Table, doc="The same table on the machine, as a cloud table.")

    class Error(OWCloudUploadingWidget.Error):
        cloud_table = Msg(
            "This is a cloud table already. Connect it to the Cloud widgets directly."
        )
        placeholder = Msg(
            "This table has no values. If it comes from a cloud table, the widget before Cloud "
            "Upload saw only the cloud table's empty placeholder row: use a Cloud widget for "
            "its job, or connect it after Cloud Download."
        )
        no_rows = Msg("The table has no rows.")
        no_storage = Msg("{}")

    class Warning(OWCloudUploadingWidget.Warning):
        too_big = Msg("{}")
        without_formula = Msg(
            "The formulas of these columns couldn't be sent to the machine, only their values: "
            "{}. A model trained on the cloud table doesn't recognize them in the local table, "
            "and the other way round."
        )
        as_text = Msg("These text columns also have other values, which were sent as text: {}.")

    class Information(OWCloudUploadingWidget.Information):
        not_uploaded = Msg("The table isn't on the machine. Click Upload to send it.")

    auto_upload: bool = Setting(True)
    #: The table uploaded last: its key, and its ID on which machine.
    uploaded_key: str = Setting("", schema_only=True)
    table_id: str = Setting("", schema_only=True)
    table_machine_id: str = Setting("", schema_only=True)

    #: The Cloud Upload widgets that exist, which may share a table.
    _widgets: ClassVar[weakref.WeakSet] = weakref.WeakSet()

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        self.estimate: MemoryEstimate | None = None
        #: The output, and what is known of it.
        self.uploaded: _Uploaded | None = None

        box = gui.vBox(self.controlArea, "Table")
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info_label.setMinimumWidth(360)
        box.layout().addWidget(self.info_label)
        box = gui.vBox(self.controlArea, "Upload")
        gui.checkBox(
            box,
            self,
            "auto_upload",
            f"Upload automatically (up to {format_bytes(AUTOMATIC_BYTES)})",
            callback=self._auto_changed,
            tooltip="Larger tables too if this widget uploaded them before. "
            "A table that is on the machine already is never sent again.",
        )
        row = gui.hBox(box)
        self.upload_button = gui.button(
            row, self, "Upload", callback=self._button_clicked, autoDefault=False
        )
        self.add_files_button(row)
        self._widgets.add(self)
        self.update_files_button()
        self._show_state()

    # ------------------------------------------------------------------
    # Input

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.clear()
        self.Warning.clear()
        self.Information.clear()
        self.data, self.estimate = None, None
        if data is None:
            self._clear_output()
        elif is_cloud_table(data):
            self._refuse(self.Error.cloud_table)
        elif isinstance(data, SqlTable):  # counting its rows may take long
            self.data = data
        elif not len(data):
            self._refuse(self.Error.no_rows)
        elif is_placeholder(data):
            self._refuse(self.Error.placeholder)
        else:
            self.data, self.estimate = data, estimate_table(data)
        if self.data is not None:
            self._start()
        self._show_state()

    def _refuse(self, message: Msg) -> None:
        self._clear_output()
        message()

    def _is_on(self, handle: MachineHandle | None) -> bool:
        """Whether the output is on this machine."""
        uploaded = self.uploaded
        return uploaded is not None and (
            handle is None or uploaded.table.ref.machine_id == handle.machine_id
        )

    def on_cloud_connected(self) -> None:
        self.update_files_button()
        waiting = self.data is not None and self.task is None
        if waiting and not self._is_on(self.session.handle):
            self._start()

    def _on_session_disconnected(self) -> None:
        super()._on_session_disconnected()
        self._show_state()

    def _auto_changed(self) -> None:
        if self.auto_upload:
            self.on_cloud_connected()

    # ------------------------------------------------------------------
    # Uploading

    def _button_clicked(self) -> None:
        if self.task is None:
            self.upload()
            return
        self.cancel()
        self._clear_output()
        self.Information.not_uploaded()
        self._show_state()

    def upload(self) -> bool:
        """Upload the table (the Upload button). One that is too big for the
        machine is uploaded after "Upload anyway", and one that is there already
        only if it is gone."""
        if self.data is None:
            return False
        return self._start(clicked=True, anyway=self.upload_button.text() == "Upload anyway")

    def _start(
        self, clicked: bool = False, anyway: bool = False, create_bucket: str | None = None
    ) -> bool:
        """Find the table on the machine, or upload it if :class:`_Request` allows."""
        self.Error.no_storage.clear()
        self.Warning.clear()
        self.Information.clear()
        request = None
        if self.session.is_connected:
            target = self.file_target(create_bucket)
            request = _Request(
                table=self.data,
                target=target,
                previous=self._replaced(target.machine_id),
                uploaded_key=self.uploaded_key,
                memory=self.machine_memory(),
                automatic=self.auto_upload,
                clicked=clicked,
                anyway=anyway,
            )
        started = self.run_cloud(
            lambda task: self._work(task, request),
            on_done=partial(self._on_result, request),
        )
        self._show_state()
        return started

    def _replaced(self, machine_id: str) -> str:
        """The ID of the table that a new one replaces: the last one, unless
        another Cloud Upload has the same table."""
        others = {w.table_id for w in self._widgets if w is not self}
        if self.table_machine_id != machine_id or self.table_id in others:
            return ""
        return self.table_id

    @staticmethod
    def _work(task: CloudTask, request: _Request) -> _Stopped | NeedsStorage | _Uploaded:
        """In the worker thread: find the table on the machine, or upload it."""

        def progress(start: float, end: float) -> Callable[[float], None]:
            def report(share: float) -> None:
                if task.is_cancelled():
                    raise CloudCancelled(ErrorCode.CANCELLED, "The upload was cancelled.")
                task.set_progress(start + (end - start) * share)

            return report

        task.set_status("Looking for the table on the machine")
        local = prepare(_in_memory(request.table), progress(0.0, PREPARED))
        machine_id = request.target.machine_id
        info, uri, found = _find(task.client, local.key), None, True
        if info is None:
            estimate = estimate_table(local.table)
            if not request.may_upload(local.key, estimate):
                return _Stopped(estimate)
            task.send_partial(estimate)
        if request.previous and (info is None or info.id != request.previous):
            _delete(task.client, request.previous)  # first, to make room
        if info is None:
            found = False
            try:
                info, uri = _upload(task, request.target, local, progress)
            except StorageMissingError as exc:
                return NeedsStorage.of(exc)
        domain = task.client.table_domain(info.id)
        table, without_formula = local.cloud_table(info, domain, machine_id)
        return _Uploaded(table, info, local.key, without_formula, local.as_text, uri, found)

    def on_partial_result(self, estimate: MemoryEstimate) -> None:
        """The table isn't on the machine: it is being uploaded."""
        self.estimate = estimate
        self._clear_output()
        self._show_state()

    def _on_result(self, request: _Request, result: _Stopped | NeedsStorage | _Uploaded) -> None:
        self._sent = request.target.sent
        if isinstance(result, _Uploaded):
            self._on_uploaded(request, result)
        elif isinstance(result, _Stopped):
            self.estimate = result.estimate
            self._clear_output()
            if not self.is_too_big(result.estimate):
                self.Information.not_uploaded()
        else:
            again = partial(self._start, request.clicked, request.anyway)
            self.ask_for_storage(result, again, self._no_storage)
        self._show_state()

    def _no_storage(self, where: str) -> None:
        self.Error.no_storage(
            f"Tables from this computer need storage on {where}. Upload again to create it."
        )

    def _on_uploaded(self, request: _Request, result: _Uploaded) -> None:
        self.uploaded_key, self.table_id = result.key, result.info.id
        self.table_machine_id = request.target.machine_id
        if result.without_formula:
            self.Warning.without_formula(_names(result.without_formula))
        if result.as_text:
            self.Warning.as_text(_names(result.as_text))
        before, self.uploaded = self.uploaded, result
        if before is not None and self._same_output(before, result):
            result.table = before.table  # the widgets after this one have it
        else:
            self.Outputs.data.send(result.table)

    @staticmethod
    def _same_output(before: _Uploaded, after: _Uploaded) -> bool:
        """Whether the output is as it was, so nothing has to be computed again."""
        old, new = before.table, after.table
        return (before.key, old.ref) == (after.key, new.ref) and old.attributes == new.attributes

    def _clear_output(self) -> None:
        self.uploaded = None
        self.Outputs.data.send(None)

    def drop_results(self) -> None:
        self._clear_output()

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._show_state()

    def onDeleteWidget(self) -> None:
        self._widgets.discard(self)
        super().onDeleteWidget()

    # ------------------------------------------------------------------
    # Texts

    def _show_state(self) -> None:
        """The info text, the too-big warning and the button."""
        self.Warning.too_big.clear()
        uploaded, estimate = self.uploaded, self.estimate
        lines = ["No data."] if self.data is None else [self.data.name]
        if uploaded is not None and self.task is None:
            lines += uploaded.describe()
        elif self.data is not None and estimate is not None:
            lines.append(estimate.describe_table())
        self.info_label.setText("\n".join(lines))
        running = self.task is not None
        too_big = not running and uploaded is None and self.is_too_big(estimate)
        if too_big:
            self.Warning.too_big(self.too_big_text(estimate, "This table"))
        upload = "Upload anyway" if too_big else "Upload"
        self.upload_button.setText("Cancel" if running else upload)
        self.upload_button.setEnabled(self.data is not None)
        hint = None
        if self.data is not None and estimate is not None:
            name = f"{self.data.name} (Cloud Upload)"
            hint = SizeNeed(estimate.needed_low, estimate.needed_high, estimate.disk_gb, name)
        size_hints().set(self, hint)

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        if runtime is None:
            return ""  # nothing ran on the machine
        return f"Uploaded to {machine_label(info, handle)}."

    def send_report(self) -> None:
        """Report the table and where it is."""
        if self.data is not None:
            self.report_items("Table", [("Data", self.info_label.text())])


def _delete(client: CloudClient, table_id: str) -> None:
    try:
        client.delete_table(table_id)
    except CloudNotFoundError:
        log.info("The replaced table %s was already gone", table_id)


def _upload(
    task: CloudTask,
    target: FileTarget,
    local: LocalTable,
    progress: Callable[[float, float], Callable[[float], None]],
) -> tuple[TableInfo, str | None]:
    """In the worker thread: send the table and load it on the machine. Returns
    it, and its file's URI if that went to the provider's storage."""
    task.set_status("Writing the table to a file")
    sending = progress(WRITTEN, UPLOADED)
    with local.file(progress(PREPARED, WRITTEN)) as path:
        source, uri = target.send(
            task, path, lambda sent, total: sending(sent / total if total else 0.0)
        )
    request = TableFileRequest(
        uri=source.get("uri"),
        upload_id=source.get("upload_id"),
        name=local.table.name,
        content_key=local.key,
    )
    task.set_status("Loading the table on the machine")
    job = task.client.load_table_file(request, local.columns)
    result = task.wait_for_job(job, progress_range=(UPLOADED, 1.0))
    return result.tables["table"], uri


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudUpload).run(Table("iris"))
