"""Cloud Download: a cloud table with all its rows, as an ordinary table on this
computer.

The machine writes the table to a file (:mod:`~orangecontrib.cloud.protocol.
table_file`), which is downloaded and read into an Orange ``Table`` with the
cloud table's own columns. That table has no trace of the cloud one, so any
Orange widget and add-on takes it.

A new table is measured on the machine first. A small one is then downloaded at
once, others when the user clicks Download, and one that is large for this
computer after a question. A table that is here already isn't downloaded again
when the same input arrives once more.
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from AnyQt.QtCore import QTimer
from AnyQt.QtWidgets import QLabel, QSizePolicy
from Orange.data import Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.client.errors import CloudCancelled, CloudError
from orangecontrib.cloud.client.providers.base import MachineHandle
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.data.remote_table import (
    RemoteTable,
    is_cloud_table,
    keep_attributes,
    resolve,
)
from orangecontrib.cloud.gui import downloads
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.local_columns import pickled_notes
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.protocol.pickles import is_light, stable_digest
from orangecontrib.cloud.protocol.table_file import read_table
from orangecontrib.cloud.protocol.tables import TableInfo
from orangecontrib.cloud.widgets.base import CloudTask, OWCloudBaseWidget, machine_label

__all__ = ["OWCloudDownload"]

log = logging.getLogger(__name__)

#: The parts of the progress bar: writing the file on the machine, downloading
#: it, and reading it.
WRITTEN, DOWNLOADED = 0.3, 0.85


@dataclass
class _Measured:
    """The table is larger than what may be downloaded without asking."""

    info: TableInfo


@dataclass
class _Downloaded:
    info: TableInfo
    table: Table


def _described(info: TableInfo) -> str:
    """E.g. "1,000,000 rows and 10 columns: about 80 MB in memory"."""
    columns = info.n_attributes + info.n_class_vars + info.n_metas
    return (
        f"{info.n_rows:,} row{'s' if info.n_rows != 1 else ''} and "
        f"{columns:,} column{'s' if columns != 1 else ''}: "
        f"about {format_bytes(info.memory_bytes)} in memory"
    )


class OWCloudDownload(OWCloudBaseWidget):
    """Bring all rows of a cloud table to this computer."""

    name = "Cloud Download"
    description = "Bring all rows of a cloud table to this computer, for any other widget."
    icon = "icons/CloudDownload.svg"
    priority = 21
    keywords = "cloud download, receive, local, all rows, python script"
    want_main_area = False
    resizing_enabled = False

    class Inputs:
        data = Input("Data", Table, doc="A cloud table.")

    class Outputs:
        data = Output("Data", Table, doc="The same table on this computer, with all its rows.")

    class Error(OWCloudBaseWidget.Error):
        local_data = Msg("This table is on this computer already, so it needs no Cloud Download.")

    class Information(OWCloudBaseWidget.Information):
        not_downloaded = Msg("The table isn't on this computer. Click Download to get it.")

    auto_download: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.data: RemoteTable | None = None
        #: What the machine says of the input (``None``: not known yet).
        self.table_info: TableInfo | None = None
        #: The output, and which input it was made from (:meth:`_input_key`).
        self.downloaded: Table | None = None
        self._downloaded_key = ""

        box = gui.vBox(self.controlArea, "Table")
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info_label.setMinimumWidth(360)
        box.layout().addWidget(self.info_label)
        box = gui.vBox(self.controlArea, "Download")
        gui.checkBox(
            box,
            self,
            "auto_download",
            f"Download automatically (up to {format_bytes(self._automatic_bytes())})",
            callback=self._auto_changed,
        )
        self.download_button = gui.button(
            box, self, "Download", callback=self._button_clicked, autoDefault=False
        )
        self._show_state()

    # ------------------------------------------------------------------
    # Input

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.clear()
        self.Information.clear()
        local = data is not None and not is_cloud_table(data)
        if local:
            self.Error.local_data()
        self.data = None if local else data
        if self.data is None:
            self.table_info = None
            self._send(None)
        elif self.downloaded is None or self._input_key() != self._downloaded_key:
            self.table_info = None
            self._send(None)
            self._start(self._automatic_limit())
        self._show_state()

    def _input_key(self) -> str:
        """Names the input: its values, and its columns with their colours and
        the like."""
        data = self.data
        domain = data.domain
        columns = (domain.attributes, domain.class_vars, domain.metas)
        known = pickled_notes(data.attributes)
        notes = {name: value for name, value in data.attributes.items() if name in known}
        others = [(name, id(value)) for name, value in data.attributes.items() if name not in known]
        return stable_digest((data.key, data.ref.name, columns, notes, others))

    def on_cloud_connected(self) -> None:
        if self.data is not None and self.downloaded is None and self.task is None:
            self._start(self._automatic_limit())

    def _on_session_disconnected(self) -> None:
        super()._on_session_disconnected()
        self._show_state()

    def _auto_changed(self) -> None:
        if self.auto_download:
            self.on_cloud_connected()

    # ------------------------------------------------------------------
    # Downloading

    @staticmethod
    def _automatic_bytes() -> int:
        """Up to how many bytes in memory a table is downloaded by itself."""
        return min(downloads.CONFIRM_DOWNLOAD_BYTES, downloads.large_table_bytes())

    def _automatic_limit(self) -> float:
        return self._automatic_bytes() if self.auto_download else -1

    def confirm_download(self, info: TableInfo) -> bool:
        """Ask before downloading a table that is large for this computer."""
        memory = downloads.computer_memory()
        here = f" of the {format_bytes(memory)} that this computer has" if memory else ""
        text = (
            f"The table has {_described(info)}{here}. Orange's widgets often need several "
            "times the memory of their data, and may become slow or run out of it."
        )
        return downloads.confirm_download(self, "Download table", text)

    def _button_clicked(self) -> None:
        if self.task is None:
            self.download()
            return
        self.cancel()
        if self.downloaded is None:
            self.Information.not_downloaded()
        self._show_state()

    def download(self) -> bool:
        """Download the table (the Download button), also once more. Asks first
        if it's larger than :func:`~.downloads.large_table_bytes`."""
        if self.data is None:
            return False
        limit = downloads.large_table_bytes()
        if self.table_info is not None and self.table_info.memory_bytes > limit:
            if not self.confirm_download(self.table_info):
                return False
            limit = math.inf
        return self._start(limit, clicked=True)

    def _start(self, limit: float, clicked: bool = False) -> bool:
        """Download the table if it has at most ``limit`` bytes in memory;
        else only find out its size."""
        self.Information.clear()
        data, handle = self.data, self.session.handle
        machine_id = handle.machine_id if handle is not None else None
        started = self.run_cloud(
            lambda task: self._work(task, data, machine_id, limit),
            on_done=partial(self._on_result, self._input_key(), clicked),
        )
        self._show_state()
        return started

    @staticmethod
    def _work(
        task: CloudTask, data: RemoteTable, machine_id: str | None, limit: float
    ) -> _Measured | _Downloaded:
        """In the worker thread: measure the table, and download it if it's
        small enough."""
        task.set_status("Looking at the table on the machine")
        table_id = resolve(data, task.client, machine_id, task.wait_for_job)
        info = task.client.table_info(table_id)
        if info.memory_bytes > limit:
            return _Measured(info)
        task.send_partial(info)
        on_machine = task.client.table_domain(table_id, complete=is_light(data.domain))
        domain = _checked_domain(data.domain, on_machine)
        table = _download(task, table_id, domain)
        table.name = data.ref.name
        table.attributes = dict(data.attributes)
        return _Downloaded(info, table)

    def on_partial_result(self, info: TableInfo) -> None:
        """The table's size, before its download."""
        self.table_info = info
        self._show_state()

    def _on_result(self, key: str, clicked: bool, result: _Measured | _Downloaded) -> None:
        self.table_info = result.info
        if isinstance(result, _Downloaded):
            self._downloaded_key = key
            self._send(result.table)
        elif clicked:  # the size wasn't known when the user clicked
            # Not from here: a task can't start while the last one finishes.
            QTimer.singleShot(0, self.download)
        if self.downloaded is None:
            self.Information.not_downloaded()
        self._show_state()

    def _send(self, table: Table | None) -> None:
        self.downloaded = table
        self.Outputs.data.send(table)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._show_state()

    # ------------------------------------------------------------------
    # Texts

    def _show_state(self) -> None:
        """The info text and the button."""
        lines = ["No data."] if self.data is None else [self.data.ref.name]
        if self.table_info is not None:
            lines.append(f"{_described(self.table_info)}.")
        if self.downloaded is not None:
            lines.append("On this computer.")
        self.info_label.setText("\n".join(lines))
        download = "Download" if self.downloaded is None else "Download again"
        self.download_button.setText("Cancel" if self.task is not None else download)
        self.download_button.setEnabled(self.data is not None)

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        if self.downloaded is None and runtime is None:
            return ""
        return f"Downloaded from {machine_label(info, handle)}."

    def send_report(self) -> None:
        """Report the table and where it is."""
        if self.data is not None:
            self.report_items("Table", [("Data", self.info_label.text())])


def _checked_domain(domain: Domain, on_machine: Domain) -> Domain:
    """The input's columns, or the machine's if its values belong to others, or if
    the input's don't have what their formulas learned (Cloud Impute's), so that
    models trained on the downloaded table work on other data."""

    def described(d: Domain) -> list[tuple]:
        parts = (d.attributes, d.class_vars, d.metas)
        return [
            [(type(var), var.name, getattr(var, "values", None)) for var in part] for part in parts
        ]

    if described(domain) == described(on_machine):
        if not is_light(domain):
            return domain
        keep_attributes(on_machine, domain)
        return on_machine
    log.warning("The machine's table has other columns than its input; using the machine's")
    return on_machine


def _download(task: CloudTask, table_id: str, domain: Domain) -> Table:
    """In the worker thread: all rows of a table on the machine."""

    def progress(start: float, end: float) -> Callable[[float], None]:
        def report(share: float) -> None:
            if task.is_cancelled():
                raise CloudCancelled(ErrorCode.CANCELLED, "The download was cancelled.")
            task.set_progress(start + (end - start) * share)

        return report

    client = task.client
    written = task.wait_for_job(client.write_table_file(table_id), progress_range=(0.0, WRITTEN))
    download_id, size = written.values["download_id"], written.values["size_bytes"]
    receiving = progress(WRITTEN, DOWNLOADED)
    with tempfile.TemporaryFile() as file:
        try:
            task.set_status(f"Downloading the table ({format_bytes(size)})")
            client.download_file(download_id, file, lambda n, _: receiving(n / max(size, 1)))
        finally:
            _delete(task, download_id)
        file.seek(0)
        task.set_status("Reading the table")
        return read_table(file, domain, progress(DOWNLOADED, 1.0))


def _delete(task: CloudTask, download_id: str) -> None:
    """Delete the file on the machine, which else deletes it before others."""
    try:
        task.client.delete_download(download_id)
    except CloudError as exc:
        log.info("The downloaded file is still on the machine: %s", exc)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDownload).run()
