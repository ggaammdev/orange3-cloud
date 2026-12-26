"""Cloud Save Data: the machine writes a cloud table to a file, in the add-on's
storage, at another place in that cloud's storage, or on this computer.

Its counterpart in Orange is Save Data, whose options it has. Its base,
:mod:`~orangecontrib.cloud.widgets.saving`, says what differs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.data.remote_table import LOCAL_DATA, is_cloud_table
from orangecontrib.cloud.protocol.exports import ExportFormat, ExportRequest
from orangecontrib.cloud.protocol.jobs import JobInfo
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.saving import OWCloudSavingWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudSaveData"]

#: The formats, as Orange's Save Data names them.
FORMATS = (
    (ExportFormat.TAB, "Tab-separated values (*.tab)"),
    (ExportFormat.CSV, "Comma-separated values (*.csv)"),
    (ExportFormat.PARQUET, "Parquet (*.parquet)"),
)


class OWCloudSaveData(OWCloudSavingWidget):
    """Save a cloud table as a file, in cloud storage or on this computer."""

    name = "Cloud Save Data"
    description = "Save all rows of a cloud table as a file, in cloud storage or on this computer."
    icon = "icons/CloudSaveData.svg"
    category = sections.DATA
    priority = 3300
    keywords = "cloud save data, export, write, csv, tab, parquet, gzip"

    class Inputs:
        data = Input("Data", Table, doc="A cloud table.")

    class Error(OWCloudSavingWidget.Error):
        local_data = Msg(LOCAL_DATA)

    file_format: int = Setting(0)
    compress: bool = Setting(False)
    add_type_annotations: bool = Setting(True)

    def add_format_controls(self, box: Any) -> None:
        gui.comboBox(
            box, self, "file_format", items=[label for _, label in FORMATS],
            callback=self.format_changed,
        )  # fmt: skip
        gui.checkBox(box, self, "compress", "Compress (.gz)", callback=self.format_changed)
        self.annotations_box = gui.checkBox(
            box, self, "add_type_annotations", "Add type annotations to header",
            callback=self.show_state,
            tooltip="Two more rows below the names, with each column's type and role, from which "
            "Orange and Cloud File read the columns as they are here.",
        )  # fmt: skip

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        local = data is not None and not is_cloud_table(data)
        self.take_input(None if local else data)
        self.Error.local_data(shown=local)

    def export_request(self) -> ExportRequest:
        """The file's format."""
        return ExportRequest(
            format=FORMATS[self.file_format][0],
            gzip=self.compress,
            type_annotations=self.add_type_annotations,
        )

    def file_type(self) -> tuple[str, str]:
        fmt, label = FORMATS[self.file_format]
        return f".{fmt.value}{'.gz' if self.compress else ''}", label

    def saved_name(self) -> str:
        return self.data.ref.name

    def writer(self) -> Callable[[CloudTask], JobInfo]:
        data, export = self.data, self.export_request()
        return lambda task: task.client.export_table(task.resolve(data), export)

    def show_state(self) -> None:
        super().show_state()
        self.annotations_box.setEnabled(FORMATS[self.file_format][0].has_header_rows)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSaveData).run()
