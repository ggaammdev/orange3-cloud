"""Cloud Save Distance Matrix: the machine writes a distance matrix that it has to a file, in
the add-on's storage, at another place in that cloud's storage, or on this computer.

Its counterpart in Orange is Save Distance Matrix, whose formats it has
(:mod:`~orangecontrib.cloud.protocol.distance_files`). Its base,
:mod:`~orangecontrib.cloud.widgets.saving`, says how it saves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from Orange.data import StringVariable
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input

from orangecontrib.cloud.data.cloud_distances import CloudDistances, reading_matrix
from orangecontrib.cloud.protocol.distance_files import (
    DistanceFormat,
    ExportDistancesRequest,
    excel_too_large_message,
    n_excel_items,
)
from orangecontrib.cloud.protocol.jobs import JobInfo
from orangecontrib.cloud.widgets import (
    distances_output,  # noqa: F401 - summary of the input
    sections,
)
from orangecontrib.cloud.widgets.saving import OWCloudSavingWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudSaveDistanceMatrix"]

#: The formats, as Orange names them.
FORMATS = (
    (DistanceFormat.DST, "Distance File (*.dst)"),
    (DistanceFormat.XLSX, "Excel File (*.xlsx)"),
)


def _has_labels(distances: CloudDistances) -> bool:
    """Whether a file gets labels: columns have names, and rows a single text column."""
    metas = distances.table.domain.metas
    n_texts = sum(isinstance(var, StringVariable) for var in metas)
    return distances.axis == "columns" or n_texts == 1


class OWCloudSaveDistanceMatrix(OWCloudSavingWidget):
    """Save distances that stay on the machine as a file."""

    name = "Cloud Save Distance Matrix"
    description = "Save a distance matrix as a file, in cloud storage or on this computer."
    icon = "icons/CloudSaveDistanceMatrix.svg"
    category = sections.UNSUPERVISED
    priority = 3150
    keywords = "cloud save distance matrix, export, write, dst, excel, xlsx"
    THING = "Distances"

    class Inputs:
        distances = Input(
            "Distances", CloudDistances, doc="Distances kept on the machine (Cloud Distances)."
        )

    file_format: int = Setting(0)

    def add_format_controls(self, box: Any) -> None:
        gui.comboBox(
            box, self, "file_format", items=[label for _, label in FORMATS],
            callback=self.format_changed,
        )  # fmt: skip

    @Inputs.distances
    def set_distances(self, distances: CloudDistances | None) -> None:
        """Receive the Distances input."""
        self.take_input(distances)

    def file_type(self) -> tuple[str, str]:
        fmt, label = FORMATS[self.file_format]
        return f".{fmt.value}", label

    def saved_name(self) -> str:
        return self.data.table.ref.name.removesuffix(" distances") + " distances"

    def problem(self) -> str | None:
        distances, (fmt, _) = self.data, FORMATS[self.file_format]
        labels = _has_labels(distances)
        if fmt is DistanceFormat.XLSX and distances.n_items > n_excel_items(labels):
            return excel_too_large_message(distances.n_items, distances.axis, labels)
        return None

    def writer(self) -> Callable[[CloudTask], JobInfo]:
        distances = self.data
        request = ExportDistancesRequest(format=FORMATS[self.file_format][0])

        def write(task: CloudTask) -> JobInfo:
            with reading_matrix():
                return task.client.export_distances(distances.resolve(task.machine_id), request)

        return write


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSaveDistanceMatrix).run()
