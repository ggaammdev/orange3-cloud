"""Cloud Distance File: a distance matrix from a file, on the machine.

It reads the files of Orange's Distance File: Orange's own text files (``.dst``) and Excel
(:mod:`~orangecontrib.cloud.protocol.distance_files`). They come from where Cloud File's come
(:mod:`~orangecontrib.cloud.widgets.reading`), and the machine reads them (a ``load_distances``
job). The first line of a text file on this computer says how large the matrix is, so the widget
compares that with the machine's memory before it uploads the file.

The output is a :class:`~orangecontrib.cloud.data.cloud_distances.CloudDistances`, as that of
Cloud Distances. The table that it names, of what the distances are between, has only the labels
in the file. When the workflow opens again while the same machine runs, the matrix is still
there.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple
from urllib.parse import urlsplit

from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg

from orangecontrib.cloud.client.errors import CloudError, CloudNotFoundError
from orangecontrib.cloud.client.providers.base import StorageMissingError
from orangecontrib.cloud.client.providers.sizes import MachineType
from orangecontrib.cloud.data.cloud_distances import CloudDistances, check_file_memory
from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.distance_files import (
    HEADER_BYTES,
    DistanceFormat,
    DstHeader,
    LoadDistancesRequest,
    parse_header,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.distances_output import OWCloudDistancesOutput, matrix_size
from orangecontrib.cloud.widgets.file_sources import address_problem, file_source, upload_progress
from orangecontrib.cloud.widgets.reading import OWCloudReadingWidget
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.uploads import FileTarget, NeedsStorage

__all__ = ["OWCloudDistanceFile"]

#: The share of the progress bar for uploading the file.
UPLOAD_SHARE = 0.5


def file_type(location: str) -> tuple[str, DistanceFormat]:
    """The name of the file at a path or URL, without its extension, and its format."""
    path = urlsplit(location).path if "://" in location else location.replace("\\", "/")
    name, _, extension = path.rpartition("/")[2].rpartition(".")
    try:
        return name or "distances", DistanceFormat(extension.lower())
    except ValueError:
        raise ValueError(
            "The file must be a Distance File (.dst) or an Excel file (.xlsx)."
        ) from None


def read_header(path: str) -> DstHeader:
    """What the first line of the ``.dst`` file at ``path`` says."""
    with open(path, "rb") as file:
        line = file.readline(HEADER_BYTES).removeprefix(b"\xef\xbb\xbf")
    return parse_header(line.decode("ascii", errors="replace"))


@dataclass
class _LoadRequest:
    """What a load needs, collected in the GUI thread for the worker."""

    location: str
    #: The local file's path (``None``: the location is a URL).
    path: str | None
    name: str
    format: DistanceFormat
    auto_symmetric: bool
    #: The number of items, if the file's first line is known.
    n_items: int | None
    target: FileTarget
    #: The machine sizes to suggest if the matrix doesn't fit.
    sizes: Sequence[MachineType]


class _Loaded(NamedTuple):
    distances: CloudDistances
    #: What the workflow keeps of it (:attr:`OWCloudDistanceFile.loaded`).
    saved: dict[str, Any]


def _distances(task: CloudTask, saved: dict[str, Any], name: str) -> CloudDistances:
    """The matrix and the table on the machine; raises :class:`CloudNotFoundError`."""
    client = task.client
    size = client.object_info(saved["object_id"]).size_bytes
    info, domain = client.table_info(saved["table_id"]), client.table_domain(saved["table_id"])
    columns = saved["axis"] == "columns"
    return CloudDistances(
        object_id=saved["object_id"],
        n_items=saved["items"],
        metric=name,
        axis=saved["axis"],
        table=RemoteTable.from_info(info, domain, task.machine_id),
        labels=tuple(var.name for var in domain.attributes) if columns else None,
        machine_id=task.machine_id,
        size_bytes=size,
    )


def _delete(task: CloudTask, saved: dict[str, Any]) -> None:
    """Delete the matrix that the widget loaded before, and its table (best effort)."""
    task.free([saved["object_id"]])
    with contextlib.suppress(CloudError):
        task.client.delete_table(saved["table_id"])


def _load(task: CloudTask, request: _LoadRequest) -> _Loaded:
    """Have the machine read the file, after uploading it (worker thread)."""
    client, target, low = task.client, request.target, 0.0
    if request.n_items is not None:
        task.set_status("Checking the machine's memory")
        check_file_memory(request.n_items, client.info(), request.sizes)
    if request.path is None:
        source = file_source(target.provider, request.location, target.handle)
    else:
        low = UPLOAD_SHARE
        source, _ = target.send(task, request.path, upload_progress(task, low))
    job = client.load_distances(
        LoadDistancesRequest(
            uri=source.get("uri"),
            upload_id=source.get("upload_id"),
            format=request.format,
            name=request.name,
            auto_symmetric=request.auto_symmetric,
        )
    )
    result = task.wait_for_job(job, progress_range=(low, 1.0))
    values = result.values
    saved = {
        "machine_id": task.machine_id,
        "object_id": result.objects["distances"].id,
        "table_id": result.tables["items"].id,
        "location": request.location,
        "auto_symmetric": request.auto_symmetric,
        **{key: values[key] for key in ("items", "axis", "missing", "notes")},
    }
    return _Loaded(_distances(task, saved, request.name), saved)


class OWCloudDistanceFile(OWCloudDistancesOutput, OWCloudReadingWidget):
    """Load a distance matrix from a file into the memory of the cloud machine."""

    name = "Cloud Distance File"
    description = "Load a distance matrix from a file into the memory of the cloud machine."
    icon = "icons/CloudDistanceFile.svg"
    category = sections.UNSUPERVISED
    priority = 10
    keywords = "cloud distance file, load, read, open, dst, excel, xlsx"
    want_main_area = False

    FILE_FILTER = (
        "All readable files (*.xlsx *.dst);;Excel File (*.xlsx);;Distance File (*.dst);;"
        "All files (*)"
    )
    EXAMPLE = "distances.dst"
    WEB_EXAMPLE = "https://example.com/distances.dst"

    class Warning(OWCloudReadingWidget.Warning):
        missing = Msg("{:,} distances aren't in the file. They are 0 now, as in Orange.")

    class Information(OWCloudReadingWidget.Information):
        notes = Msg("{}")

    auto_symmetric: bool = Setting(True)
    #: The matrix that was loaded last, and from what (see :func:`_load`), for when the workflow
    #: opens again while the same machine runs.
    loaded: dict = Setting({}, schema_only=True)

    def __init__(self):
        super().__init__()
        #: The first line of the chosen file, if it is a text file on this computer.
        self.header: DstHeader | None = None
        self.add_source_box()
        box = gui.vBox(self.controlArea, "Options")
        gui.checkBox(
            box, self, "auto_symmetric", "Treat triangular matrices as symmetric",
            callback=self._option_changed,
            tooltip="If only the distances below or above the diagonal are in the file, copy them "
            "to the other side.",
        )  # fmt: skip
        gui.rubber(self.controlArea)
        self.update_provider_texts()
        self._look_at_file()
        self._auto_load()

    # ------------------------------------------------------------------
    # The file

    def source_changed(self) -> None:
        super().source_changed()
        self._look_at_file()

    def folder_changed(self) -> None:
        self._look_at_file()

    def _look_at_file(self) -> None:
        """Say what is known of the chosen file before it is loaded."""
        self.Error.source_error.clear()
        self.header = None
        if self.location:
            try:
                self._check_file()
            except FileNotFoundError:
                self.Error.source_error(f"File not found: {self.local_file()}")
            except (OSError, ValueError) as exc:
                self.Error.source_error(str(exc))
        self._show_info()

    def _check_file(self) -> None:
        _, fmt = file_type(self.location)
        if self.source == self.URL:
            if problem := address_problem(self.location, self.url_schemes()):
                raise ValueError(problem)
        elif fmt is DistanceFormat.DST:
            self.header = read_header(self.local_file())
        else:
            os.stat(self.local_file())

    def _is_loaded(self) -> bool:
        """Whether the output is what the widget is set to."""
        return self.output is not None and self._is_saved()

    def _is_saved(self) -> bool:
        """Whether the last matrix came from the chosen file, read in the same way."""
        chosen = self.location, self.auto_symmetric
        return (self.loaded.get("location"), self.loaded.get("auto_symmetric")) == chosen

    def still_used(self) -> set[str]:
        """What was loaded last: the workflow uses it again when it is opened, while the same
        machine runs. The next load deletes it."""
        return {self.loaded[key] for key in ("object_id", "table_id") if key in self.loaded}

    def kept_when_deleted(self) -> set[str]:
        return self.still_used()

    def _show_info(self) -> None:
        if self._is_loaded():
            n, axis = self.output.n_items, self.output.axis
            text = f"Distances between {n:,} {axis}: a matrix of {matrix_size(n)} on the machine."
        elif self.task is not None:
            text = "Loading…"
        elif not self.location:
            text = "Choose a file on this computer or type a URL."
        elif self.header is not None:
            n, axis = self.header.n_items, "rows" if self.header.axis else "columns"
            text = f"Distances between {n:,} {axis}, which need {matrix_size(n)} on the machine."
        else:
            text = "The size of the matrix is known when the file is loaded."
        self.info_label.setText(text)
        ready = bool(self.location) and not self.Error.source_error.is_shown()
        self.load_button.setEnabled(ready)

    # ------------------------------------------------------------------
    # Loading

    def _option_changed(self) -> None:
        """Read the file again, if it is loaded."""
        if self.output is not None or self.task is not None:
            self.load()

    def on_cloud_connected(self) -> None:
        self.update_provider_texts()
        self._look_at_file()  # another cloud reads other URLs
        if self.output is None and self.task is None:
            self._auto_load()

    def _auto_load(self) -> None:
        """Load the workflow's file when it opens, or take the matrix that is still there."""
        if self.location and self.session.is_connected:
            self.load(auto=True)

    def load(self, auto: bool = False, create_bucket: str | None = None) -> bool:
        """Load the chosen file on the machine (the Load button). ``create_bucket``: the storage
        bucket that the user agreed to create."""
        self._look_at_file()
        if not self.location or self.Error.source_error.is_shown():
            return False
        if not self.session.is_connected:
            self.Error.not_connected()
            return False
        name, fmt = file_type(self.location)
        request = _LoadRequest(
            location=self.location,
            path=self.local_file() if self.source == self.LOCAL else None,
            name=name,
            format=fmt,
            auto_symmetric=self.auto_symmetric,
            n_items=self.header and self.header.n_items,
            target=self.file_target(create_bucket),
            sizes=self.size_choices()[1],
        )
        here = self.loaded.get("machine_id") == request.target.machine_id
        saved, reuse = self.loaded if here else {}, auto and self._is_saved()
        self.clear_output()
        self.Warning.missing.clear()
        self.Information.notes.clear()
        started = self.run_cloud(
            lambda task: self._work(task, request, saved, reuse),
            on_done=partial(self._on_loaded, request),
        )
        self._show_info()
        return started

    @staticmethod
    def _work(
        task: CloudTask, request: _LoadRequest, saved: dict[str, Any], reuse: bool
    ) -> _Loaded | NeedsStorage:
        """In the worker thread: take the matrix that is on the machine, or load the file. What
        it replaces is deleted first, to free its memory."""
        if saved and reuse:
            with contextlib.suppress(CloudNotFoundError):  # it is gone: load it again
                return _Loaded(_distances(task, saved, request.name), saved)
        if saved:
            _delete(task, saved)
        try:
            return _load(task, request)
        except StorageMissingError as exc:
            return NeedsStorage.of(exc)

    def _on_loaded(self, request: _LoadRequest, result: _Loaded | NeedsStorage) -> None:
        """In the GUI thread: what :meth:`_work` gave."""
        self._sent = request.target.sent
        if isinstance(result, NeedsStorage):
            self.ask_for_storage(result, partial(self.load, False), self.no_storage)
            self._show_info()
            return
        self.loaded = result.saved
        if self.loaded["missing"]:
            self.Warning.missing(self.loaded["missing"])
        if self.loaded["notes"]:
            self.Information.notes("\n".join(self.loaded["notes"]))
        self.send_distances(result.distances)
        self.update_provider_texts()
        self._show_info()

    def drop_results(self) -> None:
        self.output = None
        self.Outputs.distances.send(None)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._show_info()

    def send_report(self) -> None:
        """Report the file."""
        if self.output is None:
            self.report_paragraph("No data was loaded.")
        else:
            self.report_items([("File name", self.output.metric), ("Distances", str(self.output))])


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDistanceFile).run()
