"""What the widgets that send data from this computer share (Cloud File, Cloud Distance File
and Cloud Upload): the file's way to the machine, and its storage in the user's
cloud account. The widgets that save files (:mod:`.saving`) use the same storage.

A local machine gets a file directly. On a cloud it goes to the provider's
storage, e.g. the project's bucket, which is created after the user agrees
(:class:`NeedsStorage`). It stays there for later sessions until the user
deletes it ("Uploaded files…").
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from AnyQt.QtCore import Qt, QTimer
from AnyQt.QtWidgets import QMessageBox, QPushButton, QWidget
from Orange.widgets import gui

from orangecontrib.cloud.client.providers.base import (
    ClusterProvider,
    MachineHandle,
    StorageMissingError,
)
from orangecontrib.cloud.data.estimate import MemoryEstimate, format_bytes
from orangecontrib.cloud.gui.uploaded_files import UploadedFilesDialog
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.file_sources import file_source
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["FileTarget", "NeedsStorage", "OWCloudUploadingWidget"]


@dataclass
class NeedsStorage:
    """An upload stopped before it began: the provider's storage must be
    created first (after the user agrees)."""

    bucket: str
    message: str

    @classmethod
    def of(cls, error: StorageMissingError) -> NeedsStorage:
        """From the provider's error."""
        return cls(error.bucket, str(error))


@dataclass
class FileTarget:
    """Where files from this computer go, collected in the GUI thread for the
    worker."""

    machine_id: str
    #: The machine's provider (files go to its storage if it has one).
    provider: ClusterProvider | None
    handle: MachineHandle | None
    #: The storage that the user agreed to create.
    create_bucket: str | None = None
    #: (key, upload ID) of the last file sent straight to the machine, to load
    #: it again without sending it.
    sent: tuple[tuple, str] | None = None

    def send(
        self,
        task: CloudTask,
        path: str | os.PathLike,
        on_progress: Callable[[int, int | None], None],
    ) -> tuple[dict[str, Any], str | None]:
        """In the worker thread: put a local file where the machine reads it.
        Returns the source to name in the request that loads it, and the file's
        URI (e.g. ``gs://…``) if it went to the provider's storage."""
        provider = self.provider
        if provider is not None and provider.stores_uploads:
            task.set_status(f"Uploading the file to {provider.label} storage")
            uri = provider.stage_file(
                self.handle,
                path,
                on_progress=on_progress,
                create_bucket=self.create_bucket,
                on_status=task.set_status,
            )
            if uri is not None:
                return file_source(provider, uri, self.handle), uri
        stat = os.stat(path)
        key = (self.machine_id, os.path.abspath(path), stat.st_size, stat.st_mtime_ns)
        if self.sent is None or self.sent[0] != key:
            task.set_status("Uploading the file to the machine")
            self.sent = (key, task.client.upload(path, on_progress=on_progress).id)
        return {"upload_id": self.sent[1]}, None


class OWCloudUploadingWidget(OWCloudBaseWidget, openclass=True):
    """Base class of the widgets that send data from this computer."""

    #: What the question before the storage is created says about its files.
    storage_question = (
        "The files you load from this computer are kept there for later sessions, until you "
        "delete them (Uploaded files…). Storage costs a little per GB and month."
    )

    def __init__(self):
        super().__init__()
        #: The last file sent straight to the machine (:attr:`FileTarget.sent`).
        self._sent: tuple[tuple, str] | None = None

    def file_target(self, create_bucket: str | None = None) -> FileTarget:
        """Where files go now (while connected)."""
        session = self.session
        return FileTarget(
            session.handle.machine_id,
            session.machine_provider,
            session.handle,
            create_bucket,
            self._sent,
        )

    # ------------------------------------------------------------------
    # The machine's memory

    def machine_memory(self) -> int | None:
        """The connected machine's memory (``None`` when not connected)."""
        info = self.session.last_info if self.session.is_connected else None
        return info.memory_total_bytes if info is not None else None

    def is_too_big(self, estimate: MemoryEstimate | None) -> bool:
        """Whether what ``estimate`` is of probably doesn't fit the machine."""
        memory = self.machine_memory()
        return estimate is not None and memory is not None and not estimate.fits(memory)

    def too_big_text(self, estimate: MemoryEstimate, what: str, note: str = "") -> str:
        """The warning that ``what`` ("This file") is too big for the machine,
        with a size that fits."""
        where, sizes = self.size_choices()
        suggested = estimate.suggested_machine_type(sizes)
        if suggested is not None:
            use = (
                f'On {where}, use "{suggested.label}" ({suggested.name}, '
                f"{suggested.memory_gb:g} GB) or larger"
            )
        elif sizes:
            use = f"It's probably too big even for the largest machine on {where}; use less data"
        else:
            use = f"Use a cloud machine with at least {format_bytes(estimate.needed_low)} of memory"
        return (
            f"{what} probably needs {format_bytes(estimate.needed_low)}–"
            f"{format_bytes(estimate.needed_high)} of memory, but the machine has "
            f"{format_bytes(self.machine_memory())}. {use}, with a boot disk of at least "
            f"{estimate.disk_gb} GB (Cloud settings…).{note}"
        )

    # ------------------------------------------------------------------
    # The provider's storage

    def storage_provider(self) -> ClusterProvider | None:
        """The provider that keeps uploaded files, if the machine's (or the
        chosen) provider does."""
        provider = self.cloud_provider()
        return provider if provider is not None and provider.stores_uploads else None

    def confirm_create_bucket(self, message: str) -> bool:
        """Ask the user whether to create the storage (tests replace it)."""
        answer = QMessageBox.question(
            self,
            "Storage for uploaded files",
            f"{message}\n\n{self.storage_question}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return answer == QMessageBox.StandardButton.Yes

    def ask_for_storage(
        self, needs: NeedsStorage, again: Callable[[str], Any], refused: Callable[[str], Any]
    ) -> None:
        """Ask whether to create the storage. Then ``again(bucket)``, or
        ``refused(where)`` with the provider's name."""
        if self.confirm_create_bucket(needs.message):
            # Not from here: a task can't start while the last one finishes.
            QTimer.singleShot(0, lambda: again(needs.bucket))
        else:
            refused(provider.label if (provider := self.cloud_provider()) else "the cloud")

    def add_files_button(self, box: QWidget | None) -> None:
        """The "Uploaded files…" button (:meth:`update_files_button`)."""
        self.files_button: QPushButton = gui.button(
            box, self, "Uploaded files…", callback=self.show_uploaded_files, autoDefault=False
        )

    def update_files_button(self) -> None:
        """Show the button if the provider keeps uploaded files."""
        storage = self.storage_provider()
        self.files_button.setVisible(storage is not None)
        if storage is not None:
            self.files_button.setToolTip(
                f"The files uploaded from this computer to {storage.label} storage, "
                "where you can delete them."
            )

    def show_uploaded_files(self) -> UploadedFilesDialog | None:
        """Open the list of uploaded files, where they can be deleted."""
        provider = self.storage_provider()
        if provider is None:
            return None
        dialog = UploadedFilesDialog(provider, self.session.handle, self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()
        return dialog
