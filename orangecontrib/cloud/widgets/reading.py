"""The base of the widgets that load a file on the machine: Cloud File and Cloud Distance File.

The file comes from this computer or from a URL, on the web or in the storage of the machine's
cloud. The workflow saves the path or the URL, never credentials. A relative path is relative to
the workflow's folder, so the example workflows find their data next to them.

A subclass adds the choice of the file with :meth:`~OWCloudReadingWidget.add_source_box`, and
has ``load``, which the Load button calls.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from typing import Any

from AnyQt.QtWidgets import QFileDialog, QGridLayout, QLabel, QLineEdit, QSizePolicy
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.widget import Msg

from orangecontrib.cloud.client.providers.base import MachineHandle
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.widgets.base import computed_with
from orangecontrib.cloud.widgets.file_sources import WEB_SCHEMES, or_list
from orangecontrib.cloud.widgets.uploads import OWCloudUploadingWidget

__all__ = ["OWCloudReadingWidget"]


class OWCloudReadingWidget(OWCloudUploadingWidget, openclass=True):
    """Base class of these widgets (see the module's documentation)."""

    want_main_area = False

    LOCAL, URL = 0, 1

    #: The files that the dialog shows, and what the empty fields show as examples.
    FILE_FILTER = "All files (*)"
    EXAMPLE = WEB_EXAMPLE = ""
    #: What the URL's tooltip adds.
    URL_NOTE = ""

    source: int = Setting(LOCAL, schema_only=True)
    local_path: str = Setting("", schema_only=True)
    url: str = Setting("", schema_only=True)

    class Error(OWCloudUploadingWidget.Error):
        source_error = Msg("{}")

    @abstractmethod
    def load(self) -> bool:
        """Load the chosen file (the Load button)."""

    def add_source_box(self) -> None:
        """Add the choice of the file with its buttons, and the text about it."""
        box = gui.vBox(self.controlArea, "Source")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        box.layout().addLayout(grid)
        buttons = gui.radioButtons(None, self, "source", callback=self.source_changed)
        local = gui.appendRadioButton(buttons, "File on this computer:", addToLayout=False)
        url = gui.appendRadioButton(buttons, "URL:", addToLayout=False)
        self.path_edit = QLineEdit(self.local_path)
        self.path_edit.setPlaceholderText(f"/path/to/{self.EXAMPLE}")
        self.path_edit.editingFinished.connect(self._path_edited)
        self.browse_button = gui.button(
            None, self, "…", callback=self.browse_file, autoDefault=False, width=30
        )
        self.url_edit = QLineEdit(self.url)
        self.url_edit.editingFinished.connect(self._url_edited)
        grid.addWidget(local, 0, 0)
        grid.addWidget(self.path_edit, 0, 1)
        grid.addWidget(self.browse_button, 0, 2)
        grid.addWidget(url, 1, 0)
        grid.addWidget(self.url_edit, 1, 1, 1, 2)
        row = gui.hBox(box)
        self.load_button = gui.button(row, self, "Load", callback=self.load, autoDefault=False)
        self.add_files_button(row)

        box = gui.vBox(self.controlArea, "Info")
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info_label.setMinimumWidth(360)
        box.layout().addWidget(self.info_label)

    def browse_file(self) -> None:
        """Choose a file on this computer."""
        start = os.path.dirname(self.local_file()) if self.local_path else os.path.expanduser("~")
        path, _ = QFileDialog.getOpenFileName(self, "Open a file", start, self.FILE_FILTER)
        if path:
            self.set_local_path(path)

    def set_local_path(self, path: str) -> None:
        """Use the file at ``path`` on this computer (as the dialog does)."""
        self.path_edit.setText(path)
        self.local_path = path
        self.source = self.LOCAL
        self.source_changed()

    def set_url(self, url: str) -> None:
        """Use the file at ``url`` (as typing it does)."""
        self.url_edit.setText(url)
        self.url = url
        self.source = self.URL
        self.source_changed()

    def _path_edited(self) -> None:
        if self.path_edit.text().strip() != self.local_path:
            self.local_path = self.path_edit.text().strip()
            self.source = self.LOCAL
            self.source_changed()

    def _url_edited(self) -> None:
        if self.url_edit.text().strip() != self.url:
            self.url = self.url_edit.text().strip()
            self.source = self.URL
            self.source_changed()

    def source_changed(self) -> None:
        """The user chose another file. Extend to show what is known of it."""
        self.cancel()

    def folder_changed(self) -> None:
        """The workflow is in another folder now, and so is its file. Override."""

    @property
    def location(self) -> str:
        """The chosen file: a local path or a URL ("" if none)."""
        return (self.local_path if self.source == self.LOCAL else self.url).strip()

    def local_file(self) -> str:
        """The local file's path; a relative path is relative to the workflow's
        folder (the current folder if the workflow isn't saved)."""
        path = os.path.expanduser(self.local_path.strip())
        basedir = self.workflowEnv().get("basedir")
        if path and not os.path.isabs(path) and basedir:
            path = os.path.join(basedir, path)
        return path

    def workflowEnvChanged(self, key: str, value: Any, oldvalue: Any) -> None:
        super().workflowEnvChanged(key, value, oldvalue)
        if key == "basedir" and self.source == self.LOCAL and not os.path.isabs(self.local_path):
            self.folder_changed()

    def url_schemes(self) -> tuple[str, ...]:
        """The URL schemes the machine loads: the web's and those of its
        provider's storage (e.g. ``gs://``)."""
        provider = self.cloud_provider()
        return WEB_SCHEMES + (provider.storage_schemes if provider is not None else ())

    def no_storage(self, where: str) -> None:
        """The user doesn't want storage in the cloud (with the provider's name)."""
        self.Error.source_error(
            f"Files from this computer need storage on {where}. Load again to "
            f"create it, or use a URL that starts with {or_list(list(self.url_schemes()))}."
        )

    def update_provider_texts(self) -> None:
        """The texts that name the provider's storage, and the "Uploaded
        files…" button if the provider keeps them."""
        self.update_files_button()
        schemes, provider = self.url_schemes(), self.cloud_provider()
        stored = provider.storage_examples() if provider is not None else []
        examples = [self.WEB_EXAMPLE, *(text.replace("data.csv", self.EXAMPLE) for text in stored)]
        self.url_edit.setPlaceholderText(" or ".join(examples))
        self.url_edit.setToolTip(f"A URL that starts with {or_list(list(schemes))}.{self.URL_NOTE}")

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        return computed_with(info, handle, runtime).replace("Computed", "Loaded", 1)
