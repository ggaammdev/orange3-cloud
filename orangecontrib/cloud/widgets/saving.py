"""The base of the widgets that save what is on the machine as a file: Cloud Save Data and Cloud
Save Distance Matrix. The file goes to the add-on's storage, to another place in that cloud's
storage, or to this computer.

What differs from Orange's widgets that save:

* The machine writes and sends the file (:mod:`.save_targets`), so what is too large for this
  computer can be saved.
* Orange asks before it replaces a file when the user chooses the file, and never
  again. These widgets ask whenever the file at the place isn't the one that they saved
  themselves, also after the workflow was opened again.
* Opening a workflow never saves anything: "Autosave" is off then.

The workflow keeps the file's name, address or path. The links that let the machine
write to storage are made for each save, and only the worker thread has them.

A subclass has the input, which it gives to :meth:`~OWCloudSavingWidget.take_input`, and the
choice of the format (:meth:`~OWCloudSavingWidget.add_format_controls`). It says what the file is
(:meth:`~OWCloudSavingWidget.file_type`), how the thing to save is called
(:meth:`~OWCloudSavingWidget.saved_name`), and starts the job that writes the file
(:meth:`~OWCloudSavingWidget.writer`).
"""

from __future__ import annotations

import math
import os
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from AnyQt.QtCore import Qt, QTimer
from AnyQt.QtWidgets import QFileDialog, QLabel, QLineEdit, QMessageBox, QSizePolicy
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.widget import Msg

from orangecontrib.cloud.client.providers.base import MachineHandle, StoredFile
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.gui import downloads
from orangecontrib.cloud.protocol.jobs import JobInfo
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.widgets.base import machine_label
from orangecontrib.cloud.widgets.save_targets import (
    Destination,
    FileExists,
    Saved,
    SaveRequest,
    Saves,
    TooLarge,
    Written,
    local_file,
    name_problem,
    place_problem,
    save_file,
    with_extension,
)
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.uploads import NeedsStorage, OWCloudUploadingWidget

__all__ = ["OWCloudSavingWidget"]


class OWCloudSavingWidget(OWCloudUploadingWidget, openclass=True):
    """Base class of these widgets (see the module's documentation)."""

    want_main_area = False
    resizing_enabled = False
    #: The title of the box about what is saved.
    THING = "Table"
    storage_question = (
        "The files that you save there, and those that you load from this computer, stay "
        "until you delete them (Uploaded files…). Storage costs a little per GB and month."
    )

    class Error(OWCloudUploadingWidget.Error):
        no_place = Msg("{}")
        not_possible = Msg("{}")
        no_storage = Msg("{}")

    class Warning(OWCloudUploadingWidget.Warning):
        not_replaced = Msg("Not saved: {} is there already. Click Save to replace it.")
        no_storage = Msg("Not saved: the file needs storage on {}. Click Save to create it.")
        lost = Msg("{}")

    class Information(OWCloudUploadingWidget.Information):
        auto_save_off = Msg(
            "Autosave was on in this workflow. Opening a workflow saves nothing, so it is off "
            "now. Turn it on again to save new data."
        )
        too_large = Msg("Not saved: the file has {}. Click Save to bring it to this computer.")
        not_saved = Msg("The file wasn't saved.")

    destination: int = Setting(int(Destination.STORAGE))
    auto_save: bool = Setting(False, schema_only=True)
    #: The file's name in the add-on's storage, its address in the cloud's storage and
    #: its path on this computer.
    file_name: str = Setting("", schema_only=True)
    place: str = Setting("", schema_only=True)
    local_path: str = Setting("", schema_only=True)

    def __init__(self):
        super().__init__()
        #: What the widget saves: its input, if that is on the machine.
        self.data: Any = None
        #: The last save of the input.
        self.saved: Saved | None = None
        self._saves = Saves()
        #: The save that runs, or the last one.
        self._request: SaveRequest | None = None
        #: New data came while there was no machine, with "Autosave" on.
        self._auto_save_waits = False

        box = gui.vBox(self.controlArea, "Save to")
        self.places = gui.radioButtons(box, self, "destination", callback=self.show_state)
        self.storage_button = gui.appendRadioButton(self.places, "The add-on's storage")
        self.name_edit = self._line_edit("", self._name_edited)
        self.place_button = gui.appendRadioButton(self.places, "Another place in the storage")
        self.place_edit = self._line_edit("", self._place_edited)
        gui.appendRadioButton(self.places, "This computer")
        row = gui.hBox(gui.indentedBox(self.places))
        self.path_edit = QLineEdit(readOnly=True, placeholderText="No file chosen")
        row.layout().addWidget(self.path_edit)
        self.path_button = gui.button(
            row, self, "Choose…", callback=self.choose_path, autoDefault=False
        )

        self.add_format_controls(gui.vBox(self.controlArea, "Format"))

        box = gui.vBox(self.controlArea, self.THING)
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.info_label.setMinimumWidth(400)
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.layout().addWidget(self.info_label)
        gui.checkBox(
            box, self, "auto_save", "Autosave when receiving new data",
            callback=self._auto_save_changed,
        )  # fmt: skip
        row = gui.hBox(box)
        self.save_button = gui.button(
            row, self, "Save", callback=self._button_clicked, autoDefault=False
        )
        self.add_files_button(row)

        if self.auto_save:
            self.auto_save = False
            self.Information.auto_save_off()
        self.show_state()

    def _line_edit(self, placeholder: str, callback) -> QLineEdit:
        edit = QLineEdit(placeholderText=placeholder)
        edit.editingFinished.connect(callback)
        gui.indentedBox(self.places).layout().addWidget(edit)
        return edit

    # ------------------------------------------------------------------
    # What a subclass says

    @abstractmethod
    def add_format_controls(self, box: Any) -> None:
        """Add the choice of the format to ``box``; a change calls :meth:`format_changed`."""

    @abstractmethod
    def file_type(self) -> tuple[str, str]:
        """The extension of the chosen format, and its name for a file dialog."""

    @abstractmethod
    def saved_name(self) -> str:
        """What the input is called, which a new file is called too."""

    @abstractmethod
    def writer(self) -> Callable[[CloudTask], JobInfo]:
        """What starts the job that writes the input to a file (in the worker thread)."""

    def problem(self) -> str | None:
        """Why the input can't be saved in the chosen format. Override if there is a reason."""
        return None

    # ------------------------------------------------------------------
    # Input

    def take_input(self, data: Any) -> None:
        """What the widget saves from now on (``None``: nothing)."""
        self.cancel()
        self._clear_messages()
        self.saved, self._auto_save_waits = None, False
        self.data = data
        if self.data is not None and self.auto_save:
            self._auto_save_waits = not self._start(clicked=False)
        self.show_state()

    def _auto_save_changed(self) -> None:
        """Without "Autosave", a save that waits for the machine doesn't start any more."""
        self.Information.auto_save_off.clear()
        if not self.auto_save and (self._auto_save_waits or self.waits_for_machine):
            self._auto_save_waits = self.waits_for_machine = False
            self._clear_messages()
            self.Information.not_saved()
            self.show_state()

    def on_cloud_connected(self) -> None:
        if (self._auto_save_waits or self.waits_for_machine) and self.data is not None:
            self._auto_save_waits = not self._start(clicked=False)
        self.show_state()

    def _on_session_disconnected(self) -> None:
        super()._on_session_disconnected()
        self.show_state()

    def _clear_messages(self) -> None:
        self._clear_cloud_messages()
        self.Error.clear()
        self.Warning.clear()
        self.Information.too_large.clear()
        self.Information.not_saved.clear()

    # ------------------------------------------------------------------
    # The file

    def current_destination(self) -> Destination:
        """Where the file goes: a machine without storage can only save here."""
        if self.storage_provider() is None:
            return Destination.COMPUTER
        return Destination(self.destination)

    def _default_name(self) -> str:
        """What the input is called, as a file's name."""
        name = self.saved_name() if self.data is not None else ""
        name = "".join("-" if c in '/\\:*?"<>|' or ord(c) < 32 else c for c in name)
        return name.strip(" .")[:80] or self.THING.lower()

    def target(self) -> str:
        """The file's name, address or path, with the format's extension ("": none is
        named)."""
        destination = self.current_destination()
        text = (self.file_name or self._default_name(), self.place, self.local_path)[destination]
        if destination is Destination.PLACE and text.endswith("/"):  # a folder
            text += self._default_name()
        return self._with_extension(text) if text else ""

    def _with_extension(self, name: str) -> str:
        return with_extension(name, self.file_type()[0])

    def _name_edited(self) -> None:
        text = self.name_edit.text().strip()
        if text == self.name_edit.property("shown"):
            return
        problem = name_problem(text)
        self.file_name = "" if problem or not text else text
        self._show_problem(problem)

    def _place_edited(self) -> None:
        """Keep the place only if it is one: the workflow must not have a link that
        someone pasted, with its signature."""
        scheme, separator, rest = self.place_edit.text().strip().partition("://")
        text = f"{scheme.lower() if separator else scheme}{separator}{rest}"
        provider = self.storage_provider()
        problem = place_problem(text, provider) if text else None
        folder = problem and text.endswith("/") and not place_problem(f"{text}x", provider)
        self.place = "" if problem and not folder else text
        self._show_problem(None if folder else problem)

    def _show_problem(self, problem: str | None) -> None:
        self.Error.no_place.clear()
        if problem:
            self.Error.no_place(problem)
        else:
            self.show_state()

    def ask_path(self, start: str) -> str:
        """The path that the user chooses in a file dialog, which asks before it takes an
        existing file (tests replace it)."""
        return QFileDialog.getSaveFileName(self, "Save as", start, self.file_type()[1])[0]

    def choose_path(self) -> bool:
        """Choose the file on this computer (the "Choose…" button)."""
        folder = os.path.dirname(self.local_path) or str(Path.home())
        name = os.path.basename(self.local_path) or self._default_name()
        chosen = self.ask_path(os.path.join(folder, self._with_extension(name)))
        if not chosen:
            return False
        self.destination = int(Destination.COMPUTER)
        self.local_path = self._with_extension(chosen)
        there = local_file(self.local_path) if self.local_path == chosen else None
        if there is not None:  # the dialog asked
            self._saves.known[there.uri] = there.version
        self.show_state()
        return True

    def format_changed(self) -> None:
        """The user chose another format: the files get its extension."""
        if self.file_name:
            self.file_name = self._with_extension(self.file_name)
        if self.place and not self.place.endswith("/"):
            self.place = self._with_extension(self.place)
        if self.local_path:
            self.local_path = self._with_extension(self.local_path)
        self.show_state()

    # ------------------------------------------------------------------
    # Saving

    def _button_clicked(self) -> None:
        if self.task is None:
            self.save()
            return
        if self._request is not None and not self._request.finishing.cancel(self.cancel):
            return  # too late: the file is about to be there
        self.Information.not_saved()
        self.show_state()

    def save(self) -> bool:
        """Save the input (the Save button)."""
        if self.data is None:
            return False
        here = self.current_destination() is Destination.COMPUTER
        if here and not self.local_path and not self.choose_path():
            return False
        return self._start(clicked=True)

    def _start(self, clicked: bool) -> bool:
        """Save to the chosen place. Returns False if there is no machine."""
        self._clear_messages()
        target, destination = self.target(), self.current_destination()
        if not self.session.is_connected:
            self.Error.not_connected()
            return False
        if problem := self.problem():
            self.Error.not_possible(problem)
            return True
        if not target:
            self.Error.no_place("Name the place first.")
            return True
        provider = self.storage_provider()
        if destination is Destination.PLACE and (problem := place_problem(target, provider)):
            self.Error.no_place(problem)
            return True
        if destination is Destination.STORAGE:
            self.file_name = target  # later data goes to the same file
        request = SaveRequest(
            data=self.data,
            write=self.writer(),
            destination=destination,
            target=target,
            provider=provider,
            handle=self.session.handle,
            saves=self._saves,
            clicked=clicked,
            max_bytes=downloads.CONFIRM_DOWNLOAD_BYTES,
        )
        return self._run(request)

    def _run(self, request: SaveRequest) -> bool:
        self._request = request
        started = self.run_cloud(
            lambda task: save_file(task, request),
            on_done=partial(self._on_result, request),
            once=request.clicked,
        )
        self.show_state()
        return started

    def _run_again(self, request: SaveRequest) -> None:
        """After a question. Not from the last task's result: a task can't start while
        the last one finishes."""
        QTimer.singleShot(0, lambda: self.data is request.data and self._run(request))

    def _on_result(
        self, request: SaveRequest, result: Saved | FileExists | TooLarge | NeedsStorage
    ) -> None:
        if isinstance(result, Saved):
            self.saved = result
            self._saved_at = datetime.now()
            if result.warnings:
                self.Warning.lost("\n".join(result.warnings))
        elif isinstance(result, FileExists):
            self._on_file_exists(request, result.file)
        elif isinstance(result, TooLarge):
            self._on_too_large(request, result.written)
        else:
            self._on_needs_storage(request, result)
        self.show_state()

    def _on_needs_storage(self, request: SaveRequest, needs: NeedsStorage) -> None:
        if not request.clicked:  # Autosave asks nothing
            provider = self.cloud_provider()
            self.Warning.no_storage(provider.label if provider else "the cloud")
            return
        again = lambda bucket: self._run_again(replace(request, create_bucket=bucket))  # noqa: E731
        self.ask_for_storage(needs, again, self._no_storage)

    def _no_storage(self, where: str) -> None:
        self.Error.no_storage(
            f"The file needs storage on {where}. Save again to create it, or choose another place."
        )

    def confirm_replace(self, file: StoredFile) -> bool:
        """Ask before replacing a file (tests replace it)."""
        when = f", {file.updated[:16].replace('T', ' ')}" if file.updated else ""
        answer = QMessageBox.question(
            self,
            "Replace file",
            f"{file.uri} is there already ({format_bytes(file.size_bytes)}{when}).\n\nReplace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _on_file_exists(self, request: SaveRequest, file: StoredFile) -> None:
        if not request.clicked:
            self.Warning.not_replaced(file.uri)
        elif self.confirm_replace(file):
            self._saves.known[file.uri] = file.version
            self._run_again(request)
        else:
            self.Information.not_saved()

    def confirm_download(self, size: int) -> bool:
        """Ask before a large file comes to this computer (tests replace it)."""
        return downloads.confirm_download(self, self.name, f"The file has {format_bytes(size)}.")

    def _on_too_large(self, request: SaveRequest, written: Written) -> None:
        if request.clicked and self.confirm_download(written.size_bytes):
            self._run_again(replace(request, written=written, max_bytes=math.inf))
            return
        self.Information.too_large(format_bytes(written.size_bytes))
        QTimer.singleShot(0, lambda: self._discard(written))

    def _discard(self, written: Written) -> None:
        """Delete the file that stays on the machine, unless something else runs."""
        if self.task is None and self.session.is_connected:
            self.run_cloud(
                lambda task: task.delete_file(written.download_id),
                on_done=lambda _: None,
                once=True,
            )

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self.show_state()

    def onDeleteWidget(self) -> None:
        self.data = None  # nothing starts anymore
        super().onDeleteWidget()

    # ------------------------------------------------------------------
    # Texts

    def show_state(self) -> None:
        """Show what can be chosen, the info text and the button."""
        self.update_files_button()
        storage = self.storage_provider()
        label = f"{storage.label} storage" if storage is not None else "Cloud storage"
        self.storage_button.setText(f"The add-on's {label}")
        self.place_button.setText(f"Another place in {label}")
        destination = self.current_destination()
        for button, edit, wanted in (
            (self.storage_button, self.name_edit, Destination.STORAGE),
            (self.place_button, self.place_edit, Destination.PLACE),
        ):
            button.setEnabled(storage is not None)
            edit.setEnabled(destination is wanted)
        self.places.buttons[destination].setChecked(True)
        self.path_edit.setEnabled(destination is Destination.COMPUTER)
        self.name_edit.setPlaceholderText(self._with_extension(self._default_name()))
        self.name_edit.setText(self.file_name)
        self.name_edit.setProperty("shown", self.file_name)
        if storage is not None:
            self.place_edit.setPlaceholderText(self._with_extension(storage.storage_examples()[0]))
        self.place_edit.setText(self.place)
        self.path_edit.setText(self.local_path)
        self.path_edit.setToolTip(self.local_path)
        self.info_label.setText(self._describe())
        self.save_button.setText("Cancel" if self.task is not None else "Save")
        self.save_button.setEnabled(self.data is not None)

    def _describe(self) -> str:
        if self.data is None:
            return "No data."
        if self.saved is None:
            return f"{self.saved_name()}\nNot saved yet."
        file = self.saved.file
        size, when = format_bytes(file.size_bytes), f"{self._saved_at:%H:%M}"
        return f"{self.saved_name()}\nSaved to {file.uri} ({size}) at {when}."

    def cloud_status_text(
        self, info: InfoResponse | None, handle: MachineHandle | None, runtime: float | None
    ) -> str:
        return "" if runtime is None else f"Written by {machine_label(info, handle)}."

    def send_report(self) -> None:
        """Report the file."""
        if self.data is not None:
            file = self.saved.file.uri if self.saved is not None else "not saved"
            self.report_items("", [(self.THING, self.saved_name()), ("File", file)])
