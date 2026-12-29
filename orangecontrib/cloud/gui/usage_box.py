"""The box "Usage statistics" of Cloud settings: whether anonymous usage statistics are sent
(:mod:`~orangecontrib.cloud.client.usage`), the privacy page, and "What is sent…", which
shows the messages themselves."""

from __future__ import annotations

import html
import json

from AnyQt.QtCore import Qt
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtGui import QShowEvent
from AnyQt.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from orangecontrib.cloud.client.session import CloudSession
from orangecontrib.cloud.client.usage import UsageStatistics
from orangecontrib.cloud.gui.usage_notice import PRIVACY_URL, usage_notice
from orangecontrib.cloud.settings import UsageSettings

__all__ = ["MessagesDialog", "UsageBox"]


class UsageBox(QGroupBox):
    """Turns the usage statistics on and off, and shows what is sent."""

    def __init__(self, session: CloudSession, parent: QWidget | None = None):
        super().__init__("Usage statistics", parent)
        self.session = session
        self.messages_dialog: MessagesDialog | None = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.checkbox = QCheckBox("Send anonymous usage statistics")
        self.checkbox.clicked.connect(self._turn)
        self.messages_button = QPushButton("What is sent…")
        self.messages_button.clicked.connect(self.show_messages)
        row.addWidget(self.checkbox)
        row.addStretch(1)
        row.addWidget(self.messages_button)
        layout.addLayout(row)
        text = (
            "They tell the developer how many people use the add-on, and which widgets. "
            f'No names, no data, no account details. <a href="{PRIVACY_URL}">Privacy page</a>'
        )
        why = session.usage.never_sends()
        if why is not None:
            text += f"<br>Nothing is sent now: {why}."
        self.label = QLabel(text, wordWrap=True, openExternalLinks=True)
        layout.addWidget(self.label)
        usage_notice(session).turned.connect(self._show_choice)
        self._show_choice()

    @Slot(bool)
    def _turn(self, on: bool) -> None:
        usage_notice(self.session).turn(on)

    @Slot()
    def _show_choice(self) -> None:
        self.checkbox.setChecked(UsageSettings.load().statistics)
        if self.messages_dialog is not None and self.messages_dialog.isVisible():
            self.messages_dialog.refresh()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._show_choice()  # another Orange may have changed it

    @Slot()
    def show_messages(self) -> None:
        """Show the messages in a window of their own."""
        if self.messages_dialog is None:
            self.messages_dialog = MessagesDialog(self.session.usage, self)
        self.messages_dialog.refresh()
        self.messages_dialog.show()
        self.messages_dialog.raise_()
        self.messages_dialog.activateWindow()


class MessagesDialog(QDialog):
    """The messages of the usage statistics, exactly as they are or would be sent."""

    def __init__(self, usage: UsageStatistics, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("What is sent")
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self._usage = usage
        layout = QVBoxLayout(self)
        self.label = QLabel(wordWrap=True)
        layout.addWidget(self.label)
        self.view = QTextBrowser()
        layout.addWidget(self.view, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        self.resize(520, 600)

    def refresh(self) -> None:
        """Show the messages as they are now."""
        self.label.setText(self._introduction())
        messages = self._usage.messages()
        day = "already sent today" if messages.day_sent else "not sent yet today"
        parts = [
            (f"On each day with a Cloud widget ({day})", messages.day),
            ("When Orange quits (this session so far)", messages.summary),
        ]
        parts += [("From an earlier session, not sent yet", m) for m in messages.waiting]
        self.view.setHtml(
            "".join(
                f"<h4>{title}</h4><pre>{html.escape(json.dumps(message, indent=2))}</pre>"
                for title, message in parts
            )
        )

    def _introduction(self) -> str:
        settings, why = UsageSettings.load(), self._usage.never_sends()
        to = f"to the developer's collector, {self._usage.collector}."
        if why is not None:
            return f"Nothing is sent now: {why}. These messages would go {to}"
        if not settings.statistics:
            return f"The statistics are turned off. Otherwise, these messages would go {to}"
        if not settings.notice_shown:
            return (
                "Nothing was sent yet. Orange first shows a notice, after a Cloud widget's first "
                f"result. Then these messages go {to}"
            )
        return f"These messages, and nothing else, go {to}"
