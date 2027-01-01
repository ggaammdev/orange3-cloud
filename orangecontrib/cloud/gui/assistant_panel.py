"""The assistant's panel: a conversation in which the user describes what they want to do, and
gets a workflow or an answer.

It shows the messages and what comes back. Who answers is an
:class:`~orangecontrib.cloud.gui.assistant.Assistant`, and Orange's window gets the panel from
:mod:`~orangecontrib.cloud.gui.assistant_dock`. While the conversation is empty, or when the
user asks for them, it shows examples of messages that fit what is on the canvas. Without an
API key it shows only the page to enter one
(:class:`~orangecontrib.cloud.gui.assistant_setup.SetupPage`), which later has the settings.
**?** opens the assistant's page among the help pages of the Cloud widgets.

An error in the panel is shown in the panel
(:func:`~orangecontrib.cloud.gui.assistant_parts.shows_errors`), so it never gets as far as
Orange.
"""

from __future__ import annotations

import functools
import itertools
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from AnyQt.QtCore import QEvent, QSize, Qt, QUrl
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtGui import QKeySequence
from AnyQt.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from orangecontrib.cloud.gui.assistant import Assistant, Choice, Reply, ReplyKind, Turn
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_canvas import Canvas
from orangecontrib.cloud.gui.assistant_examples import HINT, Example, fitting_examples
from orangecontrib.cloud.gui.assistant_parts import (
    ArrowButton,
    ChoiceBar,
    Composer,
    ConversationView,
    EntryKind,
    ExampleButton,
    MessageBox,
    StatusLine,
    TextPage,
    error_text,
    shows_errors,
)
from orangecontrib.cloud.gui.assistant_setup import (
    WHAT_IS_SENT,
    WHAT_IS_SENT_TITLE,
    SetupPage,
)
from orangecontrib.cloud.gui.assistant_style import WidgetPicture, style_sheet

__all__ = ["HELP_PAGE", "AssistantPanel"]

log = logging.getLogger(__name__)

HELP_PAGE = Path(__file__).parents[1] / "widgets" / "help" / "assistant.html"

TITLE = "Describe what you want to do"
INTRODUCTION = (
    "Claude, an AI model by Anthropic, draws the workflow on the canvas, changes the one that is "
    "there, or answers your question."
)
PLACEHOLDER = "What do you want to do?"
PLACEHOLDER_ANSWER = "Your answer"
WAITING = "Claude is working on it…"
GIVEN_BACK = "Your message is in the box again."

_ENTRY_KINDS = {
    ReplyKind.ANSWER: EntryKind.CLAUDE,
    ReplyKind.QUESTION: EntryKind.CLAUDE,
    ReplyKind.ERROR: EntryKind.ERROR,
}


class ExamplesPage(TextPage):
    """What the assistant is for, what is sent, and examples to start from."""

    def __init__(
        self,
        use: Callable[[str], None],
        picture: Callable[[str], WidgetPicture | None],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._use = use
        self._picture = picture
        self.buttons: list[ExampleButton] = []
        self.add_heading(TITLE, 1.4)
        self.add_text(f"{INTRODUCTION} {HINT}")
        self.add_note(f"<b>{WHAT_IS_SENT_TITLE}</b><br>{WHAT_IS_SENT}")
        self.rows.addSpacing(4)
        self.add_heading("Or start from an example")
        self.rows.addStretch(1)

    def show_examples(self, examples: list[Example]) -> None:
        """Show these examples, if they aren't those that show already."""
        if [example.text for example in examples] == [button.text() for button in self.buttons]:
            return
        for button in self.buttons:
            self.rows.removeWidget(button)
            button.deleteLater()
        self.buttons = [
            ExampleButton(e.title, e.text, functools.partial(self._picture, e.widget))
            for e in examples
        ]
        for button in self.buttons:
            button.clicked.connect(functools.partial(self._use, button.text()))
            self.rows.insertWidget(self.rows.count() - 1, button)


class AssistantPanel(QWidget):
    """The conversation with the assistant of one of Orange's windows."""

    def __init__(
        self,
        assistant: Assistant,
        canvas: Canvas,
        account: ClaudeAccount,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.assistant = assistant
        self.canvas = canvas
        self.account = account
        self._settings_open = False
        self._turn: Turn | None = None
        self._is_asked = False
        self._showing_error = False

        self.new_button = QPushButton("New conversation", autoDefault=False)
        self.new_button.clicked.connect(self.new_conversation)
        self.examples_button = QPushButton("Examples", checkable=True, autoDefault=False)
        self.examples_button.setToolTip("Show examples of what you can write")
        self.examples_button.clicked.connect(self._update)
        self.undo_button = ArrowButton(canvas.undo_action)
        self.redo_button = ArrowButton(canvas.redo_action, forward=True)
        self.top_bar = QWidget()
        top = QHBoxLayout(self.top_bar)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.new_button)
        top.addWidget(self.examples_button)
        top.addStretch(1)
        arrows = QHBoxLayout()
        arrows.setSpacing(3)
        arrows.addWidget(self.undo_button)
        arrows.addWidget(self.redo_button)
        top.addLayout(arrows)

        self.examples = ExamplesPage(self.use_example, canvas.picture)
        self.conversation = ConversationView()
        self.setup = SetupPage(account)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.examples)
        self.pages.addWidget(self.conversation)
        self.pages.addWidget(self.setup)

        self.status = StatusLine()
        self.choice = ChoiceBar()
        self.choice.decided.connect(self._on_decided)
        self.box = MessageBox()
        self.box.setPlaceholderText(PLACEHOLDER)
        self.box.textChanged.connect(self._update_send)
        self.box.submitted.connect(self.send)
        self.settings_button = QPushButton("Settings", autoDefault=False, flat=True)
        self.settings_button.setToolTip("Your API key and the Claude model")
        self.settings_button.clicked.connect(self.open_settings)
        self.help_button = QToolButton(text="?", autoRaise=True)  # as in Orange's widgets
        self.help_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.help_button.setAccessibleName("Help")
        self.help_button.setToolTip("Help: what you can write, what it costs and what is sent")
        self.help_button.clicked.connect(self.open_help)
        self.done_button = QPushButton("Done", autoDefault=False)
        self.done_button.setToolTip("Close the settings")
        self.done_button.clicked.connect(self.close_settings)
        self.stop_button = QPushButton("Stop", autoDefault=False)
        self.stop_button.clicked.connect(self.stop)
        self.send_button = QPushButton("Send", autoDefault=False)
        self.send_button.setToolTip("Enter sends, Shift+Enter starts a new line")
        self.send_button.clicked.connect(self.send)
        self.composer = Composer(self.box, self.stop_button, self.send_button)
        bottom = QHBoxLayout()
        bottom.addWidget(self.settings_button)
        bottom.addWidget(self.help_button)
        bottom.addStretch(1)
        bottom.addWidget(self.done_button)
        for button, look in (
            (self.new_button, "plain"),
            (self.examples_button, "plain"),
            (self.undo_button, "plain"),
            (self.redo_button, "plain"),
            (self.settings_button, "quiet"),
            (self.help_button, "round"),
            (self.stop_button, "plain"),
            (self.send_button, "main"),
            (self.done_button, "main"),
        ):
            button.setProperty("look", look)
        self._take_colors()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        layout.addWidget(self.top_bar)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.choice)
        layout.addWidget(self.composer)
        layout.addLayout(bottom)
        canvas.changed.connect(self._update)
        account.changed.connect(self._update)
        account.accepted.connect(self._on_accepted)
        self._update()

    def sizeHint(self) -> QSize:
        """The width that it gets when it opens for the first time."""
        return QSize(320, 560)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self._take_colors()

    def _take_colors(self) -> None:
        """Take the colors of the theme."""
        style = style_sheet(self.palette())
        if style != self.styleSheet():
            self.setStyleSheet(style)

    def event(self, event: QEvent) -> bool:
        """While the user is in the panel, these keys are for its text. Orange's canvas has
        them too, and would remove, copy or select widgets."""
        if event.type() == QEvent.Type.ShortcutOverride and (
            event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
            or event.matches(QKeySequence.StandardKey.Copy)
            or event.matches(QKeySequence.StandardKey.SelectAll)
        ):
            event.accept()
            return True
        return super().event(event)

    # ------------------------------------------------------------------
    # What shows

    @property
    def is_waiting(self) -> bool:
        """Whether an answer is on its way."""
        return self._turn is not None

    @Slot()
    @shows_errors
    def _update(self) -> None:
        """Show what fits the state of the conversation, the box and the canvas."""
        if not self.account.has_key:
            self._settings_open = True  # until the user closes them
        settings, started = self._settings_open, bool(self.conversation.entries)
        self.top_bar.setVisible(not settings)  # also without messages: for Undo and Redo
        for button in (self.new_button, self.examples_button):
            button.setVisible(started)
        if not started:
            self.examples_button.setChecked(False)
        show_examples = not started or self.examples_button.isChecked()
        if show_examples:
            self.examples.show_examples(fitting_examples(self.canvas.contents()))
            self._order_tabs()
        page = self.examples if show_examples else self.conversation
        self.pages.setCurrentWidget(self.setup if settings else page)
        for widget in (self.composer, self.settings_button):
            widget.setVisible(not settings)
        self.done_button.setVisible(settings and self.account.has_key)
        self.setFocusProxy(self.setup.field if settings else self.box)
        self.status.setVisible(self.is_waiting and not self._is_asked)
        self.choice.setVisible(self._is_asked and not settings)
        self.stop_button.setVisible(self.is_waiting)
        self._update_send()

    @Slot()
    def _update_send(self) -> None:
        self.send_button.setEnabled(bool(self.box.message()) and not self.is_waiting)

    def _order_tabs(self) -> None:
        """The Tab key goes from top to bottom, also through examples that are new."""
        order = (
            self.new_button,
            self.examples_button,
            self.undo_button,
            self.redo_button,
            *self.examples.buttons,
            self.conversation,
            self.choice.no_button,
            self.choice.yes_button,
            self.box,
            self.settings_button,
            self.help_button,
            self.stop_button,
            self.send_button,
            self.done_button,
        )
        for widget, following in itertools.pairwise(order):
            self.setTabOrder(widget, following)

    def _add(self, kind: EntryKind, text: str) -> None:
        """Add to the conversation, and show it in place of the examples."""
        self.conversation.add(kind, text)
        self.examples_button.setChecked(False)
        self._update()

    @shows_errors
    def use_example(self, text: str, *_: Any) -> None:
        """Put an example into the box, for the user to change and send."""
        self.box.put_example(text)
        self.examples_button.setChecked(False)
        self._update()
        self.box.setFocus()

    @Slot()
    @shows_errors
    def open_settings(self) -> None:
        """Show the page with the API key and the model."""
        self._settings_open = True
        self._update()
        self.setup.field.setFocus()

    @Slot()
    @shows_errors
    def close_settings(self) -> None:
        """Go back to the conversation, or to the examples."""
        self._settings_open = False
        self.account.forget_message()
        self._update()
        self.setFocus()

    @Slot()
    @shows_errors
    def open_help(self) -> None:
        """Show the help page where Orange's window shows those of widgets."""
        self.window().show_help(QUrl.fromLocalFile(str(HELP_PAGE)))

    @Slot()
    @shows_errors
    def _on_accepted(self) -> None:
        """There is a new key: who entered it here sees whether it works, and can go on. In
        other windows, nothing is left to do."""
        if self.setup.has_new_key:
            self.setup.has_new_key = False
            self.done_button.setFocus()
        else:
            self._settings_open = False
            self._update()

    # ------------------------------------------------------------------
    # The conversation

    @Slot()
    @shows_errors
    def send(self) -> None:
        """Send what is in the box, unless it is empty or an answer is on its way."""
        message = self.box.message()
        if not message or self.is_waiting:
            return
        self._turn = turn = Turn(message)
        turn.progressed.connect(self.status.setText)
        turn.asked.connect(self._on_asked)
        turn.ended.connect(self._on_ended)
        self.status.setText(WAITING)
        self.box.clear()
        self.box.setPlaceholderText(PLACEHOLDER)
        self._add(EntryKind.USER, message)
        self.box.setFocus()  # Send had it, and is off now
        try:
            self.assistant.send(turn)
        except Exception as exc:  # noqa: BLE001 - shown in place of the answer, and logged
            log.exception("The assistant can't answer")
            turn.fail(error_text(exc))

    @Slot(object)
    @shows_errors
    def _on_asked(self, choice: Choice) -> None:
        """The user has to decide something before the answer: Stop takes the message back."""
        self.choice.put(*choice)
        self._is_asked = True
        self._update()
        # Not while they write: a key would press the button.
        if self.box.hasFocus() and not self.box.message():
            self.choice.no_button.setFocus()

    @Slot(bool)
    @shows_errors
    def _on_decided(self, yes: bool) -> None:
        turn = self._turn
        if self.choice.no_button.hasFocus() or self.choice.yes_button.hasFocus():
            self.box.setFocus()  # the buttons go
        self._is_asked = False
        self._update()
        if turn is not None:
            turn.decide(yes)

    @Slot(object)
    @shows_errors
    def _on_ended(self, reply: Reply) -> None:
        turn, self._turn = self._turn, None
        text = reply.text
        if reply.kind is ReplyKind.ERROR and turn is not None and self.box.give_back(turn.message):
            text = f"{text}\n{GIVEN_BACK}"
        if reply.kind is ReplyKind.QUESTION:
            self.box.setPlaceholderText(PLACEHOLDER_ANSWER)
        if text:
            self._add(_ENTRY_KINDS[reply.kind], text)
        if reply.note:
            self._add(EntryKind.NOTE, reply.note)
        self._update()

    @Slot()
    @shows_errors
    def stop(self) -> None:
        """Don't wait for the answer that is on its way, if there is one."""
        turn, self._turn = self._turn, None
        if turn is None:
            return
        self._is_asked = False
        turn.cancel()
        text = f"Stopped. {GIVEN_BACK}" if self.box.give_back(turn.message) else "Stopped."
        self._add(EntryKind.NOTE, text)
        self.box.setFocus()  # Stop had it, and is gone
        self.assistant.stop()

    @Slot()
    @shows_errors
    def new_conversation(self) -> None:
        """Start again with an empty conversation. What is in the box and on the canvas stays."""
        turn, self._turn = self._turn, None
        self._is_asked = False
        self.conversation.forget()
        self.box.setPlaceholderText(PLACEHOLDER)
        self._update()
        self.box.setFocus()
        if turn is not None:
            turn.cancel()
            self.assistant.stop()
        self.assistant.new_conversation()

    def show_error(self, text: str) -> None:
        """Show an error of the panel itself; an answer may still be on its way."""
        if self._showing_error:  # showing it fails too: it is in the log
            return
        self._showing_error = True
        try:
            self._add(EntryKind.ERROR, text)
            if self._settings_open:  # which cover the conversation
                self.setup.show_error(text)
        finally:
            self._showing_error = False
