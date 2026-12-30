"""What the assistant's panel is made of: the conversation, the box for the message, the
buttons with the examples, pages of text and the field for the API key. They show what users
and Claude write as it is, never as HTML, and take their colors from Orange's theme."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from enum import Enum
from typing import Any, NamedTuple

from AnyQt.QtCore import QEvent, QRect, QRectF, QSize, Qt
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QResizeEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from AnyQt.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "ChoiceBar",
    "ConversationView",
    "Entry",
    "EntryKind",
    "ExampleButton",
    "MessageBox",
    "SecretField",
    "TextPage",
    "error_color",
    "error_text",
    "shows_errors",
]

log = logging.getLogger(__name__)


def error_text(exc: Exception) -> str:
    """What the user reads about an error that nobody expected."""
    return f"Something went wrong in the assistant: {str(exc) or type(exc).__name__}"


def shows_errors(method: Callable[..., None]) -> Callable[..., None]:
    """For the panel's methods that Qt calls: an error goes to ``show_error``, and is logged."""

    @functools.wraps(method)
    def call(self: Any, *args: Any) -> None:
        try:
            method(self, *args)
        except Exception as exc:  # noqa: BLE001 - shown in the panel
            log.exception("An error in the assistant's panel")
            self.show_error(error_text(exc))

    return call


def _with_alpha(color: QColor, alpha: float) -> QColor:
    """``color``, partly transparent, so that it suits light and dark themes."""
    color = QColor(color)
    color.setAlphaF(alpha)
    return color


def error_color(palette: QPalette) -> QColor:
    """A red for text that is easy to read on the background of ``palette``."""
    is_dark = palette.color(QPalette.ColorRole.Base).lightness() < 128
    return QColor("#ff8a80" if is_dark else "#c62828")


def _color_placeholder(widget: QWidget) -> None:
    """Orange's dark themes don't say how a placeholder looks: it would be black."""
    palette, role = widget.palette(), QPalette.ColorRole.PlaceholderText
    color = _with_alpha(palette.color(QPalette.ColorRole.Text), 0.55)
    if palette.color(role) != color:
        palette.setColor(role, color)
        widget.setPalette(palette)


class EntryKind(Enum):
    """Who or what an entry of the conversation comes from; the value is its heading."""

    USER = "You"
    CLAUDE = "Claude"
    ERROR = "Error"
    #: A remark of the panel itself, without a heading.
    NOTE = ""


class Entry(NamedTuple):
    """One entry of the conversation."""

    kind: EntryKind
    text: str


class ConversationView(QTextEdit):
    """The conversation so far, to read and copy."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.setAccessibleName("Conversation")
        self.setTabChangesFocus(True)
        self.document().setDocumentMargin(8)
        self.entries: list[Entry] = []

    def add(self, kind: EntryKind, text: str) -> None:
        """Add an entry at the end, and show it."""
        self.entries.append(Entry(kind, text))
        self._write(self.entries[-1])
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def forget(self) -> None:
        """Remove all entries."""
        self.entries.clear()
        self.clear()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Keep the end in view if it is, for example when the box below grows."""
        bar = self.verticalScrollBar()
        at_end = bar.value() == bar.maximum()
        super().resizeEvent(event)
        if at_end:
            bar.setValue(bar.maximum())

    def changeEvent(self, event: QEvent) -> None:
        """Draw the entries again in the colors of a new theme."""
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and self.entries:
            position = self.verticalScrollBar().value()
            self.clear()
            for entry in self.entries:
                self._write(entry)
            self.verticalScrollBar().setValue(position)

    def _write(self, entry: Entry) -> None:
        """Append ``entry`` to the document. ``insertText`` takes the text as it is."""
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        first = QTextBlockFormat()
        first.setTopMargin(0 if self.document().isEmpty() else 12)
        heading, body = self._formats(entry.kind)
        if self.document().isEmpty():
            cursor.setBlockFormat(first)
        else:
            cursor.insertBlock(first)
        if entry.kind.value:
            cursor.insertText(entry.kind.value, heading)
            cursor.insertBlock(QTextBlockFormat())
        cursor.insertText(entry.text, body)

    def _formats(self, kind: EntryKind) -> tuple[QTextCharFormat, QTextCharFormat]:
        """How the heading and the text of an entry look."""
        color = self.palette().color(QPalette.ColorRole.Text)
        heading, body = QTextCharFormat(), QTextCharFormat()
        heading.setFontWeight(QFont.Weight.Bold)
        body.setForeground(color)
        if kind is EntryKind.ERROR:
            heading.setForeground(error_color(self.palette()))
        else:
            heading.setForeground(color)
        if kind is EntryKind.NOTE:
            body.setForeground(_with_alpha(color, 0.65))
        return heading, body


class MessageBox(QPlainTextEdit):
    """Where the user writes. Enter sends, and Shift+Enter starts a new line. It grows with
    its text, up to :data:`MAX_LINES`."""

    MIN_LINES, MAX_LINES = 3, 10

    #: The user pressed Enter.
    submitted = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAccessibleName("Message to the assistant")
        self.setTabChangesFocus(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._example = ""
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()
        _color_placeholder(self)

    def message(self) -> str:
        """What the user wrote, without spaces and empty lines around it."""
        return self.toPlainText().strip()

    def put_example(self, text: str) -> None:
        """Write an example into the box, in place of the example before it. What the user
        wrote stays above it, and Undo brings back the text as it was."""
        own = self.toPlainText()
        if self._example and own.endswith(self._example):
            own = own.removesuffix(self._example)
        own = own.rstrip()
        self._example = text
        self._replace(f"{own}\n\n{text}" if own else text)

    def give_back(self, message: str) -> bool:
        """Put a message that wasn't answered back into the box, unless the user has written
        something else; whether it did."""
        if self.message():
            return False
        self._replace(message)
        return True

    def _replace(self, text: str) -> None:
        cursor = self.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)

    def event(self, event: QEvent) -> bool:
        """Leave Undo and Redo to Orange's canvas while there is nothing to undo here, so that
        they also work right after the assistant drew something."""
        if event.type() == QEvent.Type.ShortcutOverride and (
            (event.matches(QKeySequence.StandardKey.Undo) and not self.document().isUndoAvailable())
            or (
                event.matches(QKeySequence.StandardKey.Redo)
                and not self.document().isRedoAvailable()
            )
        ):
            event.ignore()
            return False
        return super().event(event)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            _color_placeholder(self)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        """As tall as the text, whose layout counts in lines, with a scroll bar only when that
        is too tall."""
        lines = round(self.document().size().height())
        policy = Qt.ScrollBarPolicy
        self.setVerticalScrollBarPolicy(
            policy.ScrollBarAsNeeded if lines > self.MAX_LINES else policy.ScrollBarAlwaysOff
        )
        lines = max(self.MIN_LINES, min(self.MAX_LINES, lines))
        # Qt scrolls a last line that has less than the margin below it.
        around = 3 * self.document().documentMargin() + 2 * self.frameWidth()
        self.setFixedHeight(round(lines * self.fontMetrics().lineSpacing() + around))


class ExampleButton(QPushButton):
    """A button as wide as the panel, with a text of several lines. (Qt's own buttons don't
    wrap their text.)"""

    PADDING = 8
    _WRAP = Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop

    def __init__(self, text: str, parent: QWidget | None = None):
        super().__init__(text, parent, autoDefault=False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # with the Tab key, also on macOS
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)  # it draws itself
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        """The height of the text, wrapped to ``width``."""
        room = QRect(0, 0, max(1, width - 2 * self.PADDING), 10_000)
        text = QFontMetrics(self.font()).boundingRect(room, int(self._WRAP), self.text())
        return text.height() + 2 * self.PADDING

    def sizeHint(self) -> QSize:
        """A width at which the text is easy to read."""
        return QSize(280, self.heightForWidth(280))

    def minimumSizeHint(self) -> QSize:
        """Narrow: the text wraps."""
        return QSize(120, self.fontMetrics().height() + 2 * self.PADDING)

    def paintEvent(self, event: QPaintEvent) -> None:
        palette, text = self.palette(), self.palette().color(QPalette.ColorRole.Text)
        active = self.underMouse() or self.hasFocus()
        border = palette.color(QPalette.ColorRole.Highlight) if active else _with_alpha(text, 0.25)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(border, 2 if self.hasFocus() else 1))
        painter.setBrush(palette.color(QPalette.ColorRole.Base))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)
        if self.isDown():
            painter.setBrush(_with_alpha(text, 0.08))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 6, 6)
        painter.setPen(text)
        inside = self.rect().adjusted(self.PADDING, self.PADDING, -self.PADDING, -self.PADDING)
        painter.drawText(inside, int(self._WRAP), self.text())
        painter.end()


class ChoiceBar(QFrame):
    """Something that the user decides, with two buttons. Without a decision, nothing happens."""

    #: Whether the user pressed the button for "yes".
    decided = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, frameShape=QFrame.Shape.StyledPanel)
        self.label = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.no_button, self.yes_button = QPushButton(), QPushButton()
        buttons = QHBoxLayout()
        for button in (self.no_button, self.yes_button):
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # with the Tab key, also on macOS
            button.setAutoDefault(True)  # the Enter key presses it too
            buttons.addWidget(button)
        buttons.addStretch(1)
        self.no_button.clicked.connect(self._say_no)
        self.yes_button.clicked.connect(self._say_yes)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addLayout(buttons)

    def put(self, text: str, yes: str, no: str) -> None:
        """Show ``text`` with buttons that say ``yes`` and ``no``."""
        self.label.setText(text)
        self.yes_button.setText(yes)
        self.no_button.setText(no)
        self.no_button.setAccessibleDescription(text)
        self.yes_button.setAccessibleDescription(text)

    @Slot()
    def _say_no(self) -> None:
        self.decided.emit(False)

    @Slot()
    def _say_yes(self) -> None:
        self.decided.emit(True)


class SecretField(QLineEdit):
    """Where the user enters a secret: it shows dots."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, echoMode=QLineEdit.EchoMode.Password)
        _color_placeholder(self)

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            _color_placeholder(self)


class TextPage(QScrollArea):
    """A page of the panel, as wide as the panel. Add to :attr:`rows`."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # what is on it has it
        content = QWidget()
        self.rows = QVBoxLayout(content)
        self.rows.setContentsMargins(0, 0, 4, 0)  # the scroll bar is on the right
        self.rows.setSpacing(8)
        self.setWidget(content)
        for surface in (self.viewport(), content):  # the panel's own background shows
            surface.setAutoFillBackground(False)

    def add_text(self, text: str) -> QLabel:
        """Add a paragraph; its links open in the browser, also with the keyboard."""
        label = QLabel(text, wordWrap=True, openExternalLinks=True)
        if "<a " in text:
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.rows.addWidget(label)
        return label
