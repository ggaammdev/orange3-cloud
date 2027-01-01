"""What the assistant's panel is made of: the conversation, the box for the message, the
buttons with the examples, pages of text and the field for the API key. They show what users
and Claude write as it is, never as HTML, and take their colors from Orange's theme."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from enum import Enum
from typing import Any, NamedTuple

from AnyQt.QtCore import QEvent, QObject, QRect, QRectF, QSize, Qt, QTimer
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QHideEvent,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPaintEvent,
    QPalette,
    QResizeEvent,
    QShowEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from AnyQt.QtWidgets import (
    QAction,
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

from orangecontrib.cloud.gui.assistant_style import (
    ACCENT,
    WidgetPicture,
    accent_text,
    error_color,
    paint_card,
    paint_turning_arrow,
    paint_widget,
    paint_workflow,
    resized,
    with_alpha,
)

__all__ = [
    "ArrowButton",
    "ChoiceBar",
    "Composer",
    "ConversationView",
    "Entry",
    "EntryKind",
    "ExampleButton",
    "MessageBox",
    "SecretField",
    "StatusLine",
    "TextPage",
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


def _color_placeholder(widget: QWidget) -> None:
    """Orange's dark themes don't say how a placeholder looks: it would be black."""
    palette, role = widget.palette(), QPalette.ColorRole.PlaceholderText
    color = with_alpha(palette.color(QPalette.ColorRole.Text), 0.55)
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
    """The conversation so far, to read and copy. Each entry is on a card of its own, the
    user's farther to the right; the panel's remarks have none."""

    #: Between a card's edge and its text, between two cards, and left of the user's cards.
    PADDING, GAP, INDENT = 10, 10, 32

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, frameShape=QFrame.Shape.NoFrame)
        self.setReadOnly(True)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.setAccessibleName("Conversation")
        self.setTabChangesFocus(True)
        self.viewport().setAutoFillBackground(False)  # the panel's own background shows
        self.document().setDocumentMargin(self.PADDING)
        self.entries: list[Entry] = []
        #: The first and the last paragraph of each entry.
        self._paragraphs: list[tuple[int, int]] = []

    def add(self, kind: EntryKind, text: str) -> None:
        """Add an entry at the end, and show it."""
        self.entries.append(Entry(kind, text))
        self._write(self.entries[-1])
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def forget(self) -> None:
        """Remove all entries."""
        self.entries.clear()
        self._paragraphs.clear()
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
            self._paragraphs.clear()
            for entry in self.entries:
                self._write(entry)
            self.verticalScrollBar().setValue(position)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for number, entry in enumerate(self.entries):
            card = self._card(number)
            if card.intersects(QRectF(event.rect())) and entry.kind is not EntryKind.NOTE:
                paint_card(painter, card, *self._card_colors(entry.kind))
        painter.end()
        super().paintEvent(event)

    def _card(self, number: int) -> QRectF:
        """Where the card of an entry is in the viewport."""
        layout, document = self.document().documentLayout(), self.document()
        first, last = (
            layout.blockBoundingRect(document.findBlockByNumber(n))
            for n in self._paragraphs[number]
        )
        left = self.INDENT if self.entries[number].kind is EntryKind.USER else 0
        top = first.top() - self.PADDING - self.verticalScrollBar().value()
        height = last.bottom() - first.top() + 2 * self.PADDING
        return QRectF(left, top, self.viewport().width() - left, height)

    def _card_colors(self, kind: EntryKind) -> tuple[QColor, QColor]:
        """The background and the border of a card."""
        palette = self.palette()
        if kind is EntryKind.USER:
            return with_alpha(ACCENT, 0.24), with_alpha(ACCENT, 0.45)
        if kind is EntryKind.ERROR:
            color = error_color(palette)
            return with_alpha(color, 0.08), with_alpha(color, 0.4)
        line = with_alpha(palette.color(QPalette.ColorRole.Text), 0.14)
        return palette.color(QPalette.ColorRole.Base), line

    def _write(self, entry: Entry) -> None:
        """Append ``entry`` to the document. ``insertText`` takes the text as it is."""
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        block = QTextBlockFormat()
        block.setLeftMargin(self.INDENT if entry.kind is EntryKind.USER else 0)
        first = QTextBlockFormat(block)
        heading, body = self._formats(entry.kind)
        if self.document().isEmpty():
            cursor.setBlockFormat(first)
        else:
            is_note = entry.kind is EntryKind.NOTE
            first.setTopMargin(self.GAP + (1 if is_note else 2) * self.PADDING)
            cursor.insertBlock(first)
        start = cursor.blockNumber()
        if entry.kind.value:
            cursor.insertText(entry.kind.value, heading)
            block.setTopMargin(3)
            cursor.insertBlock(block)
            block.setTopMargin(0)
        before, *lines = entry.text.split("\n")
        cursor.insertText(before, body)
        for line in lines:
            cursor.insertBlock(block)
            cursor.insertText(line, body)
        self._paragraphs.append((start, cursor.blockNumber()))

    def _formats(self, kind: EntryKind) -> tuple[QTextCharFormat, QTextCharFormat]:
        """How the heading and the text of an entry look."""
        color = self.palette().color(QPalette.ColorRole.Text)
        heading, body = QTextCharFormat(), QTextCharFormat()
        heading.setFontWeight(QFont.Weight.Bold)
        body.setForeground(color)
        if kind is EntryKind.ERROR:
            heading.setForeground(error_color(self.palette()))
        elif kind is EntryKind.CLAUDE:
            heading.setForeground(accent_text(self.palette()))
        else:
            heading.setForeground(color)
        if kind is EntryKind.NOTE:
            body.setForeground(with_alpha(color, 0.65))
        return heading, body


class StatusLine(QLabel):
    """What happens while the user waits, with the assistant's sign, whose widgets light up."""

    SIGN = QSize(20, 16)
    #: Milliseconds between two pictures, and of one round.
    STEP, ROUND = 60, 1500

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.setContentsMargins(self.SIGN.width() + 8, 2, 0, 2)
        self._time = 0
        self._timer = QTimer(self, interval=self.STEP)
        self._timer.timeout.connect(self._go_on)

    @Slot()
    def _go_on(self) -> None:
        self._time = (self._time + self.STEP) % self.ROUND
        self.update()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self._timer.stop()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        place = QRectF(0, 0, self.SIGN.width(), self.SIGN.height())
        place.moveTop((self.height() - place.height()) / 2)
        line = with_alpha(self.palette().color(QPalette.ColorRole.Text), 0.45)
        paint_workflow(painter, place, line, self._time / self.ROUND)
        painter.end()


class MessageBox(QPlainTextEdit):
    """Where the user writes. Enter sends, and Shift+Enter starts a new line. It grows with
    its text, up to :data:`MAX_LINES`."""

    MIN_LINES, MAX_LINES = 2, 10

    #: The user pressed Enter.
    submitted = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent, frameShape=QFrame.Shape.NoFrame)
        self.setAccessibleName("Message to the assistant")
        self.viewport().setAutoFillBackground(False)  # it is on a card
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


class Composer(QWidget):
    """The card with the box for the message and, below it, its buttons."""

    def __init__(self, box: MessageBox, *buttons: QPushButton, parent: QWidget | None = None):
        super().__init__(parent)
        self._box = box
        box.installEventFilter(self)
        row = QHBoxLayout()
        row.setContentsMargins(6, 0, 6, 6)
        row.addStretch(1)
        for button in buttons:
            row.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 0)
        layout.setSpacing(2)
        layout.addWidget(box)
        layout.addLayout(row)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """The border shows whether the box has the focus."""
        if event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self.update()
        return False

    def paintEvent(self, event: QPaintEvent) -> None:
        palette, active = self.palette(), self._box.hasFocus()
        line = with_alpha(palette.color(QPalette.ColorRole.Text), 0.22)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        base = palette.color(QPalette.ColorRole.Base)
        paint_card(painter, QRectF(self.rect()), base, ACCENT if active else line, 1.5)
        painter.end()


class ExampleButton(QPushButton):
    """A card with an example: what it is about, the message, which is the button's text, and a
    widget that goes with it. It is as wide as the panel, and its texts wrap, which those of
    Qt's own buttons don't."""

    PADDING, PICTURE = 10, 34
    _WRAP = Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop

    def __init__(
        self,
        title: str,
        text: str,
        picture: Callable[[], WidgetPicture | None],
        parent: QWidget | None = None,
    ):
        super().__init__(text, parent, autoDefault=False)
        self.title = title
        self._picture = picture
        self.setAccessibleDescription(title)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # with the Tab key, also on macOS
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)  # it draws itself
        policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def hasHeightForWidth(self) -> bool:
        return True

    def _texts(self, width: int) -> tuple[tuple[str, QFont, QRect], tuple[str, QFont, QRect]]:
        """The title and the message, their fonts, and where they are in a card of ``width``."""
        left = 2 * self.PADDING + self.PICTURE
        room = QRect(left, self.PADDING, max(1, width - left - self.PADDING), 10_000)
        bold = resized(self.font(), 1, bold=True)
        title = QFontMetrics(bold).boundingRect(room, int(self._WRAP), self.title)
        room.setTop(title.bottom() + 3)
        text = QFontMetrics(self.font()).boundingRect(room, int(self._WRAP), self.text())
        for place in (title, text):  # the width that the texts were wrapped to
            place.setWidth(room.width())
        return (self.title, bold, title), (self.text(), self.font(), text)

    def heightForWidth(self, width: int) -> int:
        """The height of the texts, wrapped to ``width``, or of the picture."""
        _, (_, _, text) = self._texts(width)
        return max(text.bottom() + 1, self.PADDING + self.PICTURE) + self.PADDING

    def sizeHint(self) -> QSize:
        """A width at which the text is easy to read."""
        return QSize(280, self.heightForWidth(280))

    def minimumSizeHint(self) -> QSize:
        """Narrow: the texts wrap."""
        return QSize(160, self.PICTURE + 2 * self.PADDING)

    def paintEvent(self, event: QPaintEvent) -> None:
        palette, color = self.palette(), self.palette().color(QPalette.ColorRole.Text)
        active = self.underMouse() or self.hasFocus()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        base = palette.color(QPalette.ColorRole.Base)
        line, width = (ACCENT, 1.5) if active else (with_alpha(color, 0.14), 1.0)
        paint_card(painter, QRectF(self.rect()), base, line, width)
        if self.isDown():
            paint_card(painter, QRectF(self.rect()), with_alpha(ACCENT, 0.15), ACCENT, 1.5)
        picture = self._picture()
        if picture is not None:
            place = QRectF(self.PADDING, self.PADDING, self.PICTURE, self.PICTURE)
            paint_widget(painter, place, picture)
        for (text, font, place), alpha in zip(self._texts(self.width()), (1, 0.75), strict=True):
            painter.setFont(font)
            painter.setPen(with_alpha(color, alpha))
            painter.drawText(place, int(self._WRAP), text)
        painter.end()


class ChoiceBar(QFrame):
    """Something that the user decides, with two buttons. Without a decision, nothing happens."""

    #: Whether the user pressed the button for "yes".
    decided = Signal(bool)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.label = QLabel(wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        self.no_button, self.yes_button = QPushButton(), QPushButton()
        buttons = QHBoxLayout()
        for button in (self.no_button, self.yes_button):
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # with the Tab key, also on macOS
            button.setAutoDefault(True)  # the Enter key presses it too
            button.setProperty("look", "plain")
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


class ArrowButton(QPushButton):
    """A click on ``action``, Orange's own Undo or, with ``forward``, its Redo. They take back
    and repeat the last change on the canvas, whether the assistant or the user made it. The
    tooltip says which change that is."""

    WIDTH, ARROW = 30, QSize(14, 10)

    def __init__(self, action: QAction, forward: bool = False, parent: QWidget | None = None):
        super().__init__(parent, autoDefault=False)
        self._action = action
        self._forward = forward
        self.clicked.connect(self._action.trigger)
        self._action.changed.connect(self._follow)
        self._follow()

    @Slot()
    def _follow(self) -> None:
        self.setEnabled(self._action.isEnabled())
        self.setToolTip(self._action.text())
        self.setAccessibleName(self._action.text())

    def sizeHint(self) -> QSize:
        """As high as the buttons with a text."""
        return QSize(self.WIDTH, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        color = self.palette().color(QPalette.ColorRole.Text)
        place = QRectF(0, 0, self.ARROW.width(), self.ARROW.height())
        place.moveCenter(QRectF(self.rect()).center())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = with_alpha(color, 0.9 if self.isEnabled() else 0.3)
        paint_turning_arrow(painter, place, color, self._forward)
        painter.end()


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
        self.rows.setSpacing(10)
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

    def add_heading(self, text: str, factor: float = 1.0) -> QLabel:
        """Add a heading, ``factor`` times as large as the texts."""
        label = self.add_text(text)
        label.setFont(resized(label.font(), factor, bold=True))
        return label

    def add_note(self, text: str) -> QLabel:
        """Add a paragraph in a box of its own, smaller than the others."""
        label = self.add_text(text)
        label.setFont(resized(label.font(), 0.92))
        label.setProperty("look", "note")
        return label
