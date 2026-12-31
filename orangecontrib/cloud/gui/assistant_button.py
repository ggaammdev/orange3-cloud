"""The button that shows and hides the assistant's panel, at the top right of Orange's window.

Orange has no bar there. So while the panel is closed, the button is in the corner of the canvas
(:class:`CornerButton`), and while it is open, in the panel's title bar (:class:`TitleBar`). Both
are in about the same place: the user clicks there again to undo the click.
"""

from __future__ import annotations

from AnyQt.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt
from AnyQt.QtGui import QColor, QPainter, QPaintEvent, QPalette, QPen
from AnyQt.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QAction,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from orangecontrib.cloud.gui.assistant_style import WorkflowSign, resized, with_alpha

__all__ = ["CornerButton", "PanelButton", "TitleBar"]

#: Between the button and the edges of what it is in.
MARGIN = 4


class PanelButton(QAbstractButton):
    """A picture of a window with a panel on its right. A click triggers ``action``, which shows
    or hides the panel."""

    SIZE = QSize(28, 24)

    def __init__(self, action: QAction, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAccessibleName(text)
        self.setToolTip(text)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # a click leaves the focus where it is
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setFixedSize(self.SIZE)
        self.clicked.connect(action.trigger)

    def sizeHint(self) -> QSize:
        return self.SIZE

    def paintEvent(self, event: QPaintEvent) -> None:
        color = self.palette().color(QPalette.ColorRole.Text)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._paint_background(painter, color)
        picture = QRectF(0, 0, 16, 12)
        picture.moveCenter(QRectF(self.rect()).center())
        color.setAlphaF(1 if self._is_active() else 0.7)
        painter.setPen(QPen(color, 1.3))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(picture, 2.5, 2.5)
        x = picture.right() - 5
        painter.drawLine(QPointF(x, picture.top()), QPointF(x, picture.bottom()))
        painter.end()

    def _is_active(self) -> bool:
        return self.underMouse() or self.hasFocus()

    def _paint_background(self, painter: QPainter, color: QColor) -> None:
        """Under the mouse, a light shade that suits light and dark themes; with the focus, a
        frame."""
        shade = with_alpha(color, 0.16 if self.isDown() else 0.08 if self.underMouse() else 0)
        focus = self.palette().color(QPalette.ColorRole.Highlight)
        painter.setPen(QPen(focus, 2) if self.hasFocus() else Qt.PenStyle.NoPen)
        painter.setBrush(shade)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)


class CornerButton(PanelButton):
    """The button in the top right corner of the canvas ``view``, while the panel is closed."""

    def __init__(self, action: QAction, view: QAbstractScrollArea):
        super().__init__(action, "Show the assistant", view)
        self._seen = view.viewport()  # without the scroll bars
        self._seen.installEventFilter(self)
        action.toggled.connect(self._on_toggled)
        self._on_toggled(action.isChecked())

    def _on_toggled(self, is_open: bool) -> None:
        self._place()
        self.setVisible(not is_open)

    def _place(self) -> None:
        corner = self._seen.geometry().topRight()
        self.move(corner.x() + 1 - self.width() - MARGIN, corner.y() + MARGIN)
        self.raise_()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Stay in the corner when the canvas gets another size or a scroll bar."""
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            self._place()
        return False

    def _paint_background(self, painter: QPainter, color: QColor) -> None:
        """Its own background, because widgets and links can be behind it."""
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self.palette().color(QPalette.ColorRole.Base))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)
        super()._paint_background(painter, color)


class TitleBar(QWidget):
    """The title of the panel's dock, with the button that hides it. The dock is moved by it, as
    by Qt's own title bar, which can't have another button."""

    def __init__(self, title: str, action: QAction, parent: QWidget | None = None):
        super().__init__(parent)
        self.button = PanelButton(action, "Hide the assistant")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, MARGIN, MARGIN, 0)
        layout.setSpacing(8)
        label = QLabel(title, textFormat=Qt.TextFormat.PlainText)
        label.setFont(resized(label.font(), 1.15, bold=True))
        layout.addWidget(WorkflowSign())
        layout.addWidget(label, 1)
        layout.addWidget(self.button)
