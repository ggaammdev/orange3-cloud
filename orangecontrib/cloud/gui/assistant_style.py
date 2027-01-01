"""How the assistant's panel looks: its colors, its style sheet and what it draws itself.

All colors but the accent, Orange's own, come from the palette of Orange's theme, so that they
suit light and dark ones.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from AnyQt.QtCore import QPointF, QRectF, QSize, Qt
from AnyQt.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
)
from AnyQt.QtWidgets import QWidget
from orangecanvas import styles
from orangecanvas.canvas.items.utils import radial_gradient
from orangecanvas.gui.iconengine import StyledIconEngine

__all__ = [
    "ACCENT",
    "WidgetPicture",
    "WorkflowSign",
    "accent_text",
    "error_color",
    "is_dark",
    "paint_card",
    "paint_turning_arrow",
    "paint_widget",
    "paint_workflow",
    "resized",
    "style_sheet",
    "with_alpha",
]

#: The orange of Orange, as a background, and the color of text on it.
ACCENT, ON_ACCENT = QColor("#ffa63d"), QColor("#3a2200")


def with_alpha(color: QColor, alpha: float) -> QColor:
    """``color``, partly transparent, so that it suits light and dark themes."""
    color = QColor(color)
    color.setAlphaF(alpha)
    return color


def is_dark(palette: QPalette) -> bool:
    """Whether ``palette`` is that of a dark theme."""
    return palette.color(QPalette.ColorRole.Base).lightness() < 128


def error_color(palette: QPalette) -> QColor:
    """A red for text that is easy to read on the background of ``palette``."""
    return QColor("#ff8a80" if is_dark(palette) else "#c62828")


def accent_text(palette: QPalette) -> QColor:
    """The accent for text that is easy to read on the background of ``palette``."""
    return QColor("#ffb866" if is_dark(palette) else "#a85500")


def resized(font: QFont, factor: float, bold: bool = False) -> QFont:
    """``font``, larger or smaller."""
    font = QFont(font)
    if font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() * factor)
    else:
        font.setPixelSize(max(1, round(font.pixelSize() * factor)))
    font.setBold(bold)
    return font


def _css(color: QColor) -> str:
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()})"


def style_sheet(palette: QPalette) -> str:
    """The style of the panel's buttons, fields and notes. A button's ``look`` is ``main`` (the
    one to press next), ``plain`` or ``quiet``."""
    text, base = palette.color(QPalette.ColorRole.Text), palette.color(QPalette.ColorRole.Base)
    line, shade = _css(with_alpha(text, 0.22)), _css(with_alpha(text, 0.07))
    muted, pressed = _css(with_alpha(text, 0.72)), _css(with_alpha(text, 0.16))
    accent, focus = _css(ACCENT), _css(palette.color(QPalette.ColorRole.Highlight))
    return f"""
        QPushButton[look] {{
            background: {_css(base)}; color: {_css(text)};
            border: 1px solid {line}; border-radius: 7px; padding: 5px 12px;
        }}
        QPushButton[look]:hover, QPushButton[look]:checked {{ border-color: {accent}; }}
        QPushButton[look="main"] {{
            background: {accent}; color: {_css(ON_ACCENT)}; border-color: {accent};
            font-weight: bold;
        }}
        QPushButton[look="main"]:hover {{ background: {_css(ACCENT.lighter(108))}; }}
        QPushButton[look="quiet"] {{
            background: transparent; color: {muted}; border-color: transparent; padding: 5px 8px;
        }}
        QPushButton[look="quiet"]:hover {{ background: {shade}; }}
        QPushButton[look]:pressed {{ background: {pressed}; }}
        QPushButton[look]:disabled {{
            background: {shade}; color: {_css(with_alpha(text, 0.4))}; border-color: transparent;
        }}
        QToolButton[look="round"] {{
            background: transparent; color: {muted}; border: 1px solid {line};
            border-radius: 11px; min-width: 20px; max-width: 20px;
            min-height: 20px; max-height: 20px; padding: 0;
        }}
        QToolButton[look="round"]:hover {{ background: {shade}; border-color: {accent}; }}
        QPushButton[look]:focus, QToolButton[look="round"]:focus {{ border-color: {focus}; }}
        QLabel[look="note"] {{
            background: {_css(with_alpha(text, 0.045))}; color: {muted};
            border-radius: 8px; padding: 8px 10px;
        }}
        QLabel[look="muted"] {{ color: {muted}; }}
        SecretField {{
            background: {_css(base)}; color: {_css(text)};
            border: 1px solid {line}; border-radius: 7px; padding: 6px 8px;
        }}
        SecretField:focus {{ border-color: {accent}; }}
        ChoiceBar {{
            background: {_css(base)}; border: 1px solid {accent}; border-radius: 10px;
        }}
    """


def paint_card(
    painter: QPainter, rect: QRectF, fill: QColor, border: QColor, width: float = 1.0
) -> None:
    """Draw a rounded rectangle inside of ``rect``."""
    half = width / 2
    painter.setPen(QPen(border, width))
    painter.setBrush(fill)
    painter.drawRoundedRect(rect.adjusted(half, half, -half, -half), 9, 9)


def paint_turning_arrow(painter: QPainter, rect: QRectF, color: QColor, forward: bool) -> None:
    """Draw the sign for Undo, an arrow that turns back to the left, or for Redo, its mirror
    image."""
    head, top = rect.height() * 0.3, rect.top() + rect.height() * 0.3
    bend = rect.bottom() - top
    path = QPainterPath(QPointF(rect.left(), top))
    path.lineTo(rect.right() - bend / 2, top)
    path.arcTo(QRectF(rect.right() - bend, top, bend, bend), 90, -180)
    path.lineTo(rect.left() + rect.width() * 0.3, rect.bottom())
    path.moveTo(rect.left() + head, top - head)
    path.lineTo(rect.left(), top)
    path.lineTo(rect.left() + head, top + head)
    painter.save()
    if forward:
        painter.translate(2 * rect.center().x(), 0)
        painter.scale(-1, 1)
    cap, join = Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, cap, join))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(path)
    painter.restore()


class WidgetPicture(NamedTuple):
    """The icon of one of Orange's widgets, and the color of its section in the toolbox."""

    icon: QIcon
    color: QColor


def paint_widget(painter: QPainter, rect: QRectF, picture: WidgetPicture) -> None:
    """Draw a widget as it looks on the canvas."""
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(radial_gradient(picture.color))
    painter.drawEllipse(rect)
    inset = rect.width() * 0.2
    # The icons take the color of the theme's text, but the circle is light in dark themes too.
    with StyledIconEngine.setOverridePalette(styles.breeze_light()):
        picture.icon.paint(painter, rect.adjusted(inset, inset, -inset, -inset).toRect())


#: Where the widgets of the panel's sign are, and how much of its height each one takes.
_NODES = (QPointF(0, 0.5), QPointF(1, 0.12), QPointF(1, 0.88))
_NODE = 0.36


def paint_workflow(
    painter: QPainter, rect: QRectF, line: QColor, phase: float | None = None
) -> None:
    """Draw the assistant's sign: a small workflow. With a ``phase`` from 0 to 1, which goes
    round, its widgets light up one after the other."""
    radius = rect.height() * _NODE / 2
    inside = rect.adjusted(radius, radius, -radius, -radius)
    first, *others = (
        QPointF(inside.x() + n.x() * inside.width(), inside.y() + n.y() * inside.height())
        for n in _NODES
    )
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(line, 1.4))
    middle = (first.x() + others[0].x()) / 2
    for node in others:
        path = QPainterPath(first)
        path.cubicTo(QPointF(middle, first.y()), QPointF(middle, node.y()), node)
        painter.drawPath(path)
    painter.setPen(Qt.PenStyle.NoPen)
    for number, node in enumerate((first, *others)):
        light = 1.0
        if phase is not None:
            light = 0.3 + 0.7 * max(0.0, math.cos(2 * math.pi * (phase - number / 3)))
        painter.setBrush(with_alpha(ACCENT, light))
        painter.drawEllipse(node, radius, radius)


class WorkflowSign(QWidget):
    """The assistant's sign, next to its name."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(QSize(20, 18))

    def paintEvent(self, event: QPaintEvent) -> None:
        line = with_alpha(self.palette().color(QPalette.ColorRole.Text), 0.55)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        paint_workflow(painter, QRectF(self.rect()).adjusted(1, 1, -1, -1), line)
        painter.end()
