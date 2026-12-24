"""The view of Cloud Silhouette Plot: how it draws the silhouettes of a cluster's rows.

A bar for each row is Orange's own plot (:class:`RowsPlot`). For a table with more rows
than bars can be drawn, :class:`ProfilePlot` draws the outline that these bars would have:
each cluster's silhouettes from the highest down, from how many of its rows are in each of
:data:`BINS` narrow bins (:class:`Profile`). At the edges of the bins the outline is
exactly that of the bars, and between them it is straight. There the bins are what is
selected, so a selection is a range of silhouettes within a cluster.

Both plots have the parts of Orange's: the cluster's name and mean on the left, and an axis
above and below, which the view (:class:`SilhouetteView`) keeps visible. Below the axis is
the name of what is drawn. They emit ``picked`` when the user has changed the selection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from AnyQt.QtCore import QEvent, QPointF, QRectF, QSizeF, Qt
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtGui import QBrush, QColor, QPainter, QPalette, QPen, QPolygonF
from AnyQt.QtWidgets import (
    QWIDGETSIZE_MAX,
    QGraphicsGridLayout,
    QGraphicsRectItem,
    QGraphicsSimpleTextItem,
    QGraphicsWidget,
    QSizePolicy,
    QToolTip,
    QWidget,
)
from Orange.widgets.utils.graphicslayoutitem import SimpleLayoutItem
from Orange.widgets.utils.graphicsscene import GraphicsScene
from Orange.widgets.visualize.owsilhouetteplot import (
    BarPlotItem,
    Line,
    SilhouettePlot,
    StyledGraphicsView,
)
from Orange.widgets.visualize.utils.plotutils import AxisItem

from orangecontrib.cloud.protocol.recipes.selection import CHANGES
from orangecontrib.cloud.widgets.selection import set_change, to_ranges

__all__ = ["BINS", "EDGES", "Profile", "ProfilePlot", "RowsPlot", "SilhouetteView"]

#: The bins that the silhouettes of a large table are counted in, and their edges. A bin
#: has its lower edge, and the last one also its upper one. 0 is an edge.
BINS = 400
EDGES = np.round(np.linspace(-1, 1, BINS + 1), 3)
#: The width of the bars and profiles, as in Orange, and the height of all profiles
#: together with bars of width 1.
WIDTH, HEIGHT = 300, 200
#: How opaque the color of what is selected is, as in Orange.
SELECTED_ALPHA = 130
#: Around the axes that stay visible, as in Orange.
MARGIN = 3


@dataclass(frozen=True, eq=False)
class Profile:
    """The silhouettes of the rows of a cluster, or of all of them."""

    name: str  #: empty for all rows
    color: QColor
    counts: np.ndarray  #: the rows in each bin
    mean: float = np.nan
    low: float = 0.0  #: the lowest silhouette
    high: float = 0.0
    #: The rows whose silhouette is at least each edge, which are above it in the plot.
    above: np.ndarray = field(init=False)

    def __post_init__(self):
        above = np.append(np.cumsum(self.counts[::-1])[::-1], 0)
        object.__setattr__(self, "above", above)

    @property
    def n_rows(self) -> int:
        """The number of rows."""
        return int(self.above[0])

    def outline(self, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        """The silhouettes at the ends of the bins from ``start`` to before ``stop``, and
        how many rows are above each."""
        edges = slice(start, stop + 1)
        return np.clip(EDGES[edges], self.low, self.high), self.above[edges]

    def bins(self, first: float, last: float) -> np.ndarray:
        """Whether each bin has any of the rows from place ``first`` to ``last``, counted
        from the top."""
        return (self.counts > 0) & (self.above[1:] <= last) & (self.above[:-1] > first)


class RowsPlot(SilhouettePlot):
    """Orange's plot, with a bar for each row."""

    picked = Signal()

    def set_title(self, title: str, n_groups: int) -> None:
        """Show what the bars of the ``n_groups`` groups are, below the axis."""
        _add_text(self, title, n_groups + 2, 2)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 (Qt's name)
        """The user clicked, or dragged a rectangle."""
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton:
            self.picked.emit()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 (Qt's name)
        """The arrow keys move the selection by a bar. Orange's own way fails without a
        selection, and where the groups don't all have as many rows."""
        steps = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}
        if event.key() not in steps:
            super().keyPressEvent(event)
            return
        bars = [item.data(0) for item in self.childItems() if isinstance(item, BarPlotItem)]
        rows = np.concatenate(bars)
        places = np.flatnonzero(np.isin(rows, self.selection())) + steps[event.key()]
        if len(places) and places[0] >= 0 and places[-1] < len(rows):
            self.setSelection(rows[places])
            self.picked.emit()
        event.accept()


class _ProfileItem(QGraphicsWidget):
    """The outline of one cluster's bars."""

    def __init__(self, profile: Profile, span: tuple[float, float], parent: QGraphicsWidget):
        super().__init__(parent)
        self.profile = profile
        self.span = span  #: the ends of the axis
        self.selected = np.zeros(BINS, dtype=bool)
        self.height = 0.0
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)

    def sizeHint(self, which: Qt.SizeHint, constraint: QSizeF | None = None) -> QSizeF:  # noqa: N802
        """As wide as Orange's bars, and higher where the cluster's name needs it."""
        maximum = which == Qt.SizeHint.MaximumSize
        return QSizeF(WIDTH, QWIDGETSIZE_MAX if maximum else self.height)

    def polygon(self, start: int, stop: int) -> QPolygonF:
        """The outline of some bins, down to where the bars begin, at 0."""
        silhouettes, above = self.profile.outline(start, stop)
        rect, (low, high) = self.contentsRect(), self.span
        x = rect.left() + (np.append(silhouettes, [0, 0]) - low) * rect.width() / (high - low)
        above = np.append(above, above[[-1, 0]])
        y = rect.top() + above * rect.height() / max(1, self.profile.n_rows)
        return QPolygonF([QPointF(*point) for point in zip(x.tolist(), y.tolist(), strict=True)])

    def paint(self, painter: QPainter, *_: Any) -> None:
        """Draw the bins, with what is selected in a lighter color."""
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        for selected in (False, True):
            color = QColor(self.profile.color)
            color.setAlpha(SELECTED_ALPHA if selected else 255)
            painter.setBrush(QBrush(color))
            drawn = (self.profile.counts > 0) & (self.selected == selected)
            for start, stop in to_ranges(np.flatnonzero(drawn)):
                painter.drawPolygon(self.polygon(start, stop))

    def bins(self, top: float, bottom: float) -> np.ndarray:
        """Whether each bin is between two heights in the parent's coordinates."""
        rect = self.geometry()
        if bottom < rect.top() or top > rect.bottom():
            return np.zeros(BINS, dtype=bool)
        rows = self.profile.n_rows / max(rect.height(), 1e-9)
        return self.profile.bins((top - rect.top()) * rows, (bottom - rect.top()) * rows)


class ProfilePlot(QGraphicsWidget):
    """The outlines of the clusters' bars, in the layout of Orange's plot."""

    picked = Signal()

    def __init__(self, profiles: Sequence[Profile], title: str):
        super().__init__()
        #: Whether each bin (column) of each profile (row) is selected.
        self.selected = np.zeros((len(profiles), BINS), dtype=bool)
        #: When the mouse button went down: what was selected, and what the keys do to it.
        self._before, self._change = self.selected, "replace"
        self._rectangle: QGraphicsRectItem | None = None
        layout = QGraphicsGridLayout()
        layout.setColumnSpacing(0, 1.0)
        self.setLayout(layout)
        drawn = [profile for profile in profiles if profile.n_rows]
        low = min([profile.low for profile in drawn] + [0.0])
        high = max([profile.high for profile in drawn], default=1.0)
        # All silhouettes may be 0: the axis still needs a length.
        self.span = low, high if high > low else low + 1
        self.scales = [self._add_scale("top", 0), self._add_scale("bottom", len(profiles) + 1)]
        self.items = [_ProfileItem(profile, self.span, self) for profile in profiles]
        for row, item in enumerate(self.items, start=1):
            profile = item.profile
            layout.addItem(item, row, 2)
            if profile.name:
                mean = f" ({profile.mean:.3f})" if profile.n_rows else ""
                _add_text(self, profile.name + mean, row, 0, rotated=True)
                layout.addItem(Line(orientation=Qt.Orientation.Vertical), row, 1)
            _add_text(self, f"{profile.n_rows:,} rows", row, 3)
        _add_text(self, title, len(profiles) + 2, 2)

    def _add_scale(self, orientation: str, row: int) -> AxisItem:
        scale = AxisItem(parent=self, orientation=orientation, maxTickLength=7)
        scale.setRange(*self.span)
        scale.setMinimumWidth(WIDTH)
        scale.setMaximumWidth(WIDTH)
        self.layout().addItem(scale, row, 2)
        return scale

    def topScaleItem(self) -> AxisItem:  # noqa: N802 (as in Orange's plot)
        """The axis above the profiles."""
        return self.scales[0]

    def bottomScaleItem(self) -> AxisItem:  # noqa: N802 (as in Orange's plot)
        """The axis below the profiles."""
        return self.scales[1]

    def set_bar_width(self, width: int) -> None:
        """Make the profiles higher or lower. A cluster's height is its share of the rows."""
        n_rows = sum(item.profile.n_rows for item in self.items)
        for item in self.items:
            item.height = HEIGHT * width * item.profile.n_rows / max(1, n_rows)
            item.updateGeometry()

    def select(self, selected: np.ndarray) -> None:
        """Show another selection."""
        self.selected = selected
        for item, bins in zip(self.items, selected, strict=True):
            item.selected = bins
            item.update()

    # What follows is about Qt's events, in the way of Orange's plot.

    def event(self, event: QEvent) -> bool:
        """Take the size that the layout needs, and show tool tips."""
        if event.type() == QEvent.Type.LayoutRequest:
            self.resize(self.effectiveSizeHint(Qt.SizeHint.PreferredSize))
        elif event.type() == QEvent.Type.GraphicsSceneHelp:
            text = self.tooltip(self.mapFromScene(event.scenePos()))
            if text:
                QToolTip.showText(event.screenPos(), text, event.widget())
                event.accept()
                return True
        return super().event(event)

    def tooltip(self, position: QPointF) -> str:
        """What is known of the rows at a point."""
        for item in self.items:
            profile, bins = item.profile, np.flatnonzero(item.bins(position.y(), position.y()))
            if len(bins) and profile.n_rows:
                (low, high), _ = profile.outline(bins[0], bins[0] + 1)
                rows, above = profile.counts[bins[0]], profile.above[bins[0] + 1]
                name = f"{profile.name}\n" if profile.name else ""
                return (
                    f"{name}{rows:,.0f} rows from {low:.3f} to {high:.3f}\n"
                    f"{above:,.0f} rows ({above / profile.n_rows:.1%}) are higher"
                )
        return ""

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt's name)
        """Follow the colors of the system."""
        if event.type() == QEvent.Type.PaletteChange:
            for item in self.childItems():
                if isinstance(item, QGraphicsSimpleTextItem):
                    item.setBrush(self.palette().brush(QPalette.ColorRole.Text))
        super().changeEvent(event)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 (Qt's name)
        """Begin to select."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._before, self._change = self.selected, set_change(event.modifiers())
            event.accept()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 (Qt's name)
        """Select what the rectangle touches so far."""
        if event.buttons() & Qt.MouseButton.LeftButton:
            if self._rectangle is None:
                self._rectangle = QGraphicsRectItem(self)
            self._rectangle.setRect(self._dragged(event).intersected(self.contentsRect()))
            self._pick(event)

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 (Qt's name)
        """The user clicked, or dragged a rectangle."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._rectangle is not None:
                self.scene().removeItem(self._rectangle)
                self._rectangle = None
            self._pick(event)
            self.picked.emit()

    def _dragged(self, event: Any) -> QRectF:
        start = event.buttonDownPos(Qt.MouseButton.LeftButton)
        return QRectF(start, event.pos()).normalized()

    def _pick(self, event: Any) -> None:
        dragged = self._dragged(event)
        picked = np.array([item.bins(dragged.top(), dragged.bottom()) for item in self.items])
        inside = self.items[0].geometry()
        if dragged.right() < inside.left() or dragged.left() > inside.right():
            picked[:] = False
        self.select(CHANGES[self._change](self._before, picked))


class SilhouetteView(StyledGraphicsView):
    """Shows a plot, whose axes stay visible when the user scrolls."""

    def __init__(self, parent: QWidget):
        super().__init__(GraphicsScene(parent))
        self.plot: RowsPlot | ProfilePlot | None = None
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

    def show_plot(self, plot: RowsPlot | ProfilePlot | None) -> None:
        """Show ``plot`` instead of the last one."""
        self.scene().clear()
        self.plot = plot
        if plot is None:
            nothing = QRectF()
            self.scene().setSceneRect(nothing)
            self._set_rects(nothing, nothing, nothing)
            return
        self.scene().addItem(plot)
        plot.layout().activate()
        self._fit()
        plot.geometryChanged.connect(self._fit)

    def _fit(self) -> None:
        plot = self.plot.geometry()
        self.scene().setSceneRect(plot)
        header = self.plot.topScaleItem().geometry()
        footer = self.plot.bottomScaleItem().geometry()
        # The axis below, and the title under it.
        footer = QRectF(plot.left(), footer.top() - MARGIN, plot.width(), 0)
        footer.setBottom(plot.bottom())
        header = QRectF(plot.left(), header.top(), plot.width(), header.height() + MARGIN)
        self._set_rects(plot, header, footer)

    def _set_rects(self, plot: QRectF, header: QRectF, footer: QRectF) -> None:
        self.setSceneRect(plot)
        self.setHeaderSceneRect(header)
        self.setFooterSceneRect(footer)


def _add_text(plot: QGraphicsWidget, text: str, row: int, column: int, rotated: bool = False):
    """Put a text into the plot's grid, as Orange's plot does with the clusters' names."""
    label = QGraphicsSimpleTextItem(text, plot)
    label.setBrush(plot.palette().brush(QPalette.ColorRole.WindowText))
    anchors = {}
    if rotated:
        label.setRotation(-90)
        anchors = {"anchor": (0.0, 1.0), "anchorItem": (0.0, 0.0)}
    item = SimpleLayoutItem(label, **anchors)
    item.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    plot.layout().addItem(item, row, column, Qt.AlignmentFlag.AlignCenter)
