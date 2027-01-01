"""The canvas as the assistant sees it: which widgets are on it, how they are linked, and when
that changes.

In a conversation with Claude, each widget on the canvas has an id (:class:`WidgetIds`), and a
:class:`Snapshot` is what was there at one moment. The panel only needs to know which widgets
there are (:class:`CanvasContents`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

from AnyQt.QtCore import QObject, Qt, QTimer
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtWidgets import QAction, QApplication
from orangecanvas.scheme import Scheme, SchemeLink, SchemeNode

from orangecontrib.cloud.gui.assistant_style import WidgetPicture
from orangecontrib.cloud.gui.assistant_widgets import Link

if TYPE_CHECKING:
    from orangecanvas.document.schemeedit import SchemeEditWidget

__all__ = ["Canvas", "CanvasContents", "CanvasLink", "Snapshot", "WidgetIds"]

#: Orange's names for the entries of its Edit menu.
UNDO_ACTION, REDO_ACTION = "undo-action", "redo-action"


class CanvasLink(NamedTuple):
    """A link between two widgets, given by their places in :attr:`CanvasContents.widgets`."""

    source: int
    output: str
    sink: int
    input: str


class CanvasContents(NamedTuple):
    """The widgets on the canvas, by their qualified names, and the links between them."""

    widgets: tuple[str, ...] = ()
    links: tuple[CanvasLink, ...] = ()


class Snapshot(NamedTuple):
    """What is on the canvas at one moment."""

    #: The workflow, which is another one after the user opened a file.
    scheme: Scheme
    #: The widgets by their ids, in the order in which they were added.
    nodes: Mapping[str, SchemeNode]
    links: Mapping[Link, SchemeLink]


class WidgetIds:
    """The ids of the widgets on the canvas during one conversation. An id never changes, and no
    two widgets get the same one. They don't come from the titles, which the user may have
    written."""

    def __init__(self):
        self._ids: WeakKeyDictionary[SchemeNode, str] = WeakKeyDictionary()
        self._used: set[str] = set()

    def of(self, node: SchemeNode) -> str:
        """The id of ``node``. A widget that hasn't one gets a readable one, such as
        ``box_plot_2``."""
        if node not in self._ids:
            name = re.sub(r"[^a-z0-9]+", "_", node.description.name.lower()).strip("_")
            name = name or "widget"
            number, candidate = 1, name
            while candidate in self._used:
                number += 1
                candidate = f"{name}_{number}"
            self.give(node, candidate)
        return self._ids[node]

    def reserve(self, ids: Iterable[str]) -> None:
        """Keep ``ids`` for widgets that Claude is about to draw."""
        self._used.update(ids)

    def give(self, node: SchemeNode, widget_id: str) -> None:
        """``node`` is the widget that Claude calls ``widget_id``."""
        self._ids[node] = widget_id
        self._used.add(widget_id)


class Canvas(QObject):
    """The canvas of one of Orange's windows; ``document`` is the window's editor."""

    #: Widgets or links were added or removed, or another workflow was opened. Changes that
    #: come together, as when a workflow is drawn, are told once.
    changed = Signal()

    def __init__(self, document: SchemeEditWidget, parent: QObject | None = None):
        super().__init__(parent)
        self.document = document
        #: Edit > Undo and Edit > Redo. Orange turns them off while there is nothing to undo or to
        #: redo, and while the user is in the middle of something that they would disturb.
        self.undo_action: QAction = document.findChild(QAction, UNDO_ACTION)
        self.redo_action: QAction = document.findChild(QAction, REDO_ACTION)
        self._scheme: QObject | None = None
        self._timer = QTimer(self, interval=0, singleShot=True)
        self._timer.timeout.connect(self.changed)
        # Also emitted when the window gets another workflow: a new one, or one from a file.
        document.titleChanged.connect(self._follow)
        self._follow()

    @Slot()
    def _follow(self) -> None:
        """Watch the workflow that the window has now."""
        scheme = self.document.scheme()
        if scheme is None or scheme is self._scheme:
            return
        self._scheme = scheme  # the signals of the one before do no harm
        for signal in (
            scheme.node_added,
            scheme.node_removed,
            scheme.link_added,
            scheme.link_removed,
        ):
            signal.connect(self._tell)
        self._tell()

    @Slot()
    def _tell(self) -> None:
        self._timer.start()

    def picture(self, widget: str) -> WidgetPicture | None:
        """How ``widget``, a qualified name, looks on the canvas; ``None`` if the toolbox hasn't
        got it, or while Orange is still loading it."""
        registry = self.document.registry()
        if registry is None or not registry.has_widget(widget):
            return None
        item = registry.item_for_widget(widget)
        return WidgetPicture(item.icon(), item.data(registry.BACKGROUND_ROLE).color())

    def contents(self) -> CanvasContents:
        """What is on the canvas now."""
        scheme = self.document.scheme()
        if scheme is None:
            return CanvasContents()
        nodes = scheme.nodes
        place = {node: index for index, node in enumerate(nodes)}
        return CanvasContents(
            widgets=tuple(node.description.qualified_name for node in nodes),
            links=tuple(
                CanvasLink(
                    place[link.source_node],
                    link.source_channel.name,
                    place[link.sink_node],
                    link.sink_channel.name,
                )
                for link in scheme.links
            ),
        )

    def snapshot(self, ids: WidgetIds) -> Snapshot | None:
        """What is on the canvas now, or ``None`` if there is no workflow at all."""
        scheme = self.document.scheme()
        if scheme is None:
            return None
        links = {
            Link(
                ids.of(link.source_node),
                link.source_channel.name,
                ids.of(link.sink_node),
                link.sink_channel.name,
            ): link
            for link in scheme.links
        }
        return Snapshot(scheme, {ids.of(node): node for node in scheme.nodes}, links)

    def is_in_use(self) -> bool:
        """Whether the user is in the middle of something: they drag a widget or a link, or a
        menu or a dialog of Orange is open. Orange's own code relies on the workflow meanwhile."""
        return (
            QApplication.mouseButtons() != Qt.MouseButton.NoButton
            or QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
        )
