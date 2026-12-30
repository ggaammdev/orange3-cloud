"""The canvas as the assistant's panel sees it: which widgets are on it, how they are linked,
and when that changes."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from AnyQt.QtCore import QObject, QTimer
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot

if TYPE_CHECKING:
    from orangecanvas.document.schemeedit import SchemeEditWidget

__all__ = ["Canvas", "CanvasContents", "CanvasLink"]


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


class Canvas(QObject):
    """The canvas of one of Orange's windows; ``document`` is the window's editor."""

    #: Widgets or links were added or removed, or another workflow was opened. Changes that
    #: come together, as when a workflow is drawn, are told once.
    changed = Signal()

    def __init__(self, document: SchemeEditWidget, parent: QObject | None = None):
        super().__init__(parent)
        self._document = document
        self._scheme: QObject | None = None
        self._timer = QTimer(self, interval=0, singleShot=True)
        self._timer.timeout.connect(self.changed)
        # Also emitted when the window gets another workflow: a new one, or one from a file.
        document.titleChanged.connect(self._follow)
        self._follow()

    @Slot()
    def _follow(self) -> None:
        """Watch the workflow that the window has now."""
        scheme = self._document.scheme()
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

    def contents(self) -> CanvasContents:
        """What is on the canvas now."""
        scheme = self._document.scheme()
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
