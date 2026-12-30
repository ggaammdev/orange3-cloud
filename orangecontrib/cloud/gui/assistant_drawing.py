"""Draws a change of the workflow on Orange's canvas, in one step that Undo takes back.

It uses what Orange's own editor uses for the same things, so widgets that stay keep their
place, settings and results, and one that comes back with Undo has its settings. If something
goes wrong in the middle, the canvas is as before (:class:`DrawingError`).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
from AnyQt.QtCore import QRectF
from orangecanvas.scheme import SchemeArrowAnnotation, SchemeLink, SchemeNode

from orangecontrib.cloud.gui.assistant_canvas import Snapshot
from orangecontrib.cloud.gui.assistant_layout import Box, arrange
from orangecontrib.cloud.gui.assistant_plan import Change

if TYPE_CHECKING:
    from AnyQt.QtWidgets import QUndoStack
    from orangecanvas.canvas.scene import CanvasScene
    from orangecanvas.document.schemeedit import SchemeEditWidget

__all__ = ["DrawingError", "draw"]

log = logging.getLogger(__name__)

#: What Orange's Edit menu calls the step.
STEP = "Assistant's workflow"
#: How small a large workflow is shown, in percent: so that everything can be read well, and at
#: most.
COMFORTABLE_ZOOM, SMALLEST_ZOOM = 80, 60
#: The room that is kept around what is shown, in pixels.
MARGIN = 20


class DrawingError(Exception):
    """The change couldn't be drawn, and the canvas is as it was."""


def draw(document: SchemeEditWidget, change: Change, canvas: Snapshot) -> dict[str, SchemeNode]:
    """Draw ``change``, which was made for ``canvas``, and show it. Returns the new widgets by
    their ids."""
    places = _places(document, change, canvas)
    stack = document.undoStack()
    stack.beginMacro(STEP)
    try:
        drawn = _draw(document, change, canvas, places)
    except Exception as exc:
        stack.endMacro()
        _take_back(stack)
        raise DrawingError(str(exc) or type(exc).__name__) from exc
    stack.endMacro()
    document.scene().clearSelection()  # Orange selected the last one
    _show(document, change, canvas, drawn)
    return drawn


def _draw(
    document: SchemeEditWidget,
    change: Change,
    canvas: Snapshot,
    places: dict[str, tuple[float, float]],
) -> dict[str, SchemeNode]:
    """Draw it step by step. Qt runs each step, and an error in one doesn't come back from
    there, so each is checked."""
    scheme = canvas.scheme
    for link in change.cut_links:
        document.removeLink(canvas.links[link])
    for widget_id in change.removed:
        document.removeNode(canvas.nodes[widget_id])
    drawn = {}
    for widget_id, widget in change.added.items():
        drawn[widget_id] = document.createNewNode(widget, position=places[widget_id])
    links = []
    nodes = {**canvas.nodes, **drawn}
    for link in change.new_links:
        source, sink = nodes[link.source], nodes[link.sink]
        output = next(o for o in source.output_channels() if o.name == link.output)
        input_ = next(i for i in sink.input_channels() if i.name == link.input)
        links.append(SchemeLink(source, output, sink, input_))
        document.addLink(links[-1])
    gone = {canvas.nodes[widget_id] for widget_id in change.removed}
    if (
        not set(drawn.values()) <= set(scheme.nodes)
        or gone & set(scheme.nodes)
        or not set(links) <= set(scheme.links)
        or {canvas.links[link] for link in change.cut_links} & set(scheme.links)
    ):
        raise RuntimeError("Orange didn't take a widget or a link.")
    return drawn


def _take_back(stack: QUndoStack) -> None:
    """Undo the last step, and forget it, so that Redo can't repeat it."""
    stack.undo()
    stack.command(stack.index()).setObsolete(True)
    stack.redo()  # an obsolete step isn't done, only deleted


# --------------------------------------------------------------------------
# Where it goes


def _places(
    document: SchemeEditWidget, change: Change, canvas: Snapshot
) -> dict[str, tuple[float, float]]:
    """The places of the new widgets."""
    scene = document.scene()
    stay = {i: node for i, node in canvas.nodes.items() if i not in change.removed}
    links = [link for link in canvas.links if {link.source, link.sink} <= set(stay)]
    ends = [(k.source, k.sink) for k in [*links, *change.new_links] if k not in change.cut_links]
    taken = {i: _box(_room_of(scene, node)) for i, node in stay.items()}
    for number, box in enumerate(_annotations(scene, canvas)):
        taken["annotation", number] = box
    return arrange(list(change.added), ends, {i: n.position for i, n in stay.items()}, taken)


def _room_of(scene: CanvasScene, node: SchemeNode) -> QRectF:
    """The room that a widget takes on the canvas, with its title."""
    item = scene.item_for_node(node)
    body = item.shapeItem.sceneBoundingRect().adjusted(-8, -8, 8, 8)
    return body.united(item.captionTextItem.sceneBoundingRect())


def _box(rect: QRectF) -> Box:
    return Box(rect.left(), rect.top(), rect.right(), rect.bottom())


def _annotations(scene: CanvasScene, canvas: Snapshot) -> Iterable[Box]:
    """The room that the user's texts and arrows take."""
    for annotation in canvas.scheme.annotations:
        if isinstance(annotation, SchemeArrowAnnotation):
            line = np.linspace(annotation.start_pos, annotation.end_pos, 12)
            yield from (Box(x - 10, y - 10, x + 10, y + 10) for x, y in line)
        else:
            yield _box(scene.item_for_annotation(annotation).sceneBoundingRect())


# --------------------------------------------------------------------------
# Showing it


def _show(
    document: SchemeEditWidget, change: Change, canvas: Snapshot, drawn: dict[str, SchemeNode]
) -> None:
    """Show the whole workflow if there is room, or else the new widgets with those that they are
    linked to, or else only the new ones. A large workflow is shown smaller."""
    scheme, view = canvas.scheme, document.view()
    nodes = {**canvas.nodes, **drawn}
    linked = [nodes[end] for link in change.new_links for end in (link.source, link.sink)]
    if not drawn and not linked:
        return  # only something that went: the user sees where
    room = view.viewport().size()
    for shown in (scheme.nodes, [*drawn.values(), *linked], drawn.values() or linked):
        rect = QRectF()
        for node in shown:
            rect = rect.united(_room_of(document.scene(), node))
        rect.adjust(-MARGIN, -MARGIN, MARGIN, MARGIN)
        zoom = min(100 * room.width() / rect.width(), 100 * room.height() / rect.height())
        if zoom >= COMFORTABLE_ZOOM:
            break
    if zoom < view.zoomLevel():
        view.setZoomLevel(max(SMALLEST_ZOOM, int(zoom)))
    document.scene().sceneRect()  # Qt lets the view scroll to the new widgets only after this
    in_view = view.mapToScene(view.viewport().rect()).boundingRect()
    rect.setSize(rect.size().boundedTo(in_view.size()))
    view.ensureVisible(rect, 0, 0)
