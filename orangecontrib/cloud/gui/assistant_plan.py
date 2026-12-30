"""What Claude wants on the canvas, what that changes there, and what is wrong with it.

Claude always answers with the whole workflow (:class:`Plan`). :func:`change_to` compares it
with the canvas that Claude saw, a :class:`~.assistant_canvas.Snapshot`, and gives the
:class:`Change`: only what is new, and what goes. So everything else stays as it is.

:func:`problems_of` checks a change as Orange does when a user draws a link, on a workflow that
is on no canvas, and that no cloud table goes to a widget that can't read it, nor the other way
round. It leaves out what was wrong before: that is the user's own.

:func:`rebased` fits a change to the canvas as it is now, because the user may have worked on
it while Claude was thinking.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from orangecanvas.registry import WidgetDescription
from orangecanvas.scheme import (
    IncompatibleChannelTypeError,
    Scheme,
    SchemeCycleError,
    SchemeLink,
    SchemeNode,
    SinkChannelError,
)
from orangecanvas.scheme.link import possible_links

from orangecontrib.cloud.gui.assistant_canvas import Snapshot
from orangecontrib.cloud.gui.assistant_cloud_data import Place, mixed_up
from orangecontrib.cloud.gui.assistant_widgets import Link, WidgetList

__all__ = [
    "OTHER",
    "Change",
    "Namer",
    "Plan",
    "PlanError",
    "change_to",
    "problems_of",
    "rebased",
]

#: What the plan and the canvas call a widget that isn't in Claude's list: one of a hidden
#: section, or an old one that Orange keeps for old workflows.
OTHER = "(another widget)"

#: Names the widget with an id: for Claude, or for the user.
Namer = Callable[[str], str]


class PlanError(Exception):
    """The workflow can't be drawn; the text says why, for Claude or for the user."""


@dataclass(frozen=True)
class Plan:
    """The workflow as Claude wants it."""

    #: Each widget's id and its name in the list.
    widgets: tuple[tuple[str, str], ...]
    links: tuple[Link, ...]
    #: The widgets that go, by Claude's own account, and whether the user asked for it.
    removed: Mapping[str, bool] = field(default_factory=dict)

    @classmethod
    def from_answer(cls, content: Mapping[str, Any]) -> Plan:
        """The plan in an answer in the form of
        :func:`~.assistant_instructions.answer_form`."""
        links = (Link(c["from"], c["output"], c["to"], c["input"]) for c in content["connections"])
        return cls(
            tuple((widget["id"], widget["widget"]) for widget in content["widgets"]),
            tuple(dict.fromkeys(links)),
            {widget["id"]: widget["asked"] for widget in content["removed"]},
        )


@dataclass(frozen=True)
class Change:
    """What is different on the canvas after drawing."""

    added: Mapping[str, WidgetDescription] = field(default_factory=dict)
    #: The ids of the widgets that go, with all their links.
    removed: tuple[str, ...] = ()
    #: Those of them that the user didn't ask to remove.
    not_asked: tuple[str, ...] = ()
    new_links: tuple[Link, ...] = ()
    #: The links between widgets that stay which go.
    cut_links: tuple[Link, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.added or self.removed or self.new_links or self.cut_links)


def change_to(plan: Plan, canvas: Snapshot, listed: WidgetList) -> tuple[Change, list[str]]:
    """What ``plan`` changes on ``canvas``, and what is wrong with its widgets, for Claude."""
    problems = [f"Two widgets have the id {i}." for i, n in _counted(plan.widgets) if n > 1]
    added = {}
    for widget_id, name in plan.widgets:
        node = canvas.nodes.get(widget_id)
        if node is None and name in listed:
            added[widget_id] = listed[name]
        elif node is None:
            problems.append(f"{widget_id} isn't on the canvas: choose a widget from the list.")
        elif name not in (OTHER, node.description.name, _name(node, listed)):
            problems.append(
                f"The id {widget_id} is that of {_name(node, listed)} on the canvas. Give a new "
                "widget an id of its own."
            )
    stay = {widget_id for widget_id, _ in plan.widgets}
    for widget_id, node in canvas.nodes.items():
        if widget_id not in stay and widget_id not in plan.removed and _is_other(node, listed):
            stay.add(widget_id)  # left out by accident: Claude knows nothing about it
        if widget_id in plan.removed and widget_id in stay:
            problems.append(f"{widget_id} is in both widgets and removed.")
    removed = tuple(widget_id for widget_id in canvas.nodes if widget_id not in stay)
    unknown = {end for link in plan.links for end in (link.source, link.sink)} - stay
    problems += [f"A connection names {end}, which isn't in widgets." for end in sorted(unknown)]
    change = Change(
        added=added,
        removed=removed,
        not_asked=tuple(i for i in removed if not plan.removed.get(i, False)),
        new_links=tuple(link for link in plan.links if link not in canvas.links),
        cut_links=_cut_links(plan, canvas, removed),
    )
    return change, problems


def _counted(widgets: Iterable[tuple[str, str]]) -> Iterable[tuple[str, int]]:
    return Counter(widget_id for widget_id, _ in widgets).items()


def _name(node: SchemeNode, listed: WidgetList) -> str:
    return listed.name_of(node.description.qualified_name) or OTHER


def _is_other(node: SchemeNode, listed: WidgetList) -> bool:
    return listed.name_of(node.description.qualified_name) is None


def _cut_links(plan: Plan, canvas: Snapshot, removed: Iterable[str]) -> tuple[Link, ...]:
    """The links that ``plan`` leaves out, but for those that Claude may have left out by
    accident: links that are turned off, and those of a widget that it left out itself. These go
    only when their input is needed for another link."""
    planned, in_plan = set(plan.links), {widget_id for widget_id, _ in plan.widgets}
    needed = {(link.sink, link.input) for link in plan.links if link not in canvas.links}
    gone = set(removed)
    cut = []
    for link, scheme_link in canvas.links.items():
        if link in planned or gone & {link.source, link.sink}:
            continue
        by_accident = not scheme_link.enabled or not {link.source, link.sink} <= in_plan
        is_needed = scheme_link.sink_channel.single and (link.sink, link.input) in needed
        if is_needed or not by_accident:
            cut.append(link)
    return tuple(cut)


# --------------------------------------------------------------------------
# What is wrong


def problems_of(change: Change, canvas: Snapshot, name: Namer) -> list[str]:
    """What Orange would refuse to draw, and what it would draw but wouldn't work, each in a
    sentence. ``name`` names a widget in it."""
    trial = _Trial(change, canvas)
    problems = []
    for link in change.new_links:
        try:
            trial.connect(link, name)
        except PlanError as exc:
            problems.append(str(exc))
    before = mixed_up(
        {widget_id: node.description for widget_id, node in canvas.nodes.items()}, canvas.links
    )
    after = mixed_up(trial.widgets(), trial.links)
    for link, place in after.items():
        if link not in before:
            problems.append(_wrong_place(link, place, name))
    return problems


def _wrong_place(link: Link, place: Place, name: Namer) -> str:
    source, sink = name(link.source), name(link.sink)
    if place is Place.CLOUD:
        return (
            f"{sink} can't read the cloud data from {source} ({link.output}): use the Cloud "
            "widget for it, or put Cloud Download before it."
        )
    return (
        f"{sink} can't read the local data from {source} ({link.output}): put Cloud Upload "
        "before it."
    )


class _Trial:
    """The workflow after a change, without a canvas. Orange's own :class:`Scheme` decides which
    links it can have."""

    def __init__(self, change: Change, canvas: Snapshot):
        self._scheme = Scheme()
        self._scheme.set_loop_flags(canvas.scheme.loop_flags())
        self._nodes = {
            widget_id: self._scheme.new_node(description)
            for widget_id, description in {
                **{i: n.description for i, n in canvas.nodes.items() if i not in change.removed},
                **change.added,
            }.items()
        }
        #: The links so far.
        self.links: list[Link] = []
        for link, scheme_link in canvas.links.items():
            ends = {link.source, link.sink}
            if link not in change.cut_links and not ends & set(change.removed):
                self._scheme.new_link(
                    self._nodes[link.source],
                    scheme_link.source_channel,
                    self._nodes[link.sink],
                    scheme_link.sink_channel,
                )
                self.links.append(link)

    def widgets(self) -> dict[str, WidgetDescription]:
        """The widget of each id."""
        return {widget_id: node.description for widget_id, node in self._nodes.items()}

    def connect(self, link: Link, name: Namer) -> None:
        """Add ``link``, or say why Orange refuses it."""
        ends = self._nodes.get(link.source), self._nodes.get(link.sink)
        if None in ends:
            raise PlanError(f"The link from {name(link.source)} to {name(link.sink)} has no end.")
        source, sink = ends
        outputs = {output.name: output for output in source.output_channels()}
        inputs = {input_.name: input_ for input_ in sink.input_channels()}
        if link.output not in outputs:
            raise PlanError(f"{name(link.source)} has no output {link.output}.")
        if link.input not in inputs:
            raise PlanError(f"{name(link.sink)} has no input {link.input}.")
        try:
            self._scheme.add_link(
                SchemeLink(source, outputs[link.output], sink, inputs[link.input])
            )
        except IncompatibleChannelTypeError:
            raise PlanError(self._misfit(link, name)) from None
        except SinkChannelError:
            raise PlanError(
                f"{link.input} of {name(link.sink)} takes only one connection."
            ) from None
        except SchemeCycleError:
            raise PlanError(
                f"The connection from {name(link.source)} to {name(link.sink)} closes a loop."
            ) from None
        self.links.append(link)

    def _misfit(self, link: Link, name: Namer) -> str:
        source, sink = name(link.source), name(link.sink)
        text = f"{link.output} of {source} doesn't fit {link.input} of {sink}."
        fitting = [
            f"{output.name} to {input_.name}"
            for output, input_ in possible_links(self._nodes[link.source], self._nodes[link.sink])
        ]
        if fitting:
            return f"{text} What fits: {', '.join(fitting)}."
        return f"{text} No output of {source} fits an input of {sink}."


# --------------------------------------------------------------------------
# What the user did meanwhile


def rebased(change: Change, before: Snapshot, now: Snapshot, name: Namer) -> Change:
    """``change``, which was made for the canvas ``before``, for the canvas ``now``. What the
    user did meanwhile stays; where it is in the way, :class:`PlanError` says so."""
    if now.scheme is not before.scheme:
        raise PlanError("Another workflow is open now.")
    if change.added.keys() & now.nodes.keys():
        raise PlanError("A widget that was gone is back.")  # with Undo, and Claude reused its id
    removed = tuple(widget_id for widget_id in change.removed if widget_id in now.nodes)
    for link in now.links:
        if link not in before.links and {link.source, link.sink} & set(removed):
            raise PlanError(f"{name(link.source)} and {name(link.sink)} are connected now.")
    for link in change.new_links:
        for end in (link.source, link.sink):
            if end not in now.nodes and end not in change.added:
                raise PlanError("A widget that it needs isn't on the canvas any more.")
    changed = replace(
        change,
        removed=removed,
        not_asked=tuple(widget_id for widget_id in change.not_asked if widget_id in removed),
        new_links=tuple(link for link in change.new_links if link not in now.links),
        cut_links=tuple(link for link in change.cut_links if link in now.links),
    )
    problems = problems_of(changed, now, name)
    if problems:
        raise PlanError(" ".join(problems))
    return changed
