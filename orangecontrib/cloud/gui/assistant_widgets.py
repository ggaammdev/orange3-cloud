"""The widgets that the assistant can use: those that Orange offers in its toolbox now, also
those of other add-ons, each with a name of its own. And how it names a link between two."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

from AnyQt.QtCore import QSettings
from orangecanvas.application.settings import category_state
from orangecanvas.registry import WidgetDescription, WidgetRegistry

__all__ = ["CLOUD", "Link", "WidgetList", "in_a_row", "offered_widgets"]

#: The section of widgets that Orange keeps only so that old workflows open.
OBSOLETE = "Orange Obsolete"
#: What the qualified names of the Cloud widgets, and of Orange's own, start with.
CLOUD, ORANGE = "orangecontrib.cloud.", "Orange.widgets."


class Link(NamedTuple):
    """A link between two widgets, given by their ids and the names of the output and input."""

    source: str
    output: str
    sink: str
    input: str


class WidgetList(Mapping[str, WidgetDescription]):
    """Widgets by name, in the order of Orange's toolbox. Of several with the same name, one of
    Orange's own keeps it, and the others get their section's name behind it."""

    def __init__(self, widgets: Iterable[WidgetDescription]):
        widgets = list(widgets)
        self._names: dict[str, str] = {}
        for widget in sorted(widgets, key=_comes_from_elsewhere):
            self._names[widget.qualified_name] = self._free_name(widget)
        self._widgets = {self._names[widget.qualified_name]: widget for widget in widgets}

    def _free_name(self, widget: WidgetDescription) -> str:
        taken = set(self._names.values())
        name = widget.name if widget.name not in taken else f"{widget.name} ({widget.category})"
        number, candidate = 1, name
        while candidate in taken:
            number += 1
            candidate = f"{name} {number}"
        return candidate

    def name_of(self, qualified_name: str) -> str | None:
        """The name of the widget with this class, or ``None`` if it isn't in the list."""
        return self._names.get(qualified_name)

    def __getitem__(self, name: str) -> WidgetDescription:
        return self._widgets[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._widgets)

    def __len__(self) -> int:
        return len(self._widgets)


def in_a_row(names: Sequence[str]) -> str:
    """The names in a sentence: "A, B and C"."""
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _comes_from_elsewhere(widget: WidgetDescription) -> bool:
    return not widget.qualified_name.startswith((ORANGE, CLOUD))


def offered_widgets(registry: WidgetRegistry) -> WidgetList:
    """The widgets in the sections that Orange's toolbox shows. The user can hide sections in
    Orange's settings."""
    settings = QSettings()
    shown = {
        section.name
        for section in registry.categories()
        if section.name != OBSOLETE and category_state(section, settings)[0]
    }
    return WidgetList(widget for widget in registry.widgets() if widget.category in shown)
