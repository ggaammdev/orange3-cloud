"""The Cloud widgets in Orange's toolbox: their sections and order, which are Orange's own,
and that workflows find them there."""

import re
from html import unescape
from importlib.resources import files
from pathlib import Path

import pytest
from Orange.canvas.config import Config
from orangecanvas.registry import WidgetRegistry
from orangecanvas.scheme.readwrite import parse_ows_stream

from orangecontrib.cloud import widgets
from orangecontrib.cloud.widgets.sections import SECTIONS

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

#: Orange's widgets whose work a Cloud widget with another name does.
OTHER_NAMES = {"feature statistics": "column statistics", "categories": "edit domain"}

#: The Cloud widgets that Orange has no widget for (Split is new in Orange 3.41).
WITHOUT = {"Cloud Upload", "Cloud Download", "Cloud Learner", "Cloud Split"}

#: The widgets of version 1.0, which its users' workflows have.
VERSION_1_0 = [
    "BoxPlot",
    "Categories",
    "CreateClass",
    "DataTable",
    "Discretize",
    "Distances",
    "Distributions",
    "FeatureStatistics",
    "File",
    "HierarchicalClustering",
    "KMeans",
    "Learner",
    "MDS",
    "Predictions",
    "Preprocess",
    "PurgeDomain",
    "Rank",
    "ScatterPlot",
    "TestAndScore",
    "TSNE",
]


@pytest.fixture(scope="module")
def toolbox():
    """The toolbox's sections and widgets, as Orange finds them when it starts."""
    registry = WidgetRegistry()
    Config.widget_discovery(registry).run(Config.widgets_entry_points())
    return registry


def test_sections(toolbox):
    names = [section.name for section in SECTIONS]
    found = [category.name for category in toolbox.categories()]
    start = found.index(names[0])
    assert found[start : start + len(names)] == names
    assert start > found.index("Unsupervised")
    ours = [w for name in names for w in toolbox.widgets(name)]
    modules = files(widgets).glob("owcloud*.py")
    assert {w.qualified_name.split(".")[-2] for w in ours} == {module.stem for module in modules}
    assert {w.project_name for w in ours} == {"Orange3-Cloud"}  # finds the help pages with it
    for section in SECTIONS:
        assert files(widgets).joinpath(section.icon).is_file()


def test_same_order_as_orange(toolbox):
    """A Cloud widget is in the section named after that of its Orange widget, and the
    widgets have the same order there. If a new Orange moves a widget, follow it."""
    without = set()
    for section in SECTIONS:
        theirs = toolbox.widgets(section.name.removeprefix("Cloud: "))
        places = {w.name.casefold(): place for place, w in enumerate(theirs)}
        order = []
        for widget in toolbox.widgets(section.name):
            name = widget.name.removeprefix("Cloud ").casefold().replace("&", "and")
            place = places.get(name, places.get(OTHER_NAMES.get(name)))
            if place is None:
                without.add(widget.name)
            else:
                order.append(place)
        assert order == sorted(order), section.name
    assert without <= WITHOUT


def test_help_index_follows_the_toolbox(toolbox):
    index = files(widgets).joinpath("help/index.html").read_text(encoding="utf-8")
    entries = re.findall(
        r"<h3>(.+?)</h3>|<li><a href=.+?>(.+?)</a></li>", index.split('"widgets"')[1]
    )
    toolbox_entries = []
    for section in SECTIONS:
        toolbox_entries += [section.name, *(w.name for w in toolbox.widgets(section.name))]
    assert [unescape(heading or name) for heading, name in entries] == toolbox_entries


def test_workflows_find_their_widgets(toolbox):
    """Workflows name a widget by its module and class, so these must stay."""
    prefix = "orangecontrib.cloud.widgets.owcloud"
    names = {f"{prefix}{name.lower()}.OWCloud{name}" for name in VERSION_1_0}
    for path in EXAMPLES.glob("*.ows"):
        with open(path, "rb") as f:
            names |= {node.qualified_name for node in parse_ows_stream(f).nodes}
    assert [name for name in names if not toolbox.has_widget(name)] == []
