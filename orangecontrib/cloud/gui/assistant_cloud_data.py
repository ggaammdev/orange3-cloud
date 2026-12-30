"""Which widgets work with data on the cloud machine and which with data on this computer, so
that the assistant connects neither to the wrong one.

A cloud table is an Orange table with one empty row, and the data itself stays on the machine.
Orange's own widgets would show or compute from that row, except for those in
:data:`WORK_ON_CLOUD_TABLES`. docs/supported-widgets.md has the whole story, and a test compares
the two.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import Enum

from Orange.widgets.utils.annotated_data import ANNOTATED_DATA_SIGNAL_NAME
from orangecanvas.registry import WidgetDescription

from orangecontrib.cloud.gui.assistant_widgets import CLOUD, Link

__all__ = ["REPEATED", "WORK_ON_CLOUD_TABLES", "Place", "mixed_up"]

_DATA, _MODEL = "Orange.widgets.data.", "Orange.widgets.model."
_CLOUD_WIDGETS = f"{CLOUD}widgets."

#: Orange's own widgets whose steps the machine repeats on all rows. What they get, on their
#: input ``Data``, they send on: a cloud table stays one.
REPEATED = frozenset(
    {
        f"{_DATA}owselectcolumns.OWSelectAttributes",
        f"{_DATA}owselectrows.OWSelectRows",
        f"{_DATA}owfeatureconstructor.OWFeatureConstructor",
        f"{_DATA}oweditdomain.OWEditDomain",
        f"{_DATA}owcontinuize.OWContinuize",
        f"{_DATA}owcolor.OWColor",
        f"{_DATA}owtransform.OWTransform",
    }
)
#: Orange's own widgets that a cloud table can be connected to. Curve Fit needs its columns.
WORK_ON_CLOUD_TABLES = REPEATED | {f"{_MODEL}owcurvefit.OWCurveFit"}

UPLOAD = f"{_CLOUD_WIDGETS}owcloudupload.OWCloudUpload"
DOWNLOAD = f"{_CLOUD_WIDGETS}owclouddownload.OWCloudDownload"
#: The outputs of the Cloud widgets that are small tables on this computer.
LOCAL_OUTPUTS = frozenset(
    {
        "Centroids",
        "Components",
        "Coordinates",
        "Correlations",
        "Histogram Data",
        "Scores",
        "Statistics",
    }
)
#: The Cloud widgets whose table is in the cloud when they work on rows, and on this computer when
#: they work on columns, which the user chooses in Cloud Distances.
ROWS_OR_COLUMNS = frozenset(
    {
        f"{_CLOUD_WIDGETS}owcloudhierarchicalclustering.OWCloudHierarchicalClustering",
        f"{_CLOUD_WIDGETS}owcloudmds.OWCloudMDS",
    }
)
#: The inputs of Cloud widgets that take a table from either place.
EITHER = frozenset({(f"{_CLOUD_WIDGETS}owcloudcreateinstance.OWCloudCreateInstance", "Reference")})
#: Select Rows' output with all rows, whose column "Selected" is made from the empty row.
ANNOTATED = (f"{_DATA}owselectrows.OWSelectRows", ANNOTATED_DATA_SIGNAL_NAME)

_TABLE = "Orange.data.table.Table"


class Place(Enum):
    """Where a table is."""

    CLOUD = "cloud"
    LOCAL = "local"


def mixed_up(widgets: Mapping[str, WidgetDescription], links: Iterable[Link]) -> dict[Link, Place]:
    """The links that take a table to a widget that can't use it, with the place where the table
    is. ``widgets`` has the widget of each id in ``links``."""
    links = list(links)
    wrong = {}
    for link in links:
        place = _place(widgets, links, link)
        if place is not None and place not in _taken(widgets[link.sink], link.input):
            wrong[link] = place
    return wrong


def _place(widgets: Mapping[str, WidgetDescription], links: list[Link], link: Link) -> Place | None:
    """Where the table on ``link`` is, or ``None`` if nothing says so: it isn't a table, the
    widget that sends it gets none itself, or a setting decides."""
    for _ in links:  # back to where the table comes from, but never in a circle
        widget = widgets[link.source]
        name = widget.qualified_name
        output = next(output for output in widget.outputs if output.name == link.output)
        if _TABLE not in output.types or name in ROWS_OR_COLUMNS:
            return None
        if name.startswith(CLOUD):
            is_local = name == DOWNLOAD or output.name in LOCAL_OUTPUTS
            return Place.LOCAL if is_local else Place.CLOUD
        if name not in REPEATED or (name, output.name) == ANNOTATED:
            return Place.LOCAL
        data = widget.inputs[0].name
        before = [up for up in links if up.sink == link.source and up.input == data]
        if not before:
            return None
        link = before[0]
    return None


def _taken(widget: WidgetDescription, input_name: str) -> tuple[Place, ...]:
    """The places from which this input takes a table."""
    name = widget.qualified_name
    if name in WORK_ON_CLOUD_TABLES or (name, input_name) in EITHER:
        return (Place.CLOUD, Place.LOCAL)
    is_cloud = name.startswith(CLOUD) and name != UPLOAD
    return (Place.CLOUD,) if is_cloud else (Place.LOCAL,)
