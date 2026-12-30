"""The sections of the Cloud widgets in Orange's toolbox.

There is one for each of Orange's own sections that has a Cloud widget. A Cloud widget names
its section in its ``category``: that of the Orange widget whose work it does. Its ``priority``
is that widget's too, so the widgets come in the order that users know from Orange.
"""

import logging
from typing import NamedTuple

from orangecanvas.registry import CategoryDescription
from orangecanvas.registry.discovery import WidgetDiscovery
from orangecanvas.utils.pkgmeta import get_distribution

log = logging.getLogger(__name__)

DATA = "Cloud: Data"
TRANSFORM = "Cloud: Transform"
VISUALIZE = "Cloud: Visualize"
MODEL = "Cloud: Model"
EVALUATE = "Cloud: Evaluate"
UNSUPERVISED = "Cloud: Unsupervised"

#: The color of all sections, so that every Cloud widget in a workflow has the same.
BACKGROUND = "#D6E9FB"

#: The place in the toolbox, after Orange's own sections. All sections have the same: the
#: canvas then keeps them together, in the order below, and no other add-on's comes between.
PRIORITY = 20


class Section(NamedTuple):
    """A section of the toolbox."""

    name: str
    icon: str
    description: str


#: In the order of Orange's own sections.
SECTIONS = (
    Section(
        DATA,
        "icons/category-data.svg",
        "Load data onto the machine in your own cloud account, look at it and save it.",
    ),
    Section(
        TRANSFORM,
        "icons/category-transform.svg",
        "Change cloud tables: all their rows, on the cloud machine.",
    ),
    Section(
        VISUALIZE,
        "icons/category-visualize.svg",
        "Plots of cloud tables, computed from all their rows on the cloud machine.",
    ),
    Section(
        MODEL,
        "icons/category-model.svg",
        "Train the learners of Orange's Model section on the cloud machine.",
    ),
    Section(
        EVALUATE,
        "icons/category-evaluate.svg",
        "Score learners and use models on the cloud machine.",
    ),
    Section(
        UNSUPERVISED,
        "icons/category-unsupervised.svg",
        "Distances, clusters, projections and outliers of cloud tables, computed on the "
        "cloud machine.",
    ),
)


def widget_discovery(discovery: WidgetDiscovery) -> None:
    """Give Orange's toolbox the sections and their widgets.

    Orange calls this function of the package in the ``orange.widgets`` entry point. Without
    it, a package's widgets get one section; Orange's own widgets come in the same way.
    """
    distribution = get_distribution("orange3-cloud")
    for section in SECTIONS:
        discovery.handle_category(
            CategoryDescription(
                name=section.name,
                description=section.description,
                package=__package__,
                project_name=distribution.name,
                icon=section.icon,
                background=BACKGROUND,
                priority=PRIORITY,
            )
        )
    for widget in discovery.iter_widget_descriptions(__package__, distribution=distribution):
        discovery.handle_widget(widget)
    _add_assistant()


def _add_assistant() -> None:
    """Give Orange's windows the assistant's panel. Orange has no better moment for it: it is
    when Orange starts and before its first window. Without the panel, the widgets still work."""
    try:
        from orangecontrib.cloud.gui.assistant_dock import install_assistant

        install_assistant()
    except Exception:  # noqa: BLE001 - logged: Orange must start, with the Cloud widgets
        log.exception("The assistant's panel can't be added to Orange")
