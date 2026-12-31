"""The example messages of the assistant's panel, and which of them fit what is on the canvas.

They show users what they can write, so they sound like users. A click puts one into the
message box, where the user can change it."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import NamedTuple

from orangecontrib.cloud.gui.assistant_canvas import CanvasContents
from orangecontrib.cloud.gui.assistant_widgets import CLOUD

__all__ = ["EXAMPLES", "HINT", "Example", "fitting_examples"]

#: What helps Claude, above the examples.
HINT = "It helps to say what data you have, what you want to find out, and what you want to see."

#: The widgets that load a table from a file on this computer.
LOCAL_FILES = {
    "Orange.widgets.data.owfile.OWFile",
    "Orange.widgets.data.owcsvimport.OWCSVFileImport",
}
#: The widgets that compare the learners linked to their input ``Learner``.
COMPARISONS = {
    "Orange.widgets.evaluate.owtestandscore.OWTestAndScore",
    "orangecontrib.cloud.widgets.owcloudtestandscore.OWCloudTestAndScore",
}
GRADIENT_BOOSTING = "Orange.widgets.model.owgradientboosting.OWGradientBoosting"


def _is_empty(canvas: CanvasContents) -> bool:
    return not canvas.widgets


def _has_widgets(canvas: CanvasContents) -> bool:
    return bool(canvas.widgets)


def _compares_without_gradient_boosting(canvas: CanvasContents) -> bool:
    """Whether one widget compares two learners or more, and there is no Gradient Boosting."""
    if GRADIENT_BOOSTING in canvas.widgets:
        return False
    learners = Counter(link.sink for link in canvas.links if link.input == "Learner")
    return any(n > 1 and canvas.widgets[sink] in COMPARISONS for sink, n in learners.items())


def _has_steps_on_this_computer(canvas: CanvasContents) -> bool:
    """Whether something is done with a file, and nothing on the cloud machine."""
    if any(name.startswith(CLOUD) for name in canvas.widgets):
        return False
    return any(canvas.widgets[link.source] in LOCAL_FILES for link in canvas.links)


class Example(NamedTuple):
    """A message that a user could write, and whether it fits what is on the canvas."""

    title: str
    #: The widget whose picture goes with it, by its qualified name.
    widget: str
    text: str
    fits: Callable[[CanvasContents], bool]


#: In the order in which the panel shows them.
EXAMPLES = (
    Example(
        "Find groups of customers",
        "Orange.widgets.unsupervised.owkmeans.OWKMeans",
        "My shop has thousands of customers. I'd like to divide them into a few groups that "
        "behave alike, and then understand what makes each group special.",
        _is_empty,
    ),
    Example(
        "Predict a number",
        "Orange.widgets.model.owlinearregression.OWLinearRegression",
        "Can I predict house prices from this spreadsheet? And how far off would it be?",
        _is_empty,
    ),
    Example(
        "Combine files and compare models",
        "Orange.widgets.evaluate.owtestandscore.OWTestAndScore",
        "I run a gym. One file lists the members with their age, plan, and whether they "
        "canceled. Another has every visit of the last year, one row per visit, with the "
        "member's number. I want to know how often each member comes, and whether that and the "
        "rest can predict who cancels. Compare two models, and tell me what matters most.",
        _is_empty,
    ),
    Example(
        "Work with big data in the cloud",
        "orangecontrib.cloud.widgets.owcloudfile.OWCloudFile",
        "Our web shop's order lines are in an S3 bucket, 200 million rows. In the cloud, work "
        "out how many orders each customer placed and how much they spent. Then divide the "
        "customers into segments, show me how the segments differ, and save the customers with "
        "their segment back to the bucket.",
        _is_empty,
    ),
    Example(
        "Understand this workflow",
        "Orange.widgets.data.owdatainfo.OWDataInfo",
        "What does this workflow do?",
        _has_widgets,
    ),
    Example(
        "Add a model",
        GRADIENT_BOOSTING,
        "Add gradient boosting to the comparison, and show me which rows the models get wrong.",
        _compares_without_gradient_boosting,
    ),
    Example(
        "Move it to the cloud",
        "orangecontrib.cloud.widgets.owclouddatatable.OWCloudDataTable",
        "Run the same steps on the full table on the cloud machine.",
        _has_steps_on_this_computer,
    ),
)


def fitting_examples(canvas: CanvasContents) -> list[Example]:
    """The examples that fit what is on ``canvas``."""
    return [example for example in EXAMPLES if example.fits(canvas)]
