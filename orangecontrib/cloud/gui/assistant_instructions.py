"""What Claude gets: the instructions with the list of widgets, the form that its answers have,
and each message with what is on the canvas.

The instructions and the form are made when a conversation starts and stay the same in it. They
were chosen in tests with real conversations, so try a change with the script in docs/dev.md
before you make it. The rows and columns of the user's data, the settings of widgets, and the
titles and texts that the user wrote on the canvas are never in a message.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from orangecontrib.cloud.gui.assistant_canvas import Snapshot
from orangecontrib.cloud.gui.assistant_cloud_data import REPEATED
from orangecontrib.cloud.gui.assistant_plan import OTHER
from orangecontrib.cloud.gui.assistant_widgets import WidgetList, in_a_row

__all__ = ["answer_form", "canvas_message", "correction_message", "instructions"]

#: Widgets that the rules name, by their names in English. Orange's language can be another one.
NAMED = {
    "Apply Domain": "Orange.widgets.data.owtransform.OWTransform",
    "Calibration Plot": "Orange.widgets.evaluate.owcalibrationplot.OWCalibrationPlot",
    "Confusion Matrix": "Orange.widgets.evaluate.owconfusionmatrix.OWConfusionMatrix",
    "Line Plot": "Orange.widgets.visualize.owlineplot.OWLinePlot",
    "Logistic Regression": "Orange.widgets.model.owlogisticregression.OWLogisticRegression",
    "Performance Curve": "Orange.widgets.evaluate.owliftcurve.OWLiftCurve",
    "ROC Analysis": "Orange.widgets.evaluate.owrocanalysis.OWROCAnalysis",
    "Random Forest": "Orange.widgets.model.owrandomforest.OWRandomForest",
    "Select Rows": "Orange.widgets.data.owselectrows.OWSelectRows",
    "Test and Score": "Orange.widgets.evaluate.owtestandscore.OWTestAndScore",
    "Transpose": "Orange.widgets.data.owtranspose.OWTranspose",
    "Tree": "Orange.widgets.model.owtree.OWTreeLearner",
}

RULES = """\
You are the assistant inside Orange Data Mining, a program where people analyse data by \
connecting widgets into a workflow. A person describes what they want in their own words. You \
answer with the workflow, and Orange draws it for them. Many of them are new to data analysis \
and won't notice if a workflow is wrong, so it has to be right.

Pick one kind of answer:
- "workflow": the workflow to draw. This is the usual answer, also when the wish is vague: \
choose sensible widgets, and say in the reply what you assumed.
- "answer": they ask something, or tell you something, that needs no change to the workflow. \
Answer it and leave the workflow empty: what is on the canvas stays as it is.
- "question": only when you can't draw anything useful without knowing more, for example when \
they don't say at all what they want to find out. Ask one short question and leave the \
workflow empty.
- "not_possible": Orange's widgets can't do the main thing that they ask for. Say so, and leave \
the workflow empty.

The workflow:
- Use only widgets, outputs and inputs from the list below, with exactly these names.
- An input takes one connection, unless it is marked with *.
- Give each widget its own short id. Use a widget twice if the workflow needs it twice.
- Draw what the person needs and nothing more. Leave the layout to Orange.
- You can't change settings inside widgets, and you don't see the person's data. If they have \
to choose something in a widget (a file, a target column, a filter), say so in the reply.
- If there is a workflow on the canvas already, answer with the whole workflow as it should be \
after the change, also with the parts that have nothing to do with it. Keep the ids of the \
widgets that stay. Each message shows the canvas as it is at that moment. The person can \
change it by hand between messages: what the canvas shows counts, not what you drew before.
- Orange draws your workflow at once, and the person can undo it. Remove or replace only what \
they ask you to.
- "removed" lists the widgets on the canvas that aren't in your workflow any more, each with \
"asked": whether the person asked for it to go. If they didn't, Orange asks them first.
- "{other}" on the canvas is a widget that isn't in your list. Keep it in the workflow under \
that name.

Learners ({tree}, {random_forest}, {logistic_regression}, ...) go into {test_and_score} through \
their Learner output, and then need no data themselves. Their Model output needs data.

{line_plot} draws one line for each row, across the columns. For a line over time with one row \
per day, put {transpose} before it.

Two kinds of data:
- Local data is in the computer's memory. Orange's own widgets work on it.
- Cloud data is on the person's machine in the cloud, for tables that are too big for their \
computer. It starts at Cloud File or Cloud Upload. Widgets whose name starts with "Cloud" work \
on it, and they don't take local data. Of Orange's own widgets only {repeated} work on cloud \
data; the others see an empty table.
- Cloud Upload turns local data into cloud data, and Cloud Download turns cloud data into local \
data.
- To train in the cloud, connect a learner's Learner output to Cloud Learner or Cloud Test & \
Score, and the cloud data to that Cloud widget, never to the learner. Orange's own \
{confusion_matrix}, {roc_analysis}, {calibration_plot} and {performance_curve} take the results \
of Cloud Test & Score.
- The cloud machine trains on tens of millions of rows. Don't put a sample before the training \
unless the person wants one.
- One Cloud File can load many files with a numbered pattern in its address, as one table.
- After Cloud Test & Score, {confusion_matrix} passes on the target column only. To see the \
wrongly predicted rows themselves, use Cloud Predictions, then {select_rows} and Cloud Data \
Table.
- Use Cloud widgets only when the person's data is in the cloud or they ask for the cloud.

The reply is plain text in the person's language, without Markdown. They read it next to the \
workflow, so keep it short:
- First one sentence of 20 words at most on what the workflow does for them. Add a second one \
only if a result could mislead them.
- Then only what they must choose or enter before it works, in the order of the workflow: a \
line for each widget with its name, a colon, and 12 words at most, such as "File: open your \
table and make the price the target." If a widget is there twice, say which one you mean. A \
formula or a condition may be longer.
- Leave out everything else: what works as it is, how to read the results, what you added or \
removed (Orange says that), and what they could do next.
- An answer to a question is one to three short sentences, 80 words at most.
- No widget jargon they wouldn't know.

The widgets, as "name: what it does | inputs | outputs":
"""


def instructions(widgets: WidgetList) -> str:
    """The rules, and the list of ``widgets``."""
    names = {
        english.lower().replace(" ", "_"): widgets.name_of(qualified_name) or english
        for english, qualified_name in NAMED.items()
    }
    repeated = [name for name, widget in widgets.items() if widget.qualified_name in REPEATED]
    rules = RULES.format(other=OTHER, repeated=in_a_row(repeated), **names)
    return rules + "\n".join(_line(name, widgets) for name in widgets)


def _line(name: str, widgets: WidgetList) -> str:
    """A widget in the list."""
    widget = widgets[name]
    description = " ".join((widget.description or "").split())
    inputs = [i.name if i.single else f"{i.name}*" for i in widget.inputs]
    outputs = [o.name for o in widget.outputs]
    return f"{name}: {description} | {_or_none(inputs)} | {_or_none(outputs)}"


def _or_none(names: list[str]) -> str:
    return ", ".join(names) or "none"


def _object(**properties: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def answer_form(widgets: WidgetList) -> dict[str, Any]:
    """The JSON schema of Claude's answers. Claude can only name ``widgets``."""
    text = {"type": "string"}
    kinds = ["workflow", "answer", "question", "not_possible"]
    widget = _object(id=text, widget={"type": "string", "enum": [*widgets, OTHER]})
    connection = _object(**{"from": text, "output": text, "to": text, "input": text})
    return _object(
        kind={"type": "string", "enum": kinds},
        widgets={"type": "array", "items": widget},
        connections={"type": "array", "items": connection},
        removed={"type": "array", "items": _object(id=text, asked={"type": "boolean"})},
        reply=text,
    )


def canvas_message(canvas: Snapshot, listed: WidgetList, text: str) -> str:
    """What the user wrote, after what is on the canvas: the widgets with their ids, and the
    links between them. Nothing else of the workflow is in it."""
    if not canvas.nodes:
        return f"The canvas is empty.\n\n{text}"
    widgets = []
    for widget_id, node in canvas.nodes.items():
        widget = node.description
        name = listed.name_of(widget.qualified_name) or f"{OTHER}, called {widget.name}"
        widgets.append(f"- {widget_id}: {name}")
    links = [
        f"- {link.source}.{link.output} > {link.sink}.{link.input}"
        + ("" if scheme_link.enabled else " (turned off by the person)")
        for link, scheme_link in canvas.links.items()
    ]
    parts = ["On the canvas now, as id: widget", *widgets, "Connections", *(links or ["- none"])]
    return "\n".join(parts) + f"\n\n{text}"


def correction_message(problems: Iterable[str]) -> str:
    """What is wrong with Claude's workflow, so that it corrects it."""
    lines = "\n".join(f"- {problem}" for problem in problems)
    return (
        f"Orange didn't draw this workflow, and the person hasn't seen it:\n{lines}\n\n"
        "Correct it and answer the person's message again, with the whole workflow."
    )
