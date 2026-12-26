"""Cloud Merge Data: Orange's Merge Data for two cloud tables.

The options, their names and defaults and the texts are those of Orange's widget
(``Orange/widgets/data/owmergedata.py``, Orange 3.41, GPL-3.0-or-later), whose
list of conditions and whose way to save them this uses as they are. On cloud
tables it would match their placeholder rows. Here the step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.merge.MergeData`) with the options,
and the machine matches all rows.

For new data without saved conditions, Orange's widget chooses the two text
columns that share the most values, or else the row index. The machine counts
them (:func:`best_pair`), and the widget shows the choice before it merges.
"""

from __future__ import annotations

from typing import Any

from Orange.data import ContinuousVariable, Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.data.owmergedata import (
    INDEX,
    INSTANCEID,
    ConditionBox,
    DomainModelWithTooltips,
    MergeDataContextHandler,
)
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.client.errors import CloudUnsupportedStepError
from orangecontrib.cloud.data.remote_table import RemoteTable, keep_attributes, other_table
from orangecontrib.cloud.protocol.recipes.merge import PROBLEMS, MergeData, RowKey
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudMergeData", "best_pair"]

#: What a condition compares: a column, :data:`INDEX` or :data:`INSTANCEID`.
Operand = Variable | str

_ROW_KEYS = {INDEX: RowKey.INDEX, INSTANCEID: RowKey.INSTANCE}


def _shown(operand: Operand) -> str:
    return f"'{operand.name}'" if isinstance(operand, Variable) else operand.lower()


def _sent(operand: Operand) -> str | RowKey:
    return operand.name if isinstance(operand, Variable) else _ROW_KEYS[operand]


def best_pair(task: CloudTask, data: RemoteTable, extra: RemoteTable) -> tuple[Operand, Operand]:
    """The text columns of both tables that have the most values in common, or the
    row index if there are none, as Orange's Merge Data chooses them."""
    ours, theirs = ([v for v in t.domain.metas if v.is_string] for t in (data, extra))
    if ours and theirs:
        request = StatsRequest(
            kind=StatsKind.SHARED_VALUES,
            columns=[data.domain.index(var) for var in ours],
            other_table=task.resolve(extra),
            other_columns=[extra.domain.index(var) for var in theirs],
        )
        shared = task.client.stats(task.resolve(data), request)["shared"]
        if shared.any():
            i, j = divmod(int(shared.argmax()), len(theirs))
            return ours[i], theirs[j]
    return INDEX, INDEX


class _ContextHandler(MergeDataContextHandler):
    """Orange's, which can't save an empty list: without conditions, a context
    has none, so they are looked for again."""

    def settings_from_widget(self, widget: OWCloudMergeData, *args: Any) -> None:
        super().settings_from_widget(widget, *args)
        if widget.current_context is not None and not widget.attr_pairs:
            del widget.current_context.values["attr_pairs"]


class OWCloudMergeData(OWCloudStepWidget):
    """Puts the columns of a second cloud table next to the matching rows of the
    first one, on the machine."""

    name = "Cloud Merge Data"
    description = (
        "Merge two cloud tables by the values of chosen columns, as Orange's Merge "
        "Data does, all rows on the machine."
    )
    icon = "icons/CloudMergeData.svg"
    category = sections.TRANSFORM
    priority = 1110
    keywords = "cloud merge data, join, match, append, columns, lookup"
    working_text = "Matching all rows"

    class Inputs:
        data = Input("Data", Table, default=True, doc="A cloud table.")
        extra_data = Input("Extra Data", Table, doc="The cloud table to merge with it.")

    class Outputs:
        data = Output("Data", Table, doc="The merged cloud table.")

    class Warning(OWCloudBaseWidget.Warning):
        renamed_vars = Msg("Some variables have been renamed to avoid duplicates.\n{}")
        nonunique_left = Msg(PROBLEMS["unused_left"])
        nonunique_right = Msg(PROBLEMS["unused_right"])

    class Error(OWCloudBaseWidget.Error):
        matching_numeric_with_nonnum = Msg(
            "Numeric and non-numeric columns ({} and {}) cannot be matched."
        )
        matching_index_with_sth = Msg("Row index cannot be matched with {}.")
        matching_id_with_sth = Msg("Instance cannot be matched with {}.")
        nonunique_left_matched = Msg(PROBLEMS["nonunique_left_matched"])
        nonunique_left = Msg(PROBLEMS["nonunique_left"])
        nonunique_right_matched = Msg(PROBLEMS["nonunique_right_matched"])
        nonunique_right = Msg(PROBLEMS["nonunique_right"])

    OptionNames = (
        "Append columns from Extra data",
        "Find matching pairs of rows",
        "Concatenate tables",
    )
    OptionDescriptions = (
        "The first table may contain, for instance, city names,\n"
        "and the second would be a list of cities and their coordinates.\n"
        "Columns with coordinates would then be appended to the output.",
        "Input tables contain different features describing the same data instances.\n"
        "Output contains matched instances. Rows without matches are removed.",
        "Input tables contain different features describing the same data instances.\n"
        "Output contains all instances. Data from merged instances is "
        "merged into single rows.",
    )

    # Orange's Merge Data's settings, with its names.
    settingsHandler = _ContextHandler()
    #: The conditions; empty until the machine has found the columns to match.
    attr_pairs: list = ContextSetting([], schema_only=True)
    merging: int = Setting(0)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.extra_data: Table | None = None

        content = [
            INDEX, INSTANCEID,
            DomainModel.ATTRIBUTES, DomainModel.CLASSES, DomainModel.METAS,
        ]  # fmt: skip
        self.model = DomainModelWithTooltips(content)
        self.extra_model = DomainModelWithTooltips(content)
        gui.radioButtons(
            self.controlArea, self, "merging", box="Merging",
            btnLabels=self.OptionNames, tooltips=self.OptionDescriptions,
            callback=self.commit.deferred,
        )  # fmt: skip
        self.attr_boxes = ConditionBox(self, self.model, self.extra_model, "", "matches")
        self.attr_boxes.add_row()
        self.attr_boxes.add_plus_row()
        self.attr_boxes.vars_changed.connect(self._pairs_changed)
        gui.vBox(self.controlArea, box="Row matching").layout().addWidget(self.attr_boxes)
        gui.auto_apply(self.buttonsArea, self)

    # ------------------------------------------------------------------
    # Inputs and conditions

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    @Inputs.extra_data
    def set_extra_data(self, data: Table | None) -> None:
        """Receive the Extra Data input."""
        self.extra_data = data

    def _pairs_changed(self, pairs: list[tuple[Operand, Operand]]) -> None:
        self.attr_pairs = pairs
        self.commit.deferred()

    def data_changed(self) -> None:
        """Offer the new tables' columns, with the conditions saved for them."""
        self.closeContext()
        tables = (self.data, self.extra_data)
        domains = [None if table is None else table.domain for table in tables]
        for model, domain in zip((self.model, self.extra_model), domains, strict=True):
            model.set_domain(domain)
        self.attr_pairs = []
        self.openContext(*domains)
        self.attr_boxes.set_state(self.attr_pairs or [(INDEX, INDEX)])

    def check(self) -> bool:
        """Whether there are two tables, and conditions that can hold."""
        if self.extra_data is None:
            return False
        for left, right in self.attr_pairs:
            if isinstance(left, ContinuousVariable) != isinstance(right, ContinuousVariable):
                self.Error.matching_numeric_with_nonnum(left, right)
                return False
            for key, error in (
                (INDEX, self.Error.matching_index_with_sth),
                (INSTANCEID, self.Error.matching_id_with_sth),
            ):
                if (left == key) != (right == key):
                    error(_shown(right if left == key else left))
                    return False
        return True

    # ------------------------------------------------------------------
    # Running

    def recipe(self) -> MergeData:
        """The step for the options; without conditions, :meth:`compute` finds them."""
        return MergeData(
            other_table(self.extra_data, "Extra Data"),
            self.merging,
            [(_sent(left), _sent(right)) for left, right in self.attr_pairs],
        )

    def compute(self, task: CloudTask, data: RemoteTable, recipe: MergeData) -> RemoteTable:
        """The merged table, after finding the columns to match if need be."""
        extra = self.extra_data  # inputs only change with a new run
        if not recipe.pairs:
            left, right = best_pair(task, data, extra)
            task.send_partial((left, right))
            recipe = recipe.with_pairs([(_sent(left), _sent(right))])
        merged = task.preprocessed(data, recipe)
        theirs = [v for v in extra.domain.variables + extra.domain.metas if v not in data.domain]
        keep_attributes(merged.domain, Domain([], None, theirs))
        return merged

    def on_partial_result(self, result: tuple[Operand, Operand]) -> None:
        """Show the columns that the machine found, unless the user chose some."""
        if not self.attr_pairs:
            self.attr_pairs = [result]
            self.attr_boxes.set_state(self.attr_pairs)

    def show_result(self, result: RemoteTable) -> None:
        """Send the table; nothing if it has no rows, as in Orange."""
        for message in result.messages:
            kind, _, names = message.partition(": ")
            if kind == "renamed":
                self.Warning.renamed_vars(names)
            else:
                getattr(self.Warning, kind.replace("unused", "nonunique"))()
        self.send_output(result if result.ref.n_rows else None)

    def on_exception(self, ex: Exception) -> None:
        shown = [name for name, text in PROBLEMS.items() if text in str(ex)]
        if not isinstance(ex, CloudUnsupportedStepError) or not shown:
            super().on_exception(ex)
            return
        self.send_output(None)
        for name in shown:
            group = self.Warning if name.startswith("unused") else self.Error
            getattr(group, name.replace("unused", "nonunique"))()

    def send_report(self) -> None:
        """Report the options, as Orange's widget."""
        pairs = [f"{_shown(a)} with {_shown(b)}" for a, b in self.attr_boxes.current_state()]
        self.report_items(
            (("Merging", self.OptionNames[self.merging]), ("Match", ", ".join(pairs)))
        )


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudMergeData).run()
