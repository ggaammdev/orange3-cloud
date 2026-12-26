"""Cloud Select by Data Index: Orange's Select by Data Index for cloud tables.

The inputs, outputs and texts are those of Orange's widget
(``Orange/widgets/data/owselectbydataindex.py``, Orange 3.41, GPL-3.0-or-later),
which on cloud tables would compare their placeholder rows. Each output is the
data with a step of its own
(:class:`~orangecontrib.cloud.protocol.recipes.data_index.ByDataIndex`), and the
machine compares the IDs of all rows. "Matching Data" is computed at once, because
only the rows tell whether the tables share any; the machine makes the other two
when a widget uses them.
"""

from __future__ import annotations

from typing import NamedTuple

from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.utils.localization import pl
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, other_table, recorded
from orangecontrib.cloud.protocol.recipes.data_index import (
    NOTHING_SHARED,
    ByDataIndex,
    Rows,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudSelectByDataIndex"]


class _Selected(NamedTuple):
    """The three outputs, ``None`` for data without rows."""

    matching: RemoteTable | None = None
    unmatched: RemoteTable | None = None
    annotated: RemoteTable | None = None


class OWCloudSelectByDataIndex(OWCloudStepWidget):
    """Splits a cloud table into the rows that are in another one and the rest."""

    name = "Cloud Select by Data Index"
    description = (
        "Match the rows of a cloud table with those of a subset of it by their index, "
        "as Orange's Select by Data Index does, on the machine."
    )
    icon = "icons/CloudSelectByDataIndex.svg"
    category = sections.TRANSFORM
    priority = 1112
    keywords = "cloud select by data index, match, subset, instances, rows"
    working_text = "Matching all rows"

    class Inputs:
        data = Input("Data", Table, doc="A cloud table.")
        data_subset = Input("Data Subset", Table, doc="A cloud table with some of its rows.")

    class Outputs:
        matching_data = Output(
            "Matching Data", Table, default=True, doc="The rows of the data in the subset."
        )
        non_matching_data = Output("Unmatched Data", Table, doc="The other rows of the data.")
        annotated_data = Output(
            "Annotated Data",
            Table,
            doc="All rows, with a column that marks the matching ones.",
        )

    class Warning(OWCloudBaseWidget.Warning):
        instances_not_matching = Msg(NOTHING_SHARED)

    def __init__(self):
        super().__init__()
        self.data_subset: Table | None = None
        box = gui.widgetBox(self.controlArea, True)
        gui.label(
            box, self, """
Data rows keep their identity even when some or all original variables
are replaced by variables computed from the original ones.

This widget gets two data tables ("Data" and "Data Subset") that
can be traced back to the same source. It selects all rows from Data
that appear in Data Subset, based on row identity and not actual data.
""".strip(), box=True,
        )  # fmt: skip

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    @Inputs.data_subset
    def set_data_subset(self, data: Table | None) -> None:
        """Receive the Data Subset input."""
        self.data_subset = data

    def _recipe(self, rows: Rows) -> ByDataIndex:
        subset = self.data_subset
        return ByDataIndex(None if subset is None else other_table(subset, "Data Subset"), rows)

    def recipe(self) -> list[ByDataIndex]:
        """The step for each output."""
        return [self._recipe(rows) for rows in Rows]

    def compute(self, task: CloudTask, data: RemoteTable, recipe: list[ByDataIndex]) -> _Selected:
        """The matching rows, and the steps that give the other outputs."""
        n_rows = task.n_rows(data)
        if not n_rows:
            return _Selected()
        matching = task.preprocessed(data, recipe[Rows.MATCHING])
        others = {Rows.UNMATCHED: n_rows - matching.ref.n_rows, Rows.ANNOTATED: n_rows}
        return _Selected(
            matching,
            *(
                recorded(data, recipe[rows], recipe[rows].domain(data.domain), count)
                for rows, count in others.items()
            ),
        )

    def show_result(self, result: _Selected) -> None:
        """Send the outputs, with Orange's warning when no row matches."""
        if result.matching is not None and result.matching.messages:
            self.Warning.instances_not_matching()
        self.send_output(*result)

    def send_output(
        self,
        table: Table | None,
        unmatched: Table | None = None,
        annotated: Table | None = None,
    ) -> None:
        self.output = table
        self.Outputs.matching_data.send(table)
        self.Outputs.non_matching_data.send(unmatched)
        self.Outputs.annotated_data.send(annotated)

    def send_report(self) -> None:
        """Report the inputs, as Orange's widget."""

        def described(data: Table | None) -> str:
            if data is None:
                return "No data."
            n_variables = len(data.domain.variables) + len(data.domain.metas)
            return f"{data.name}, {n_variables} {pl(n_variables, 'variable')}"

        self.report_items(
            "", [("Data", described(self.data)), ("Data Subset", described(self.data_subset))]
        )


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSelectByDataIndex).run()
