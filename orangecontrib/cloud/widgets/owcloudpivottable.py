"""Cloud Pivot Table: Orange's Pivot Table for a cloud table.

The options, their names and defaults, and the texts are those of Orange's widget
(``Orange/widgets/data/owpivot.py``, Orange 3.41, GPL-3.0-or-later), which on a cloud
table shows the pivot table of the empty placeholder row. Here the machine makes the
table with its totals from all rows (the recipe
:class:`~orangecontrib.cloud.protocol.recipes.pivot.PivotTable`), and it comes to this
computer whole, since it is small. Orange's own ``PivotTableView`` shows it, so what a
click or a drag selects is the same too.

The outputs are steps of the cloud table: "Pivot Table" is the machine's table without
the totals, "Filtered Data" a filter with the values of the selected cells, and
"Grouped Data" a recipe. The machine computes them when a widget uses them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from AnyQt.QtCore import QItemSelection, QItemSelectionModel, QRect, pyqtSignal
from AnyQt.QtGui import QMouseEvent
from AnyQt.QtWidgets import QCheckBox, QFrame, QGridLayout, QWidget
from Orange.data import DiscreteVariable, Domain, Table
from Orange.data.domain import filter_visible
from Orange.data.filter import FilterContinuous, FilterDiscrete, Values
from Orange.widgets import gui
from Orange.widgets.data.owpivot import PivotTableView
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.data.remote_table import recorded
from orangecontrib.cloud.protocol.recipes.pivot import (
    COLUMN_VALUES,
    FUNCTIONS,
    GroupedData,
    PivotTable,
    WithoutTotals,
    possible,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.selection import OWCloudSelectionViewer
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import ViewerResult, all_rows

__all__ = ["OWCloudPivotTable"]

#: The boxes of the aggregations as in Orange's widget: groups with a line between
#: them, and in each the columns of boxes.
BOXES = (
    (("Count", "Count defined"),),
    (("Sum", "Mean", "Var", "Median"), ("Mode", "Min", "Max")),
    (("Majority",),),
)

#: Selected cells next to each other: the first and the last row of the pivot table
#: (the output), and the first and the last of the columns with values.
CellRange = tuple[int, int, int, int]


@dataclass
class PivotResult(ViewerResult):
    """The pivot table that the machine made; ``rows`` has it with its totals."""

    n_functions: int = 0
    pivot: Table | None = None  #: without the totals; ``None`` if there is no table
    pivot_table: Table | None = None  #: the same as a cloud table
    grouped_data: Table | None = None  #: a cloud table
    too_many: str = ""  #: why a table would be too large


class _View(PivotTableView):
    """Orange's view of a pivot table, which gives and takes the selection as ranges:
    it may have 100,000 cells."""

    #: The user selected cells: after a click or a whole drag, not while dragging.
    selected = pyqtSignal()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)
        self.selected.emit()

    def selectAll(self) -> None:
        super().selectAll()
        self.selected.emit()

    def setSelection(self, rect: QRect, command: QItemSelectionModel.SelectionFlag) -> None:
        """Nothing: Orange's view selects what a click or a drag means (all aggregations
        of a value, a whole row for its title). Qt would then select the single cells
        under the mouse, which Orange's widget undoes by showing its table again."""

    def show_result(self, title: str, side_title: str, result: PivotResult) -> None:
        """Show the pivot table with its totals."""
        table, n_totals = result.rows, result.n_functions
        totals = table[-n_totals:, :-1], table[:-n_totals, -1:], table[-n_totals:, -1:]
        self.update_table(title, side_title, result.pivot, *totals)

    def ranges(self) -> tuple[CellRange, ...]:
        """The selected cells, without the totals."""
        if not self.selectionModel().hasSelection():
            return ()
        top, left = self._n_leading_rows, self._n_leading_cols
        n_rows, n_columns = self._n_classesv * self._n_agg_func, self._n_classesh
        found = set()
        for part in self.selectionModel().selection():
            first, last = max(part.top() - top, 0), min(part.bottom() - top, n_rows - 1)
            start, end = max(part.left() - left, 0), min(part.right() - left, n_columns - 1)
            if first <= last and start <= end:
                found.add((first, last, start, end))
        return tuple(sorted(found))

    def select_ranges(self, ranges: Sequence[CellRange]) -> None:
        """Select these cells."""
        selection = QItemSelection()
        top, left = self._n_leading_rows, self._n_leading_cols
        for first, last, start, end in ranges:
            corners = (first + top, start + left), (last + top, end + left)
            selection.select(*(self.model().index(*corner) for corner in corners))
        self.selectionModel().select(selection, QItemSelectionModel.SelectionFlag.ClearAndSelect)


class OWCloudPivotTable(OWCloudSelectionViewer):
    """The pivot table of a cloud table, computed on all rows on the machine."""

    name = "Cloud Pivot Table"
    description = (
        "Reshape a cloud table based on the values of two columns, as Orange's Pivot "
        "Table does, on the machine."
    )
    icon = "icons/CloudPivotTable.svg"
    category = sections.TRANSFORM
    priority = 1220
    keywords = "cloud pivot table, pivot, group, aggregate, cross tabulation, crosstab"

    class Outputs:
        pivot_table = Output("Pivot Table", Table, default=True, dynamic=False)
        filtered_data = Output("Filtered Data", Table)
        grouped_data = Output("Grouped Data", Table, dynamic=False)

    class Warning(OWCloudSelectionViewer.Warning):
        no_col_feature = Msg("Column feature should be selected.")
        cannot_aggregate = Msg("Some aggregations ({}) cannot be computed.")
        renamed_vars = Msg(
            "Some variables have been renamed in some tables to avoid duplicates.\n{}"
        )
        too_many_values = Msg("Selected variable has too many values.\n{}")
        no_variables = Msg("At least one variable is required.")

    # Orange's Pivot Table's settings, with its names for the columns. The aggregations
    # are a list of names, not a set of numbers: Orange can't save sets as plain values.
    row_feature = ContextSetting(None)
    col_feature = ContextSetting(None)
    val_feature = ContextSetting(None)
    #: The rows of the table, to know it again, and the ranges of selected cells; or ().
    selection: tuple = ContextSetting((), schema_only=True)
    aggregations: list = Setting(["Count"])

    def __init__(self):
        super().__init__()
        #: Whether the options changed since the machine was asked last.
        self._changed = False
        choices = (
            ("Rows", "row_feature", DomainModel(valid_types=DomainModel.PRIMITIVE)),
            (
                "Columns",
                "col_feature",
                DomainModel(placeholder="(Same as rows)", valid_types=DiscreteVariable),
            ),
            ("Values", "val_feature", DomainModel(placeholder="(None)")),
        )
        for title, setting, model in choices:
            box = gui.vBox(self.controlArea, title)
            self.add_column_choice(box, setting, model, callback=self._options_changed)
        self._add_aggregations()
        gui.rubber(self.controlArea)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        self.table_view = _View()
        self.table_view.selected.connect(self._cells_selected)
        self.mainArea.layout().addWidget(self.table_view)

    def _add_aggregations(self) -> None:
        box = gui.vBox(self.controlArea, "Aggregations")
        self.boxes: dict[str, QCheckBox] = {}
        for i, columns in enumerate(BOXES):
            if i:
                line = QFrame()
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFrameShadow(QFrame.Shadow.Sunken)
                box.layout().addWidget(line)
            part, grid = QWidget(), QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            part.setLayout(grid)
            box.layout().addWidget(part)
            for column, names in enumerate(columns):
                for row, name in enumerate(names):
                    self.boxes[name] = check_box = QCheckBox(name)
                    check_box.setChecked(name in self.aggregations)
                    check_box.clicked.connect(partial(self._box_clicked, name))
                    grid.addWidget(check_box, row, column)

    # ------------------------------------------------------------------
    # The options

    def clear_view(self) -> None:
        super().clear_view()
        self.selection, self._changed = (), False

    def choose_columns(self, domain: Domain) -> None:
        """Orange's first choices: the target as rows, the first column as values."""
        rows, values = self._column_models["row_feature"], self._column_models["val_feature"]
        self.row_feature = rows[0] if rows else None
        if len(values) > 2:
            first = (domain.variables + domain.metas)[0]
            self.val_feature = first if first in values else values[2]

    def _box_clicked(self, name: str, checked: bool) -> None:
        chosen = {*self.aggregations, name} if checked else {*self.aggregations} - {name}
        self.aggregations = [name for name in FUNCTIONS if name in chosen]
        self._options_changed()

    def _options_changed(self) -> None:
        """What is shown, or on its way, isn't what the options say any more."""
        self.cancel()
        self.selection, self.up_to_date, self._changed = (), False, True
        self.commit.deferred()

    @gui.deferred
    def commit(self) -> None:
        """Ask the machine for the table of changed options, or send the outputs."""
        if self._changed:
            self._send_next = True
            self.refresh()
        else:
            self.send_outputs()

    # ------------------------------------------------------------------
    # The pivot table

    def _can_make_a_table(self) -> bool:
        """Whether the options give a table; shows why not."""
        self.Warning.clear()
        if self.data is None:
            return False
        if self.row_feature is None:
            self.Warning.no_variables()
            return False
        if self.col_feature is None and self.row_feature.is_continuous:
            self.Warning.no_col_feature()
            return False
        skipped = sorted(n for n in self.aggregations if not possible(n, self.val_feature))
        if skipped:
            self.Warning.cannot_aggregate(", ".join(skipped))
        return True

    def refresh(self) -> None:
        self._changed = False
        if self._can_make_a_table():
            self.fetch(self._pivot_task(), self._show)
        elif self.data is not None:
            self.cancel()
            self.result, self.up_to_date = None, False
            self._set_cloud_status("")
            self.replot()
            self.send_outputs()

    def _pivot_task(self) -> partial[PivotResult]:
        """What gets the result for the options from the machine."""
        rows, columns, value = (
            None if var is None else var.name
            for var in (self.row_feature, self.col_feature, self.val_feature)
        )
        domain = self.data.domain
        recipe = PivotTable(rows, columns, value, self.aggregations)
        visible = [var.name for var in filter_visible(domain.variables + domain.metas)]
        grouped = GroupedData(rows, columns, visible, self.aggregations)
        return partial(_pivot_result, self.data, recipe, grouped)

    def _show(self, result: PivotResult) -> None:
        """Show a new result, with the workflow's selection if it is of this table."""
        saved, self.selection = self.selection, ()
        self.replot()
        if result.too_many:
            self.Warning.too_many_values(result.too_many)
        if result.pivot is None:
            return
        renamed = self._renamed(result)
        if renamed:
            self.Warning.renamed_vars(", ".join(renamed))
        n_rows, n_columns = len(result.pivot), len(result.pivot.domain.attributes) - 2
        # The table's rows depend on the aggregations too, which aren't of the context.
        if saved and saved[::2] == (result.info.n_rows, tuple(self.aggregations)):
            ranges = [r for r in saved[1] if r[1] < n_rows and r[3] < n_columns]
            self.table_view.select_ranges(ranges)
            self._save_selection()

    def _renamed(self, result: PivotResult) -> list[str]:
        """The chosen columns, and "Aggregate", that have another name in an output,
        because one of its other columns has the same name."""
        chosen = [var.name for var in (self.row_feature, self.col_feature) if var is not None]
        pairs = [
            *zip((chosen[0], "Aggregate"), result.pivot.domain.attributes, strict=False),
            *zip(dict.fromkeys(chosen), result.grouped_data.domain.attributes, strict=False),
        ]
        return list(dict.fromkeys(name for name, var in pairs if var.name != name))

    def replot(self) -> None:
        """Show the last result's table, or nothing without one."""
        self.table_view.clear()
        if self.result is not None and self.result.pivot:
            columns = self.col_feature or self.row_feature
            self.table_view.show_result(columns.name, self.row_feature.name, self.result)

    # ------------------------------------------------------------------
    # Selection and outputs

    def _cells_selected(self) -> None:
        if self.up_to_date:
            self._save_selection()
            self.commit.deferred()

    def _save_selection(self) -> None:
        ranges = self.table_view.ranges()
        self.selection = ()
        if ranges:
            self.selection = (self.result.info.n_rows, ranges, tuple(self.aggregations))

    def _conditions(self) -> list[Values]:
        """The rows of the cloud table that each range of selected cells is made of."""
        result, conditions = self.result, []
        chosen = result.rows.attributes[COLUMN_VALUES]
        for first, last, start, end in self.selection[1]:
            values = result.pivot.X[first : last + 1, 0]
            values = np.unique(values[np.isfinite(values)]).tolist()
            if not values:
                continue
            if self.row_feature.is_discrete:
                condition = [FilterDiscrete(self.row_feature, values)]
            else:
                between = FilterContinuous.Between
                condition = [FilterContinuous(self.row_feature, between, values[0], values[-1])]
            if self.col_feature is not None:  # else any cell stands for the row's value
                condition.append(FilterDiscrete(self.col_feature, chosen[start : end + 1]))
            conditions.append(Values(condition))
        return conditions

    def selected_table(self) -> Table | None:
        """The rows of the selected cells ("Filtered Data")."""
        if self.result is None or self.result.pivot is None or not self.selection:
            return None
        conditions = self._conditions()
        return Values(conditions, conjunction=False)(self.data) if conditions else None

    def output_tables(self) -> list[tuple[Output, Table | None]]:
        result = self.result or PivotResult(None)
        return [
            (self.Outputs.grouped_data, result.grouped_data),
            (self.Outputs.pivot_table, result.pivot_table),
            (self.Outputs.filtered_data, self.selected_table()),
        ]

    def send_report(self) -> None:
        """The chosen columns and the table."""
        self.report_items((
            ("Row feature", self.row_feature),
            ("Column feature", self.col_feature),
            ("Value feature", self.val_feature),
        ))  # fmt: skip
        if self.result is not None and self.result.pivot:
            self.report_table("", self.table_view)


def _pivot_result(
    data: Table, recipe: PivotTable, grouped: GroupedData, task: CloudTask
) -> PivotResult:
    """The machine's pivot table and the outputs made from it, in the worker thread."""
    task.set_status("Computing the pivot table of all rows")
    info = task.client.table_info(task.resolve(data))
    table = task.preprocessed(data, recipe)
    rows = all_rows(task, task.resolve(table), table.ref.n_rows)
    if len(rows.domain.attributes) < 3:  # too many values, or none
        return PivotResult(info, rows=rows, too_many=" ".join(table.messages))
    n_functions = len(rows.domain.attributes[1].values)
    without_totals = WithoutTotals(n_functions)
    pivot = without_totals(rows)
    n_pairs = len(pivot) // max(1, n_functions)
    if grouped.columns is not None:
        n_pairs *= len(pivot.domain.attributes) - 2
    return PivotResult(
        info,
        rows=rows,
        n_functions=n_functions,
        pivot=pivot,
        pivot_table=recorded(table, without_totals, pivot.domain, len(pivot)),
        grouped_data=recorded(
            data, grouped, grouped.domain(data.domain), n_pairs if n_functions else None
        ),
    )


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudPivotTable).run()
