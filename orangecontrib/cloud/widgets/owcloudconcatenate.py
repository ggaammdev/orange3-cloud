"""Cloud Concatenate: Orange's Concatenate for cloud tables.

The options, their names and defaults, the texts and the report are those of
Orange's widget (``Orange/widgets/data/owconcatenate.py``, Orange 3.41,
GPL-3.0-or-later), which gives an empty local table for cloud tables. The
output is the first table with one more step, a recipe that names the other
ones (``Concatenate`` in ``protocol/recipes/concatenate.py``); the machine puts
the rows of all of them together. What depends only on the columns is known
here, so the widget's warnings, and its error for columns that don't match,
come from the input's columns.
"""

from __future__ import annotations

from functools import partial

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QFormLayout
from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, MultiInput, Output

from orangecontrib.cloud.data.remote_table import (
    LocalDataError,
    RemoteTable,
    other_table,
    preprocessed,
)
from orangecontrib.cloud.protocol.recipes.concatenate import (
    Concatenate,
    SourceColumn,
    merged_domain,
    same_types,
    without_formulas,
)
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.widgets.base import CloudTask, OWCloudBaseWidget

__all__ = ["OWCloudConcatenate"]


class OWCloudConcatenate(OWCloudBaseWidget):
    """Puts the rows of two or more cloud tables into one, on the machine."""

    name = "Cloud Concatenate"
    description = (
        "Concatenate (append) two or more cloud tables, as Orange's Concatenate "
        "does, all rows on the machine."
    )
    icon = "icons/CloudConcatenate.svg"
    priority = 29
    keywords = "cloud concatenate, append, join, extend"
    want_main_area = False
    resizing_enabled = False

    class Inputs:
        primary_data = Input(
            "Primary Data", Table, doc="The cloud table whose columns the output gets."
        )
        additional_data = MultiInput(
            "Additional Data", Table, default=True, doc="The cloud tables to put together."
        )

    class Outputs:
        data = Output("Data", Table, doc="The rows of all inputs, as a cloud table.")

    class Error(OWCloudBaseWidget.Error):
        incompatible_domains = Msg("Ignoring column names requires matching column types")

    class Warning(OWCloudBaseWidget.Warning):
        renamed_variables = Msg("Variables with duplicated names have been renamed.")
        unmergeable_attributes = Msg(
            "Some variables may not be concatenated correctly due to attributes difference ({})."
        )

    # Orange's Concatenate's settings, with its names.
    merge_type: int = Setting(0)
    append_source_column: bool = Setting(False)
    source_column_role: int = Setting(0)
    source_attr_name: str = Setting("Source ID")
    ignore_names: bool = Setting(False)
    ignore_compute_value: bool = Setting(False)
    auto_commit: bool = Setting(True)

    domain_opts = (
        "all variables that appear in input tables",
        "only variables that appear in all tables",
    )
    id_roles = ("Class attribute", "Attribute", "Meta attribute")

    def __init__(self):
        super().__init__()
        self.primary_data: Table | None = None
        self._more_data: list[Table | None] = []
        self.output: Table | None = None

        self.mergebox = gui.vBox(self.controlArea, "Variable Sets Merging")
        gui.widgetLabel(self.mergebox, "When there is no primary table, the output should contain")
        gui.radioButtons(
            gui.indentedBox(self.mergebox, 10),
            self,
            "merge_type",
            self.domain_opts,
            callback=self.commit.deferred,
        )
        label = gui.widgetLabel(
            self.mergebox,
            "The resulting table will have a class only if there "
            "is no conflict between input classes.",
        )
        label.setWordWrap(True)

        box = gui.vBox(self.controlArea, "Variable matching")
        gui.checkBox(
            box,
            self,
            "ignore_names",
            "Use column names from the primary table,\nand ignore names in other tables.",
            callback=self._ignore_names_changed,
            stateWhenDisabled=False,
        )
        gui.separator(self.controlArea)
        gui.checkBox(
            box,
            self,
            "ignore_compute_value",
            "Treat variables with the same name as the same variable,\n"
            "even if they are computed using different formulae.",
            callback=self.commit.deferred,
            stateWhenDisabled=False,
        )
        self._init_source_box()
        self._enable_controls()
        gui.auto_apply(self.buttonsArea, self, "auto_commit")

    def _init_source_box(self) -> None:
        box = gui.vBox(self.controlArea, "Source Identification")
        append = gui.checkBox(
            box,
            self,
            "append_source_column",
            "Append data source IDs",
            callback=self.commit.deferred,
        )
        ibox = gui.indentedBox(box, sep=gui.checkButtonOffsetHint(append))
        form = QFormLayout(
            spacing=8,
            labelAlignment=Qt.AlignmentFlag.AlignLeft,
            formAlignment=Qt.AlignmentFlag.AlignLeft,
            fieldGrowthPolicy=QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow,
        )
        form.addRow(
            "Feature name:",
            gui.lineEdit(
                ibox, self, "source_attr_name", valueType=str, callback=self.commit.deferred
            ),
        )
        form.addRow(
            "Place:",
            gui.comboBox(
                ibox,
                self,
                "source_column_role",
                items=self.id_roles,
                callback=self.commit.deferred,
            ),
        )
        ibox.layout().addLayout(form)
        left, top, right, _ = ibox.layout().getContentsMargins()
        ibox.layout().setContentsMargins(left, top, right, 4)
        append.disables.append(ibox)
        append.makeConsistent()

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.primary_data
    def set_primary_data(self, data: Table | None) -> None:
        """Receive the Primary Data input."""
        self.primary_data = data

    @Inputs.additional_data
    def set_more_data(self, index: int, data: Table | None) -> None:
        """Receive a new table on a link of the Additional Data input."""
        self._more_data[index] = data

    @Inputs.additional_data.insert
    def insert_more_data(self, index: int, data: Table | None) -> None:
        """Receive a table on a new link of the Additional Data input."""
        self._more_data.insert(index, data)

    @Inputs.additional_data.remove
    def remove_more_data(self, index: int) -> None:
        """A link of the Additional Data input is gone."""
        self._more_data.pop(index)

    def handleNewSignals(self) -> None:
        """Concatenate the new inputs."""
        self._enable_controls()
        self.cancel()
        self._send(None)
        self.commit.now()

    def on_cloud_connected(self) -> None:
        if self.output is None and self.task is None and self.input_tables:
            self.commit.now()

    @property
    def input_tables(self) -> list[tuple[str, Table]]:
        """The input tables in the order of the output's rows, each with the
        name of its input."""
        more = [("Additional Data", table) for table in self._more_data if table is not None]
        if self.primary_data is None:
            return more
        return [("Primary Data", self.primary_data), *more]

    # ------------------------------------------------------------------
    # Options

    def _enable_controls(self) -> None:
        """Which options have an effect with the inputs and the other options."""
        has_primary = self.primary_data is not None
        self.mergebox.setDisabled(has_primary)
        self.controls.ignore_names.setEnabled(has_primary)
        self.controls.ignore_compute_value.setDisabled(has_primary and self.ignore_names)

    def _ignore_names_changed(self) -> None:
        self.controls.ignore_compute_value.setDisabled(self.ignore_names)
        self.commit.deferred()

    def recipe(self, tables: list[OtherTable]) -> Concatenate:
        """The step that puts ``tables`` together, for the first one of them."""
        source = None
        if self.append_source_column:
            names = [table.table.name for table in tables]
            if len(names) != len(set(names)):
                names = [f"{name} ({i})" for i, name in enumerate(names)]
            source = SourceColumn(self.source_attr_name, self.source_column_role, tuple(names))
        return Concatenate(
            tables[1:],
            primary=self.primary_data is not None,
            merge_type=self.merge_type,
            ignore_names=self.ignore_names,
            ignore_compute_value=self.ignore_compute_value,
            source=source,
        )

    def _check_columns(self) -> bool:
        """Show Orange's warnings and its error about the tables' columns.
        False if the tables can't be put together."""
        domains = [table.domain for _, table in self.input_tables]
        if self.primary_data is not None:
            if self.ignore_names and not all(same_types(domains[0], d) for d in domains[1:]):
                self.Error.incompatible_domains()
                return False
            return True
        if self.ignore_compute_value:
            domains = without_formulas(domains)
        merged = merged_domain(domains, self.merge_type)
        self.Warning.renamed_variables(shown=merged.renamed)
        if merged.conflicting:
            self.Warning.unmergeable_attributes(", ".join(merged.conflicting))
        return True

    # ------------------------------------------------------------------
    # Running

    def _send(self, table: Table | None) -> None:
        self.output = table
        self.Outputs.data.send(table)

    @gui.deferred
    def commit(self) -> None:
        """Concatenate all rows on the machine and send the cloud table."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.incompatible_domains.clear()
        self.Warning.clear()
        inputs = self.input_tables
        try:
            tables = [other_table(table, name) for name, table in inputs]
        except LocalDataError as exc:
            self._send(None)
            self._show_error(self.Error.cloud_error, exc.message)
            return
        if not tables or not self._check_columns():
            self._send(None)
            return
        first = inputs[0][1]
        if len(tables) == 1 and not self.append_source_column:
            self._send(first)  # nothing to do
            return
        recipe = self.recipe(tables)
        handle = self.session.handle
        machine_id = handle.machine_id if handle is not None else None

        def work(task: CloudTask) -> RemoteTable:
            task.set_status("Concatenating all rows")
            return preprocessed(first, recipe, task.client, machine_id, task.wait_for_job)

        if not self.run_cloud(work, on_done=partial(self._concatenated, recipe)):
            self._send(None)  # not that of other options

    def _concatenated(self, recipe: Concatenate, output: RemoteTable) -> None:
        # Colors and labels that widgets here set on columns aren't on the machine.
        known, _ = recipe.columns([table.domain for _, table in self.input_tables])
        for var in output.domain.variables + output.domain.metas:
            if var.name in known:
                var.attributes.update(known[var.name].attributes)
        self._send(output)

    def on_exception(self, ex: Exception) -> None:
        self._send(None)
        super().on_exception(ex)

    def send_report(self) -> None:
        """Report the options, as Orange's widget."""
        if self.primary_data is not None:
            items = {"Domain": "from primary data"}
        else:
            items = {"Domain": self.domain_opts[self.merge_type]}
        if self.append_source_column:
            role = self.id_roles[self.source_column_role].lower()
            items["Source data ID"] = f"{self.source_attr_name} (as {role})"
        self.report_items(items)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudConcatenate).run()
