"""Cloud Create Instance: a row with a value for each column, on its own and below the
rows of the cloud table.

Its counterpart in Orange is Create Instance, whose list of columns and editors it uses.
The machine finds the medians, means, most frequent values and ranges of all rows (the
``basic`` statistics), and the widget sends the values as a step
(:mod:`~orangecontrib.cloud.protocol.recipes.instance`), so nothing is computed until
another widget needs the table. What differs from Orange's widget:

* the row is an output of its own too, so it can be predicted while the other output
  has it below the data;
* a numeric column whose values are close together is edited with more decimals than
  Orange shows for it, which would round its values to the same number.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
from AnyQt.QtCore import QModelIndex, QPoint, QSize, QSortFilterProxyModel, Qt
from AnyQt.QtWidgets import QAction, QLineEdit, QMenu, QTableView
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.data.owcreateinstance import (
    ValueRole,
    VariableDelegate,
    VariableItemModel,
    VariableRole,
    cont_random,
    disc_random,
)
from Orange.widgets.settings import Setting
from Orange.widgets.utils.itemmodels import TableModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.data.remote_table import (
    LOCAL_DATA,
    RemoteTable,
    is_cloud_table,
    recorded,
)
from orangecontrib.cloud.protocol.recipes.instance import CREATED, CreatedInstance, WithInstance
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudCreateInstance"]

#: The model's columns.
NAME, VALUE = 0, 1
#: A numeric column's range has at least this many steps of the last decimal shown.
STEPS = 100
#: The height of a row, in which each editor fits.
ROW_HEIGHT = 40

NAN = float("nan")


@dataclass(frozen=True)
class Numbers:
    """What is known about the values of a column."""

    low: float
    high: float
    median: float
    mean: float
    mode: float  #: of a categorical column
    known: bool  #: some rows have a value

    @classmethod
    def of(cls, stats: Mapping[str, float], n_rows: int, counts: Any) -> Numbers:
        """From the ``basic`` statistics of a column and, for a categorical one, the
        rows with each value. The ``mode`` of the former is Feature Statistics', which
        is missing if more rows have no value than any of them."""
        names = ("min", "max", "median", "mean")
        known = stats["missing"] < n_rows
        mode = float(np.argmax(counts)) if known and counts is not None else NAN
        return cls(*(float(stats[name]) for name in names), mode, known)

    def bounds(self) -> tuple[float, float]:
        """The ends of the slider, which infinite values can't be."""
        middle = self.median if math.isfinite(self.median) else 0.0
        low = self.low if math.isfinite(self.low) else middle - 1
        high = self.high if math.isfinite(self.high) else middle + 1
        return low, high


def _statistics(task: CloudTask, data: RemoteTable) -> dict[Variable, Numbers]:
    """In the worker thread: the numbers of each column, on all rows."""
    table_id, domain = task.resolve(data), data.domain
    stats = task.client.stats(table_id, StatsRequest(kind=StatsKind.BASIC))
    counts = {}
    categorical = [index for index in stats["columns"] if domain[index].is_discrete]
    if categorical:
        request = StatsRequest(kind=StatsKind.DISTRIBUTION, columns=categorical)
        counts = task.client.stats(table_id, request)["columns"]
    return {
        domain[index]: Numbers.of(column, stats["n_rows"], counts.get(index, {}).get("counts"))
        for index, column in stats["columns"].items()
    }


def _numbers_for(
    variables: Iterable[Variable], numbers: Mapping[Variable, Numbers]
) -> dict[Variable, Numbers]:
    """The ``numbers`` of a Reference's columns, for the ``variables`` of the same names.
    Their categories may be others, or in another order: the most frequent one counts by
    its name, and is missing if the variable doesn't have it."""
    columns = {var: var for var in numbers}
    found = {}
    for var in variables:
        column = columns.get(var)
        if column is None:
            continue
        found[var] = numbers[column]
        if var.is_discrete and not math.isnan(numbers[column].mode):
            name = column.values[int(numbers[column].mode)]
            mode = float(var.values.index(name)) if name in var.values else NAN
            found[var] = replace(numbers[column], mode=mode)
    return found


def _editable(var: Variable, numbers: Numbers) -> Variable:
    """``var``, with more decimals if its values need them to differ."""
    if not var.is_continuous or var.is_time:
        return var
    low, high = numbers.bounds()
    size = high - low or abs(high)
    if not size or size * 10**var.number_of_decimals >= STEPS:
        return var
    return var.copy(number_of_decimals=math.ceil(math.log10(STEPS) - math.log10(size)))


class _Columns(VariableItemModel):
    """Orange's list of the columns and their values, from the machine's numbers."""

    def fill(
        self, domain: Domain, numbers: Mapping[Variable, Numbers], saved: Mapping[str, Any]
    ) -> None:
        """The columns that have values, each with its value in ``saved`` or its median
        or most frequent one."""
        roles = (
            (TableModel.Attribute, domain.attributes),
            (TableModel.ClassVar, domain.class_vars),
            (TableModel.Meta, domain.metas),
        )
        for role, variables in roles:
            for var in variables:
                found = numbers[var]
                if var.is_primitive() and not found.known:
                    self.dataHasNanColumn.emit()
                    continue
                bounds = np.array(found.bounds() if var.is_primitive() else [])
                var = _editable(var, found)
                value = _default(var, found, "median")
                if var.name in saved and _fits(var, saved[var.name]):
                    value = NAN if saved[var.name] is None else saved[var.name]
                self._add_row(var, bounds, TableModel.ColorForRole.get(role), value)

    def rows(self) -> list[tuple[Variable, Any]]:
        """Each column and its value."""
        found = []
        for row in range(self.rowCount()):
            index = self.index(row, VALUE)
            found.append((self.data(index, VariableRole), self.data(index, ValueRole)))
        return found


def _fits(var: Variable, value: Any) -> bool:
    """Whether a saved value can be one of ``var``."""
    if var.is_string:
        return isinstance(value, str)
    if value is None:
        return True
    if not isinstance(value, (int, float)):
        return False
    return not var.is_discrete or 0 <= value < len(var.values)


def _default(var: Variable, numbers: Numbers, kind: str) -> float | str:
    """The value that the button ``kind`` gives a column."""
    if var.is_string:
        return ""
    if kind == "random":
        ends = np.array(numbers.bounds() if var.is_continuous else [numbers.low, numbers.high])
        value = float((cont_random if var.is_continuous else disc_random)(ends))
    elif var.is_discrete:
        return numbers.mode
    else:
        value = numbers.median if kind == "median" else numbers.mean
    # NumPy's rounding, as in Orange: Python's gives other values for a few halves.
    return float(np.round(value, var.number_of_decimals)) if var.is_continuous else value


def _plain(value: Any) -> float | str | None:
    """A value for the workflow file, which can't have NaN without a pickle, for which
    Orange warns when it opens the workflow."""
    if isinstance(value, str):
        return value
    return None if math.isnan(value) else float(value)


def _numbers_of_local(data: Table, variables: Iterable[Variable]) -> dict[Variable, Numbers]:
    """The numbers of a table on this computer."""
    found = {}
    for var in variables:
        if var not in data.domain or not var.is_primitive():
            continue
        values = data.get_column(var).astype(float)
        values = values[~np.isnan(values)]
        if not len(values):
            found[var] = Numbers(NAN, NAN, NAN, NAN, NAN, known=False)
            continue
        mode = float(np.bincount(values.astype(int)).argmax()) if var.is_discrete else NAN
        found[var] = Numbers(
            values.min(), values.max(), float(np.median(values)), values.mean(), mode, known=True
        )
    return found


class OWCloudCreateInstance(OWCloudBaseWidget):
    """Make a row with chosen values, alone and below a cloud table's rows."""

    name = "Cloud Create Instance"
    description = "Interactively create a data instance from a cloud table's columns."
    icon = "icons/CloudCreateInstance.svg"
    category = sections.TRANSFORM
    priority = 2310
    keywords = "cloud create instance, simulator, row, what if"
    want_main_area = False

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")
        reference = Input("Reference", Table, doc="Data with the values for the Input button.")

    class Outputs:
        data = Output("Data", Table, doc="The cloud table with the new row, or only the row.")
        instance = Output("Instance", Table, doc="The new row, as a cloud table.")

    class Information(OWCloudBaseWidget.Information):
        nans_removed = Msg("Variables with only missing values were removed from the list.")

    BUTTONS = ("Median", "Mean", "Random", "Input")

    #: The columns' values by name; ``None``: missing.
    values: dict[str, float | str | None] = Setting({}, schema_only=True)
    append_to_data: bool = Setting(True)
    auto_commit: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.data: RemoteTable | None = None
        self.reference: Table | None = None
        #: The machine's numbers for the columns of ``data`` (``None``: not known yet).
        self.numbers: dict[Variable, Numbers] | None = None
        self._new_data = False
        self._setting_several = False  #: values, which are sent together

        self.filter_edit = QLineEdit(placeholderText="Filter...", clearButtonEnabled=True)
        self.view = QTableView(
            sortingEnabled=True,
            contextMenuPolicy=Qt.ContextMenuPolicy.CustomContextMenu,
            selectionMode=QTableView.SelectionMode.NoSelection,
        )
        self.view.setItemDelegateForColumn(VALUE, VariableDelegate(self))
        self.view.verticalHeader().hide()
        self.view.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
        self.view.horizontalHeader().setStretchLastSection(True)
        self.view.horizontalHeader().setMaximumSectionSize(350)
        self.view.customContextMenuRequested.connect(self._show_menu)
        self.model = _Columns(self)
        self.model.setHorizontalHeaderLabels(["Variable", "Value"])
        self.model.dataChanged.connect(self._value_changed)
        self.model.dataHasNanColumn.connect(self.Information.nans_removed)
        self.proxy_model = QSortFilterProxyModel()
        self.proxy_model.setFilterKeyColumn(-1)
        self.proxy_model.setFilterCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.proxy_model.setSourceModel(self.model)
        self.filter_edit.textChanged.connect(
            lambda text: self.proxy_model.setFilterFixedString(text.strip())
        )
        self.view.setModel(self.proxy_model)

        box = gui.vBox(self.controlArea, box=True)
        box.layout().addWidget(self.filter_edit)
        box.layout().addWidget(self.view)
        row = gui.hBox(box)
        gui.rubber(row)
        for name in self.BUTTONS:
            action = partial(self.set_values, name.lower())
            gui.button(row, self, name, callback=action, autoDefault=False)
        gui.rubber(row)
        gui.checkBox(
            self.buttonsArea, self, "append_to_data", "Append this instance to input data",
            callback=self.commit.deferred,
        )  # fmt: skip
        gui.rubber(self.buttonsArea)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")
        self.settingsAboutToBePacked.connect(self._pack_values)

    # ------------------------------------------------------------------
    # Input

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data, self._new_data = data, True

    @Inputs.reference
    def set_reference(self, data: Table | None) -> None:
        """Receive the Reference input, for the Input button."""
        self.reference = data

    def handleNewSignals(self) -> None:
        """List the columns of new data."""
        if not self._new_data:
            return
        self._new_data = False
        self.cancel()
        self._clear_cloud_messages()
        self.numbers = None
        self._clear_list()
        self._send(None, None)
        if self.data is not None and not is_cloud_table(self.data):
            self.data = None
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
        self._look_at_data()

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self._look_at_data()

    def _look_at_data(self) -> None:
        if self.data is not None:
            data = self.data
            self.run_cloud(partial(self._work, data), on_done=self._show_columns)

    @staticmethod
    def _work(data: RemoteTable, task: CloudTask) -> dict[Variable, Numbers]:
        task.set_status("Computing on all rows on the machine")
        return _statistics(task, data)

    def _clear_list(self) -> None:
        self.Information.nans_removed.clear()
        self.model.removeRows(0, self.model.rowCount())

    def _show_columns(self, numbers: dict[Variable, Numbers]) -> None:
        self.numbers = numbers
        self._clear_list()
        self.model.fill(self.data.domain, numbers, self.values)
        self.values = {}  # for this data; other data starts from its own
        self.view.resizeColumnToContents(NAME)
        self.commit.now()

    # ------------------------------------------------------------------
    # The values

    def current_values(self) -> dict[str, float | str]:
        """The value of each listed column, by its name; NaN: missing."""
        return {var.name: value for var, value in self.model.rows()}

    def _pack_values(self) -> None:
        if self.numbers is not None:  # else the saved ones still wait for the machine
            self.values = {name: _plain(value) for name, value in self.current_values().items()}

    def set_values(self, kind: str, rows: list[int] | None = None) -> None:
        """Set the values of the visible columns, or those in ``rows`` of the model: the
        ``"median"``, ``"mean"`` or ``"random"`` ones, or those of the Reference
        (``"input"``: its means), as the buttons do."""
        if self.numbers is None:
            return
        if rows is None:
            proxy = self.proxy_model
            rows = [
                proxy.mapToSource(proxy.index(row, VALUE)).row() for row in range(proxy.rowCount())
            ]
        if kind != "input":
            self._set_from(self.numbers, kind, rows)
            return
        variables = [var for var, _ in self.model.rows()]
        if is_cloud_table(self.reference):
            self.run_cloud(
                partial(self._work, self.reference),
                on_done=lambda numbers: self._set_from(
                    _numbers_for(variables, numbers), "mean", rows
                ),
                once=True,
            )
        elif self.reference is not None:
            self._set_from(_numbers_of_local(self.reference, variables), "mean", rows)

    def _set_from(self, numbers: Mapping[Variable, Numbers], kind: str, rows: list[int]) -> None:
        self._setting_several = True
        try:
            for row in rows:
                index = self.model.index(row, VALUE)
                var = self.model.data(index, VariableRole)
                if var is not None and var in numbers:
                    self.model.setData(index, _default(var, numbers[var], kind), ValueRole)
        finally:
            self._setting_several = False
        self.commit.deferred()

    def _value_changed(self) -> None:
        if not self._setting_several:
            self.commit.deferred()

    def _show_menu(self, point: QPoint) -> None:
        index: QModelIndex = self.view.indexAt(point)
        if not index.isValid():
            return
        row = self.proxy_model.mapToSource(index).row()
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        for name in self.BUTTONS:
            action = QAction(name, menu)
            action.triggered.connect(partial(self._set_one, name.lower(), row))
            menu.addAction(action)
        menu.popup(self.view.viewport().mapToGlobal(point))

    def _set_one(self, kind: str, row: int, *_: Any) -> None:
        self.set_values(kind, [row])

    # ------------------------------------------------------------------
    # Output

    @gui.deferred
    def commit(self) -> None:
        """Send the row, and the table with it."""
        if self.data is None or self.numbers is None:
            self._send(None, None)
            return
        data = self.data
        values = {
            name: value
            for name, value in self.current_values().items()
            if isinstance(value, str) or not math.isnan(value)
        }
        created = CreatedInstance(values)
        row = recorded(data, created, created.domain(data.domain), 1)
        row = RemoteTable.placeholder(row.domain, replace(row.ref, name=CREATED), data.attributes)
        if self.append_to_data:
            appended = WithInstance(created, data.ref.name)
            n_rows = None if data.ref.n_rows is None else data.ref.n_rows + 1
            self._send(recorded(data, appended, appended.domain(data.domain), n_rows), row)
        else:
            self._send(row, row)

    def _send(self, data: RemoteTable | None, row: RemoteTable | None) -> None:
        self.Outputs.data.send(data)
        self.Outputs.instance.send(row)

    def send_report(self) -> None:
        """Report the columns and their values, as Orange's widget."""
        if self.numbers is None or self.data is None:
            return
        self.report_domain("Input", self.data.domain)
        items = [
            [f"{var.name}:", var.repr_val(value) if var.is_primitive() else value]
            for var, value in self.model.rows()
        ]
        self.report_table("Values", items)

    @staticmethod
    def sizeHint() -> QSize:
        return QSize(600, 550)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudCreateInstance).run()
