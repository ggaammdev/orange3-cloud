"""Cloud Impute: Orange's Impute for a cloud table.

The options, their names and defaults, the contexts and the texts are those of
Orange's widget (``Orange/widgets/data/owimpute.py``, Orange 3.41, GPL-3.0-or-later),
which on a cloud table learns from the empty placeholder row and gives local data.
Here the step is a recipe (:class:`~orangecontrib.cloud.protocol.recipes.impute.
ImputeColumns`) with the default method and the methods of single columns. The machine
fits them on all rows with Orange's own methods, so the columns take what they learned
to other data, as Orange's do.

One thing is different: the time of the fixed values is the one that a table then
shows. Orange's widget takes it for a time in the computer's time zone, and its tables
show times in UTC.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from AnyQt.QtCore import QDateTime, QModelIndex, Qt
from AnyQt.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListView,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from Orange.base import Learner
from Orange.preprocess.impute import BaseImputeMethod
from Orange.widgets import gui
from Orange.widgets.data.owimpute import (
    AsDefault,
    DisplayFormatDelegate,
    DisplayMethodRole,
    StateRole,
)
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.utils.spinbox import DoubleSpinBox
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg
from orangewidget.utils.listview import ListViewSearch

from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.recipes.impute import (
    SPARSE_MESSAGE,
    ImputeColumns,
    Method,
    State,
    make_method,
    variable_key,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget, RandomSeed

__all__ = ["OWCloudImpute"]

#: The range of the fixed numbers, as in Orange.
LOWEST, HIGHEST = np.finfo(float).min, np.finfo(float).max
AS_DEFAULT: State = (int(Method.AS_DEFAULT), ())


def _shown_time(seconds: int) -> QDateTime:
    """The time ``seconds`` as a table shows it (in UTC), for the time field."""
    utc = QDateTime.fromSecsSinceEpoch(int(seconds)).toUTC()
    return QDateTime(utc.date(), utc.time())


def _seconds(shown: QDateTime) -> int:
    """The other way round."""
    return shown.toSecsSinceEpoch() + shown.offsetFromUtc()


def _is_state(state: object) -> bool:
    """Whether a saved setting is a column's method."""
    return (
        isinstance(state, tuple)
        and len(state) == 2
        and isinstance(state[0], int)
        and isinstance(state[1], tuple)
        and 0 <= state[0] < len(Method)
    )


class OWCloudImpute(RandomSeed, OWCloudStepWidget):
    """Fills in the missing values of a cloud table, on the machine."""

    name = "Cloud Impute"
    description = (
        "Fill in the missing values of a cloud table, with a method for each column, as "
        "Orange's Impute does, learned from all rows on the machine."
    )
    icon = "icons/CloudImpute.svg"
    category = sections.TRANSFORM
    priority = 2110
    keywords = "cloud impute, substitute, missing, unknown, fill, average, most frequent"
    working_text = "Imputing missing values"

    class Inputs(OWCloudStepWidget.Inputs):
        learner = Input("Learner", Learner, doc="The learner for the model-based method.")

    class Error(OWCloudBaseWidget.Error):
        model_based_imputer_sparse = Msg(SPARSE_MESSAGE)

    class Warning(OWCloudBaseWidget.Warning):
        cant_handle_var = Msg("Default method can not handle {}")
        not_filled = Msg("{}")

    # Orange's Impute's settings, with its names.
    settingsHandler = DomainContextHandler()
    _default_method_index: int = Setting(int(Method.LEAVE))
    #: The methods of single columns, by :func:`variable_key`.
    _variable_imputation_state: dict = ContextSetting({})
    autocommit: bool = Setting(True)
    default_numeric_value: float = Setting(0.0)
    default_time: int = Setting(0)

    def __init__(self):
        super().__init__()
        self.learner: Learner | None = None
        self._init_default_method()
        self._init_columns()
        gui.auto_apply(self.buttonsArea, self, "autocommit")
        self._show_default_method()

    # ------------------------------------------------------------------
    # Controls (as in Orange's Impute)

    def _init_default_method(self) -> None:
        box = gui.vBox(self.controlArea, "Default Method")
        grid = QGridLayout()
        grid.setSpacing(8)
        box.layout().addLayout(grid)
        self.default_button_group = group = QButtonGroup(self)
        group.idClicked.connect(self.set_default_method)
        for i, method in enumerate(list(Method)[1:-1]):
            button = QRadioButton(make_method((method, ())).name)
            group.addButton(button, method)
            grid.addWidget(button, i % 3, i // 3)

        row = QHBoxLayout()
        box.layout().addLayout(row)
        button = QRadioButton("Fixed values; numeric variables:")
        group.addButton(button, Method.FIXED)
        row.addWidget(button)
        self.numeric_value_widget = DoubleSpinBox(
            minimum=LOWEST, maximum=HIGHEST, singleStep=0.1, value=self.default_numeric_value,
            alignment=Qt.AlignmentFlag.AlignRight,
        )  # fmt: skip
        self.numeric_value_widget.editingFinished.connect(self._numeric_value_edited)
        row.addWidget(self.numeric_value_widget)
        row.addWidget(QLabel(", time:"))
        self.time_widget = gui.DateTimeEditWCalendarTime(self)
        self.time_widget.setKeyboardTracking(False)
        self.time_widget.setContentsMargins(0, 0, 0, 0)
        self.time_widget.set_datetime(_shown_time(self.default_time))
        self.time_widget.dateTimeChanged.connect(self._time_edited)
        row.addWidget(self.time_widget)

    def _init_columns(self) -> None:
        box = gui.hBox(self.controlArea, "Individual Attribute Settings")
        self.varview = ListViewSearch(
            selectionMode=QListView.SelectionMode.ExtendedSelection, uniformItemSizes=True
        )
        self._delegate = DisplayFormatDelegate()  # the view doesn't own it
        self.varview.setItemDelegate(self._delegate)
        self.varmodel = VariableListModel(parent=self)
        self.varview.setModel(self.varmodel)
        self.varview.selectionModel().selectionChanged.connect(self._show_selected_methods)
        box.layout().addWidget(self.varview)

        self.methods_container = QWidget(enabled=False)
        methods = QVBoxLayout()
        methods.setContentsMargins(0, 0, 0, 0)
        self.methods_container.setLayout(methods)
        self.variable_button_group = group = QButtonGroup(self)
        for method in Method:
            button = QRadioButton(self._method((method, ())).name)
            group.addButton(button, method)
            methods.addWidget(button)
        group.idClicked.connect(self.set_method_for_selection)
        self.value_combo = QComboBox(
            minimumContentsLength=8,
            sizeAdjustPolicy=QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon,
            activated=self._value_selected,
        )
        self.value_double = DoubleSpinBox(
            editingFinished=self._value_selected, minimum=LOWEST, maximum=HIGHEST, singleStep=0.1
        )
        self.value_stack = QStackedWidget()
        self.value_stack.addWidget(self.value_combo)
        self.value_stack.addWidget(self.value_double)
        methods.addWidget(self.value_stack)

        self.reset_button = QPushButton(
            "Restore All to Default", enabled=False, default=False, autoDefault=False,
            clicked=self.reset_methods,
        )  # fmt: skip
        column = QVBoxLayout()
        column.addWidget(self.methods_container)
        column.addStretch(2)
        column.addWidget(self.reset_button)
        box.layout().addLayout(column)

    # ------------------------------------------------------------------
    # The default method

    def _default_state(self) -> State:
        method = self._default_method_index
        if method == Method.FIXED:
            return method, (self.default_numeric_value, self.default_time)
        return method, ()

    def _method(self, state: State) -> BaseImputeMethod:
        """Orange's method for ``state``, for its texts and the columns it can handle."""
        if state[0] == Method.AS_DEFAULT:
            method = AsDefault()
            method.method = make_method(self._default_state(), self.learner)
            return method
        if state == (Method.FIXED, ()):  # before there is a value
            return make_method((Method.FIXED, (0.0, 0)))
        return make_method(state, self.learner)

    def set_default_method(self, method: int) -> None:
        """The user chose another default method."""
        if method != self._default_method_index:
            self._default_method_index = int(method)
            self._show_default_method()
            self.commit.deferred()

    def _show_default_method(self) -> None:
        method = self._default_method_index
        self.default_button_group.button(method).setChecked(True)
        self.time_widget.setEnabled(method == Method.FIXED)
        self.numeric_value_widget.setEnabled(method == Method.FIXED)
        self._show_methods()

    def _numeric_value_edited(self) -> None:
        value = self.numeric_value_widget.value()
        if value != self.default_numeric_value:
            self.default_numeric_value = value
            self._default_value_changed()

    def _time_edited(self, shown: QDateTime) -> None:
        seconds = _seconds(shown)
        if seconds != self.default_time:
            self.default_time = seconds
            self._default_value_changed()

    def _default_value_changed(self) -> None:
        if self._default_method_index == Method.FIXED:
            self.commit.deferred()

    # ------------------------------------------------------------------
    # The methods of single columns: a state for each in ``varmodel``, or ``None``

    def _selected(self) -> list[QModelIndex]:
        return self.varview.selectionModel().selectedIndexes()

    def _rows(self) -> list[QModelIndex]:
        return [self.varmodel.index(row) for row in range(len(self.varmodel))]

    def _show_methods(self, indexes: Iterable[QModelIndex] | None = None) -> None:
        """Show the columns' methods in the list."""
        for index in self._rows() if indexes is None else indexes:
            method = self._method(index.data(StateRole) or AS_DEFAULT)
            self.varmodel.setData(index, method, DisplayMethodRole)

    def _show_selected_methods(self) -> None:
        """Show the selected columns' method, if they all have the same one, and which
        ones they can have."""
        indexes = self._selected()
        self.methods_container.setEnabled(bool(indexes))
        columns = [self.varmodel[index.row()] for index in indexes]
        states = {index.data(StateRole) or AS_DEFAULT for index in indexes}
        group, values = self.variable_button_group, ()
        if len(states) == 1:
            method, values = states.pop()
            group.button(method).setChecked(True)
        elif group.checkedButton() is not None:
            group.setExclusive(False)
            group.checkedButton().setChecked(False)
            group.setExclusive(True)
        for method in Method:
            can_handle = self._method((method, ())).supports_variable
            group.button(method).setEnabled(all(map(can_handle, columns)))

        # A fixed value is a number for numeric columns, a category for a single one.
        numeric = not any(var.is_discrete for var in columns)
        self.value_stack.setEnabled(numeric or len(columns) == 1)
        if numeric:
            self.value_stack.setCurrentWidget(self.value_double)
            if values:
                self.value_double.setValue(values[0])
        elif len(columns) == 1:
            self.value_stack.setCurrentWidget(self.value_combo)
            self.value_combo.clear()
            self.value_combo.addItems(columns[0].values)
            if values:
                self.value_combo.setCurrentIndex(values[0])
        else:
            group.button(Method.FIXED).setEnabled(False)

    def set_method_for_selection(self, method: int) -> None:
        """The user chose a method for the selected columns."""
        self._set_method(self._selected(), method)

    def _set_method(self, indexes: list[QModelIndex], method: int) -> None:
        if method == Method.AS_DEFAULT:
            state = None
        elif method != Method.FIXED:
            state = (int(method), ())
        elif self.value_stack.currentWidget() is self.value_combo:
            state = (int(method), (self.value_combo.currentIndex(),))
        else:
            state = (int(method), (self.value_double.value(),))
        for index in indexes:
            self.varmodel.setData(index, state, StateRole)
        self._show_methods(indexes)
        self.commit.deferred()

    def _value_selected(self) -> None:
        """The user changed the fixed value."""
        self.variable_button_group.button(Method.FIXED).setChecked(True)
        self.set_method_for_selection(Method.FIXED)

    def reset_methods(self) -> None:
        """Give all columns the default method."""
        self._set_method(self._rows(), Method.AS_DEFAULT)
        self.variable_button_group.button(Method.AS_DEFAULT).setChecked(True)

    def _states(self) -> dict[tuple[str, str], State]:
        """The methods of the columns that have their own."""
        pairs = zip(self.varmodel, self._rows(), strict=True)
        states = {variable_key(var): index.data(StateRole) for var, index in pairs}
        return {key: state for key, state in states.items() if state is not None}

    def storeSpecificSettings(self) -> None:  # noqa: N802 (Orange's name)
        """Put the columns' methods into the settings, before they are saved."""
        self._variable_imputation_state = self._states()
        super().storeSpecificSettings()

    # ------------------------------------------------------------------
    # Inputs

    @Inputs.learner
    def set_learner(self, learner: Learner | None) -> None:
        """Receive the Learner input: it becomes the default method, as in Orange."""
        self.learner = learner
        name = self._method((Method.MODEL, ())).name
        for group in (self.default_button_group, self.variable_button_group):
            group.button(Method.MODEL).setText(name)
        if learner is not None:
            self._default_method_index = int(Method.MODEL)
        self._show_default_method()

    def data_changed(self) -> None:
        """List the new data's columns, with the methods that they had last."""
        self.closeContext()
        self.varmodel[:] = []
        self._variable_imputation_state = {}
        if self.data is not None:
            self.varmodel[:] = self.data.domain.variables
            self.openContext(self.data.domain)
            for var, index in zip(self.varmodel, self._rows(), strict=True):
                state = self._variable_imputation_state.get(variable_key(var))
                if _is_state(state):
                    self.varmodel.setData(index, state, StateRole)
        self.reset_button.setEnabled(len(self.varmodel) > 0)
        self._show_methods()

    # ------------------------------------------------------------------
    # The step

    def recipe(self) -> ImputeColumns | None:
        """The step for the methods; ``None`` if they change nothing."""
        domain = self.data.domain
        recipe = ImputeColumns(self._default_state(), self._states(), self.learner)
        if not recipe.changes(domain):
            return None
        if not recipe.uses(Method.MODEL, domain):
            recipe.learner = None
        if recipe.uses(Method.RANDOM, domain):
            recipe.seed = self.draw_seed()
        unsupported = recipe.unsupported(domain)
        if unsupported:
            self.Warning.cant_handle_var(", ".join(f"'{name}'" for name in unsupported))
        return recipe

    def show_result(self, result: RemoteTable) -> None:
        """Send the table, with what only its data could tell."""
        for message in result.messages:
            if message == SPARSE_MESSAGE:
                self.Error.model_based_imputer_sparse()
            else:
                self.Warning.not_filled(message)
        self.send_output(result)

    def send_report(self) -> None:
        """Report the methods, as Orange's widget."""
        default = self._method(self._default_state()).name
        states = self._states()
        specific = [
            f"{var.name} ({self._method(states[variable_key(var)])})"
            for var in self.varmodel
            if variable_key(var) in states
        ]
        if specific:
            items = (("Default method", default), ("Specific imputers", ", ".join(specific)))
        else:
            items = (("Method", default),)
        self.report_items(items)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudImpute).run()
