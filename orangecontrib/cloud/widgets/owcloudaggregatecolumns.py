"""Cloud Aggregate Columns: Orange's Aggregate Columns for a cloud table.

The options, their names and defaults, the texts and the report are those of
Orange's widget (``Orange/widgets/data/owaggregatecolumns.py``, Orange 3.41,
GPL-3.0-or-later), which on a cloud table computes with the empty placeholder row
and gives local data. The step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.aggregate.AggregatedColumn`) with
the columns' names and the operation, which the machine computes for all rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QButtonGroup, QComboBox, QRadioButton, QSizePolicy, QStyle
from Orange.data import ContinuousVariable, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.signals import AttributeList
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.protocol.recipes.aggregate import (
    OPERATIONS,
    AggregatedColumn,
    new_variable,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget

__all__ = ["OWCloudAggregateColumns"]


def _names(variables: Sequence[Variable], limit: int) -> str:
    """The columns' names for a message or the report, at most ``limit`` of them."""
    names = [f"'{var.name}'" for var in variables]
    if len(names) == 1:
        return names[0]
    last = f"{len(names) - limit} more" if len(names) > limit else names[-1]
    return f"{', '.join(names[: min(limit, len(names) - 1)])} and {last}"


class OWCloudAggregateColumns(OWCloudStepWidget):
    """Adds the sum, mean, ... of chosen columns to a cloud table, on the machine."""

    name = "Cloud Aggregate Columns"
    description = (
        "Compute a sum, maximum, minimum ... of selected columns of a cloud table, "
        "as Orange's Aggregate Columns does, for all rows on the machine."
    )
    icon = "icons/CloudAggregateColumns.svg"
    category = sections.TRANSFORM
    priority = 1200
    keywords = "cloud aggregate columns, aggregate, sum, product, max, min, mean, median, variance"
    resizing_enabled = True
    working_text = "Computing the new column for all rows"

    class Inputs(OWCloudStepWidget.Inputs):
        features = Input(
            "Features", AttributeList, doc="The columns to aggregate, instead of a choice here."
        )

    class Warning(OWCloudBaseWidget.Warning):
        discrete_features = Msg("Some input features are categorical:\n{}")
        missing_features = Msg("Some input features are missing:\n{}")

    #: Orange's ways to choose the columns.
    SelectAll, SelectAllAndMeta, InputFeatures, SelectManually = range(4)
    selection_labels = (
        "All",
        "All, including meta attributes",
        "Features from separate input signal",
        "Selected variables",
    )

    # Orange's Aggregate Columns' settings, with its names.
    settingsHandler = DomainContextHandler()
    variables: list = ContextSetting([])
    selection_method: int = Setting(SelectManually, schema_only=True)
    operation: str = ContextSetting("Sum")
    var_name: str = Setting("agg", schema_only=True)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        #: What the Features input got, ``None`` when nothing is connected.
        self.features: list[Variable] | None = None

        box = gui.vBox(self.controlArea, "Variable selection")
        self.selection_group = QButtonGroup(box)
        for i, label in enumerate(self.selection_labels):
            button = QRadioButton(label)
            self.selection_group.addButton(button, id=i)
            box.layout().addWidget(button)
        self.selection_group.idClicked.connect(self._selection_method_changed)

        self.variable_model = DomainModel(
            order=(DomainModel.ATTRIBUTES, DomainModel.METAS), valid_types=ContinuousVariable
        )
        metric = self.style().pixelMetric
        indent = metric(QStyle.PixelMetric.PM_ExclusiveIndicatorWidth) + metric(
            QStyle.PixelMetric.PM_RadioButtonLabelSpacing
        )
        var_list = gui.listView(
            gui.indentedBox(box, indent), self, "variables", model=self.variable_model,
            callback=self.commit.deferred,
        )  # fmt: skip
        var_list.setSelectionMode(var_list.SelectionMode.ExtendedSelection)

        box = gui.vBox(self.controlArea, box="Operation")
        self.operation_combo = QComboBox()
        for key, operation in OPERATIONS.items():
            self.operation_combo.addItem(operation.name, key)
        self.operation_combo.activated.connect(self._operation_changed)
        self.operation_combo.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
        box.layout().addWidget(self.operation_combo)
        gui.lineEdit(
            box, self, "var_name", label="Output variable name: ",
            orientation=Qt.Orientation.Horizontal, callback=self.commit.deferred,
        )  # fmt: skip
        gui.auto_apply(self.buttonsArea, self)
        self._update_controls()

    # ------------------------------------------------------------------
    # Inputs and controls

    @Inputs.features
    def set_features(self, features: AttributeList | None) -> None:
        """Receive the Features input."""
        self.features = None if features is None else list(features)

    def data_changed(self) -> None:
        """Offer the new data's numeric columns, with the last choice for such data."""
        self.closeContext()
        self.variables = []
        self.variable_model.set_domain(self.data.domain if self.data is not None else None)
        if self.data is not None:
            self.openContext(self.data)
        self._update_controls()

    def _update_controls(self) -> None:
        self.operation_combo.setCurrentText(OPERATIONS[self.operation].name)
        from_input = self.features is not None
        chosen = self.InputFeatures if from_input else self.selection_method
        for i, button in enumerate(self.selection_group.buttons()):
            button.setChecked(i == chosen)
            button.setEnabled((i == self.InputFeatures) == from_input)
        self.controls.variables.setEnabled(chosen == self.SelectManually)

    def _selection_method_changed(self, method: int) -> None:
        self.selection_method = method
        self._update_controls()
        self.commit.deferred()

    def _operation_changed(self, index: int) -> None:
        self.operation = self.operation_combo.itemData(index)
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The step

    def _chosen(self) -> list[Variable]:
        """The columns to aggregate."""
        domain = self.data.domain
        if self.features is not None:
            return [var for var in self.features if var.is_continuous and var in domain]
        if self.selection_method == self.SelectManually:
            return self.variables
        with_metas = self.selection_method == self.SelectAllAndMeta
        variables = chain(domain.attributes, domain.metas if with_metas else ())
        return [var for var in variables if var.is_continuous]

    def check(self) -> bool:
        """Name the columns of the Features input that can't be used."""
        features = self.features or []
        if categorical := [var for var in features if not var.is_continuous]:
            self.Warning.discrete_features(_names(categorical, 5))
        numeric = [var for var in features if var.is_continuous]
        if missing := [var for var in numeric if var not in self.data.domain]:
            self.Warning.missing_features(_names(missing, 5))
        return True

    def recipe(self) -> AggregatedColumn | None:
        """The step for the options; ``None`` without columns."""
        names = [var.name for var in self._chosen()]
        return AggregatedColumn(names, self.operation, self.var_name) if names else None

    def send_report(self) -> None:
        """Report the new column, as Orange's widget."""
        if self.data is None or not (variables := self._chosen()):
            return
        name = new_variable(self.data.domain, variables, self.operation, self.var_name).name
        text = f"'{name}' as {self.operation.lower()} of {_names(variables, 30)}"
        self.report_items((("Output:", text),))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudAggregateColumns).run()
