"""Cloud Transpose: Orange's Transpose for a cloud table.

The options, their names and defaults and the texts are those of Orange's widget
(``Orange/widgets/data/owtranspose.py``, Orange 3.41, GPL-3.0-or-later), which on a
cloud table transposes the empty placeholder row. Here the step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.reshape.Transpose`) with the options,
and the machine transposes all rows with Orange's own ``Table.transpose``.

Every row becomes a column. The columns of a cloud table are on this computer too, and
Orange's widgets get slow with many thousands of them, so the widget has one more
option: the most rows that it takes.
"""

from __future__ import annotations

from Orange.data import ContinuousVariable, StringVariable, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg

from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol.recipes.reshape import MAX_TRANSPOSED_ROWS, Transpose
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget

__all__ = ["OWCloudTranspose"]

#: The widget's limit at first: Cloud Data Table and Cloud Feature Statistics show the
#: result after 2 s.
DEFAULT_MAX_ROWS = 5_000


class OWCloudTranspose(OWCloudStepWidget):
    """Turns the rows of a cloud table into columns, on the machine."""

    name = "Cloud Transpose"
    description = (
        "Turn the rows of a cloud table into columns and its columns into rows, as "
        "Orange's Transpose does, on the machine."
    )
    icon = "icons/CloudTranspose.svg"
    category = sections.TRANSFORM
    priority = 110
    keywords = "cloud transpose, rows, columns, turn, flip"
    working_text = "Transposing all rows"

    GENERIC, FROM_VAR = range(2)
    DEFAULT_PREFIX = "Feature"
    DEFAULT_COLUMN_NAME = "Column name"

    class Warning(OWCloudBaseWidget.Warning):
        duplicate_names = Msg("{}")
        discrete_attrs = Msg("Categorical features have been encoded as numbers.")

    # Orange's Transpose's settings, with its names, and the limit.
    settingsHandler = DomainContextHandler()
    feature_type: int = ContextSetting(GENERIC)
    feature_name: str = ContextSetting("")
    feature_names_column: Variable | None = ContextSetting(None)
    remove_redundant_inst: bool = ContextSetting(False)
    output_column_name: str = Setting("", schema_only=True)
    max_rows: int = Setting(DEFAULT_MAX_ROWS)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        box = gui.radioButtons(
            self.controlArea, self, "feature_type", box="Output column names",
            callback=self.commit.deferred,
        )  # fmt: skip
        button = gui.appendRadioButton(box, "Generic")
        edit = gui.lineEdit(
            gui.indentedBox(box, gui.checkButtonOffsetHint(button)), self, "feature_name",
            placeholderText="Type a prefix ...", toolTip="Custom feature name",
        )  # fmt: skip
        edit.editingFinished.connect(self._prefix_edited)
        self.meta_button = gui.appendRadioButton(box, "From column:")
        self.feature_model = DomainModel(
            valid_types=(ContinuousVariable, StringVariable), alphabetical=False
        )
        gui.comboBox(
            gui.indentedBox(box, gui.checkButtonOffsetHint(button)), self,
            "feature_names_column", contentsLength=12, searchable=True,
            callback=self._column_chosen, model=self.feature_model,
        )  # fmt: skip
        gui.checkBox(
            gui.indentedBox(box, gui.checkButtonOffsetHint(button)), self,
            "remove_redundant_inst", "Remove redundant instance",
            callback=self.commit.deferred,
        )  # fmt: skip
        box = gui.vBox(self.controlArea, "Name for column with original column names")
        gui.lineEdit(
            box, self, "output_column_name", placeholderText=self.DEFAULT_COLUMN_NAME,
            callback=self.commit.deferred,
        )  # fmt: skip
        gui.spin(
            self.controlArea, self, "max_rows", 1, MAX_TRANSPOSED_ROWS, step=1000,
            box="Limit", label="Most rows to transpose:", callback=self.commit.deferred,
            controlWidth=80,
            tooltip="Every row becomes a column, and Orange gets slow with very many columns",
        )  # fmt: skip
        gui.auto_apply(self.buttonsArea, self)
        self._offer_columns()

    # ------------------------------------------------------------------
    # The options

    def _prefix_edited(self) -> None:
        self.feature_type = self.GENERIC
        self.feature_name = self.feature_name.strip()
        self.commit.deferred()

    def _column_chosen(self) -> None:
        self.feature_type = self.FROM_VAR
        self.commit.deferred()

    def _offer_columns(self) -> None:
        """Offer the data's numeric and text columns for the names, and choose the
        first one."""
        self.feature_model.set_domain(self.data.domain if self.data is not None else None)
        self.meta_button.setEnabled(bool(self.feature_model))
        self.feature_names_column = self.feature_model[0] if self.feature_model else None
        self.feature_type = self.FROM_VAR if self.feature_model else self.GENERIC

    def data_changed(self) -> None:
        """Offer the new data's columns, with the last choice for them."""
        self.closeContext()
        self._offer_columns()
        if self.feature_model:  # without columns, a context would fit any data
            self.openContext(self.data)

    # ------------------------------------------------------------------
    # The step

    def check(self) -> bool:
        """Say so if categories become numbers."""
        self.Warning.discrete_attrs(shown=self.data.domain.has_discrete_attributes())
        return True

    def recipe(self) -> Transpose:
        """The step for the options."""
        column = self.feature_names_column if self.feature_type == self.FROM_VAR else None
        return Transpose(
            None if column is None else column.name,
            prefix=self.feature_name or self.DEFAULT_PREFIX,
            column_name=self.output_column_name or self.DEFAULT_COLUMN_NAME,
            remove_redundant=self.remove_redundant_inst,
            max_rows=self.max_rows,
        )

    def show_result(self, result: RemoteTable) -> None:
        """Send the table; nothing for data without rows, as in Orange. It keeps the
        old columns, as on the machine, so that it can be turned back also after
        Cloud Download."""
        for message in result.messages:
            self.Warning.duplicate_names(message)
        result.attributes["old_domain"] = self.data.domain
        self.send_output(result if result.domain.attributes else None)

    def send_report(self) -> None:
        """Report the names, as Orange's widget."""
        if self.feature_type == self.GENERIC:
            names = self.feature_name or self.DEFAULT_PREFIX
        else:
            names = f"from variable  '{self.feature_names_column}'"
        self.report_items("", [("Feature names", names)])


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudTranspose).run()
