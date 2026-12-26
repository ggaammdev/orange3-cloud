"""Cloud Split: Orange's Split for a cloud table.

The options, their names and defaults and the texts are those of Orange's widget
(``Orange/widgets/data/owsplit.py``, Orange 3.41, GPL-3.0-or-later). On a cloud
table it finds no values of a text column, because the placeholder row has none.
Here the step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.split.SplitColumn`) with the
options, and the machine finds the values on all rows. The new columns are
Orange's own. How many there are is known only on the machine, which refuses to
make more than fit in its memory.
"""

from __future__ import annotations

from AnyQt.QtCore import Qt
from Orange.data import DiscreteVariable, StringVariable, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.recipes.split import OutputType, SplitColumn
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget

__all__ = ["OWCloudSplit"]


def _has_spaces(var: Variable, delimiter: str) -> bool:
    """Whether a category of ``var`` has spaces next to a delimiter in it. Split
    leaves them out of the new columns' names, but then doesn't find the values."""
    parts = (part for value in var.values for part in value.split(delimiter))
    return any(part != part.strip() for part in parts)


class OWCloudSplit(OWCloudStepWidget):
    """Splits a column of a cloud table into a column for each value in it."""

    name = "Cloud Split"
    description = (
        "Split a text or categorical column of a cloud table into indicator "
        "columns, as Orange's Split does, with the values of all rows."
    )
    icon = "icons/CloudSplit.svg"
    category = sections.TRANSFORM
    priority = 700
    keywords = (
        "cloud split, text, columns, word, encoding, questionnaire, survey, term, counts, indicator"
    )
    working_text = "Splitting the column of all rows"

    class Warning(OWCloudBaseWidget.Warning):
        no_disc = Msg("Data contains only numeric variables.")
        spaces = Msg(
            "Some values of '{}' have spaces next to the delimiter. As in Orange, the new "
            "columns don't count these values. Include the space in the delimiter."
        )

    class Error(OWCloudBaseWidget.Error):
        no_delimiter = Msg("Enter a delimiter.")

    OutputLabels = ("Categorical (No, Yes)", "Numerical (0, 1)", "Counts")

    # Orange's Split's settings, with its names.
    settingsHandler = DomainContextHandler()
    attribute: Variable | None = ContextSetting(None)
    delimiter: str = ContextSetting(";")
    output_type: int = ContextSetting(int(OutputType.CATEGORICAL))
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        box = gui.vBox(self.controlArea, "Variable")
        gui.comboBox(
            box, self, "attribute", orientation=Qt.Orientation.Horizontal, searchable=True,
            callback=self.commit.deferred,
            model=DomainModel(valid_types=(StringVariable, DiscreteVariable)),
        )  # fmt: skip
        edit = gui.lineEdit(
            box, self, "delimiter", "Delimiter: ", orientation=Qt.Orientation.Horizontal,
            callback=self.commit.deferred, controlWidth=20,
        )  # fmt: skip
        edit.box.layout().addStretch(1)
        edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        gui.radioButtonsInBox(
            self.controlArea, self, "output_type", self.OutputLabels, box="Output Values",
            callback=self.commit.deferred,
        )  # fmt: skip
        gui.auto_apply(self.buttonsArea, self)

    def data_changed(self) -> None:
        """Offer the new data's text and categorical columns."""
        self.closeContext()
        model = self.controls.attribute.model()
        model.set_domain(self.data.domain if self.data is not None else None)
        self.attribute = model[0] if model else None
        if model:
            self.openContext(self.data)

    def check(self) -> bool:
        """Whether there is a column to split, and a delimiter."""
        if self.attribute is None:
            self.Warning.no_disc()
            return False
        if not self.delimiter:
            self.Error.no_delimiter()
            return False
        if self.attribute.is_discrete and _has_spaces(self.attribute, self.delimiter):
            self.Warning.spaces(self.attribute.name)
        return True

    def recipe(self) -> SplitColumn:
        """The step for the options."""
        return SplitColumn(self.attribute.name, self.delimiter, self.output_type)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSplit).run()
