"""Cloud Melt: Orange's Melt for a cloud table.

The options, their names and defaults, the contexts and the texts are those of
Orange's widget (``Orange/widgets/data/owmelt.py``, Orange 3.41, GPL-3.0-or-later),
which on a cloud table melts the empty placeholder row. Here the step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.reshape.Melt`) with the options, and
the machine melts all rows.

Orange's widget offers the columns that have a different value in each row to name
the rows, and chooses one if it is the only one. Here the machine looks for them
(:func:`unique_columns`) before it melts, and the widget shows them.
"""

from __future__ import annotations

from typing import Any

from AnyQt.QtWidgets import QFormLayout
from Orange.data import DiscreteVariable, Domain, StringVariable, Table, Variable
from Orange.widgets import gui
from Orange.widgets.data.owmelt import MeltContextHandler
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import VariableListModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg
from orangewidget.report import bool_str

from orangecontrib.cloud.data.remote_table import RemoteTable, keep_attributes
from orangecontrib.cloud.protocol.recipes.reshape import Melt
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudMelt", "unique_columns"]

DEFAULT_ITEM_NAME = "item"
DEFAULT_VALUE_NAME = "value"


def _candidates(data: Table | None) -> list[Variable]:
    """The columns that could name the rows: text and categorical ones."""
    columns = data.domain.variables + data.domain.metas if data is not None else ()
    return [var for var in columns if isinstance(var, (DiscreteVariable, StringVariable))]


def unique_columns(task: CloudTask, data: RemoteTable) -> tuple[int, list[str]]:
    """The number of rows of ``data``, and the names of its text and categorical
    columns that have a different value in each of them."""
    indices = [data.domain.index(var) for var in _candidates(data)]
    request = StatsRequest(kind=StatsKind.UNIQUE, columns=indices)
    found = task.client.stats(task.resolve(data), request)
    return found["n_rows"], [data.domain[i].name for i in found["unique"]]


class OWCloudMelt(OWCloudStepWidget):
    """Makes a row of each value of a cloud table, on the machine."""

    name = "Cloud Melt"
    description = (
        "Convert a wide cloud table to a long one with a row for each value, as "
        "Orange's Melt does, all rows on the machine."
    )
    icon = "icons/CloudMelt.svg"
    category = sections.TRANSFORM
    priority = 2230
    keywords = "cloud melt, shopping list, wide, narrow, long, unpivot, reshape"
    working_text = "Melting all rows"

    class Error(OWCloudBaseWidget.Error):
        nothing_to_melt = Msg("No features to melt")

    class Information(OWCloudBaseWidget.Information):
        no_suitable_features = Msg(
            "No columns with unique values\n"
            "Only columns with unique values are useful for row identifiers."
        )

    # Orange's Melt's settings, with its names.
    settingsHandler = MeltContextHandler()
    idvar: Variable | None = ContextSetting(None)
    #: The columns that the machine found for ``idvar``.
    unique_names: list = ContextSetting([])
    only_numeric: bool = Setting(True)
    exclude_zeros: bool = Setting(False)
    item_var_name: str = Setting("")
    value_var_name: str = Setting("")
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        box = gui.widgetBox(self.controlArea, "Unique Row Identifier")
        self.idvar_model = VariableListModel([None], placeholder="Row number")
        gui.comboBox(
            box, self, "idvar", model=self.idvar_model, callback=self.commit.deferred,
            minimumContentsLength=16, tooltip="A column with identifier, like customer's id",
        )  # fmt: skip
        box = gui.widgetBox(self.controlArea, "Filter")
        gui.checkBox(
            box, self, "only_numeric", "Ignore non-numeric features",
            callback=self.commit.deferred,
        )  # fmt: skip
        gui.checkBox(
            box, self, "exclude_zeros", "Exclude zero values", callback=self.commit.deferred,
            tooltip="Besides missing values, also omit items with zero values",
        )  # fmt: skip
        form = QFormLayout()
        gui.widgetBox(self.controlArea, "Names for generated features", orientation=form)
        for label, setting, default in (
            ("Item:", "item_var_name", DEFAULT_ITEM_NAME),
            ("Value:", "value_var_name", DEFAULT_VALUE_NAME),
        ):
            edit = gui.lineEdit(
                None, self, setting, callback=self.commit.deferred,
                placeholderText=default, styleSheet="padding-left: 3px",
            )  # fmt: skip
            form.addRow(label, edit)
        gui.auto_apply(self.buttonsArea, self)

    # ------------------------------------------------------------------
    # The column that names the rows

    def data_changed(self) -> None:
        """Take the last choice for the new data's columns, until the machine has
        found which ones have a different value in each row."""
        self.closeContext()
        self.Information.clear()
        self.idvar, self.unique_names = None, []
        self.idvar_model[1:] = _candidates(self.data)
        if self.data is not None:
            self.openContext(self.idvar_model[1:])

    def _identifier(self, chosen: str | None, names: list[str]) -> str | None:
        """Which of the unique columns ``names`` to use: the one ``chosen``, also
        ``None`` if the same ones were offered then; else the only one, if there
        is only one, as Orange's widget (and its contexts) choose."""
        if chosen in names or names == self.unique_names:
            return chosen
        return names[0] if len(names) == 1 else None

    def on_partial_result(self, result: tuple[list[str], str | None]) -> None:
        """Offer the columns that the machine found, with the one that it uses."""
        names, chosen = result
        self.unique_names = names
        self.idvar_model[1:] = [self.data.domain[name] for name in names]
        self.idvar = None if chosen is None else self.data.domain[chosen]
        self.Information.no_suitable_features(shown=not names)

    # ------------------------------------------------------------------
    # The step

    def recipe(self) -> Melt:
        """The step for the options."""
        return Melt(
            None if self.idvar is None else self.idvar.name,
            item_name=self.item_var_name or DEFAULT_ITEM_NAME,
            value_name=self.value_var_name or DEFAULT_VALUE_NAME,
            only_numeric=self.only_numeric,
            exclude_zeros=self.exclude_zeros,
        )

    def compute(self, task: CloudTask, data: RemoteTable, recipe: Melt) -> RemoteTable | None:
        """The melted table, after finding out which columns can name its rows;
        ``None`` if there is nothing to melt."""
        n_rows, names = unique_columns(task, data)
        # ``unique_names`` isn't the user's: it changes here, or with new data.
        recipe.identifier = self._identifier(recipe.identifier, names)
        task.send_partial((names, recipe.identifier))
        if not n_rows or not recipe.columns(data.domain):
            return None
        table = task.preprocessed(data, recipe)
        if recipe.identifier is not None:  # its colors, which Orange's Color set here
            keep_attributes(table.domain, Domain([], None, [data.domain[recipe.identifier]]))
        return table

    def show_result(self, result: RemoteTable | None) -> None:
        """Send the table, or say why there is none."""
        if result is None and not self.recipe().columns(self.data.domain):
            self.Error.nothing_to_melt()
        self.send_output(result)

    def send_report(self) -> None:
        """Report the options and the result, as Orange's widget."""
        self.report_items(
            "Settings",
            (
                ("Row identifier", self.controls.idvar.currentText()),
                ("Ignore non-numeric features", bool_str(self.only_numeric)),
                ("Exclude zero values", bool_str(self.exclude_zeros)),
            ),
        )
        if self.output is not None:
            domain = self.output.domain
            items: tuple[tuple[str, Any], ...] = (
                ("Item column", domain.attributes[1].name),
                ("Value column", domain.class_var.name),
                ("Number of items", self.output.ref.n_rows),
            )
            self.report_items("Output", items)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudMelt).run()
