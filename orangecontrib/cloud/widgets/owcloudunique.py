"""Cloud Unique: Orange's Unique for a cloud table.

The options, their names and defaults and the texts are those of Orange's widget
(``Orange/widgets/data/owunique.py``, Orange 3.41, GPL-3.0-or-later), which on a
cloud table chooses among the empty placeholder row and gives local data. The
step is a recipe (:class:`~orangecontrib.cloud.protocol.recipes.unique.UniqueRows`)
with the options, and the machine finds the groups on all rows. "Random instance"
draws a seed that stays in the workflow (:class:`~.step.RandomSeed`).
"""

from __future__ import annotations

from typing import Any

from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from orangewidget.utils.listview import ListViewFilter

from orangecontrib.cloud.protocol.recipes.unique import Keep, UniqueRows
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.step import OWCloudStepWidget, RandomSeed

__all__ = ["OWCloudUnique"]


class OWCloudUnique(RandomSeed, OWCloudStepWidget):
    """Keeps one row of each group of a cloud table's rows, on the machine."""

    name = "Cloud Unique"
    description = (
        "Keep one row of each group of rows with the same values in the chosen "
        "columns of a cloud table, as Orange's Unique does, on the machine."
    )
    icon = "icons/CloudUnique.svg"
    category = sections.TRANSFORM
    priority = 1120
    keywords = "cloud unique, distinct, remove, duplicates, filter"
    resizing_enabled = True
    working_text = "Finding the rows with the same values"

    #: Orange's options, and what they keep of each group.
    TIEBREAKERS = {
        "Last instance": Keep.LAST,
        "First instance": Keep.FIRST,
        "Middle instance": Keep.MIDDLE,
        "Random instance": Keep.RANDOM,
        "Discard non-unique instances": Keep.ONLY,
    }

    # Orange's Unique's settings, with its names.
    settingsHandler = DomainContextHandler()
    selected_vars: list = ContextSetting([])
    tiebreaker: str = Setting(next(iter(TIEBREAKERS)))
    autocommit: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.var_model = DomainModel(parent=self, order=DomainModel.MIXED)
        var_list = gui.listView(
            self.controlArea, self, "selected_vars", box="Group by", model=self.var_model,
            callback=self.commit.deferred, viewType=ListViewFilter,
        )  # fmt: skip
        var_list.setSelectionMode(var_list.SelectionMode.ExtendedSelection)
        gui.comboBox(
            self.controlArea, self, "tiebreaker", box=True,
            label="Instance to select in each group:", items=tuple(self.TIEBREAKERS),
            callback=self.commit.deferred, sendSelectedValue=True,
        )  # fmt: skip
        gui.auto_commit(self.buttonsArea, self, "autocommit", "Commit")

    def data_changed(self) -> None:
        """Offer the new data's columns, with all of them or the last choice selected."""
        self.closeContext()
        self.selected_vars = []
        self.var_model.set_domain(self.data.domain if self.data is not None else None)
        if self.data is not None:
            self.selected_vars = self.var_model[:]
            self.openContext(self.data.domain)

    def recipe(self) -> UniqueRows:
        """The step for the options. Without a selection, all columns count."""
        keep = self.TIEBREAKERS[self.tiebreaker]
        columns = [var.name for var in self.selected_vars or self.var_model]
        return UniqueRows(columns, keep, self.draw_seed() if keep == Keep.RANDOM else None)

    def show_result(self, result: Any) -> None:
        """Send the rows; nothing if none is left, as in Orange."""
        self.send_output(result if result.ref.n_rows else None)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudUnique).run()
