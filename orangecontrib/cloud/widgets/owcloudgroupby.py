"""Cloud Group By: Orange's Group by for a cloud table.

The options, their names and defaults and the texts are those of Orange's widget
(``Orange/widgets/data/owgroupby.py``, Orange 3.41, GPL-3.0-or-later), which on a
cloud table aggregates the empty placeholder row and gives local data. The step is a
recipe (:class:`~orangecontrib.cloud.protocol.recipes.group_by.GroupBy`) with the
group columns and the names of each column's aggregations, and the machine finds the
groups and aggregates all rows.
"""

from __future__ import annotations

from functools import partial

from AnyQt.QtCore import Qt
from AnyQt.QtGui import QStandardItem, QStandardItemModel
from AnyQt.QtWidgets import QCheckBox, QGridLayout, QHeaderView, QTableView
from Orange.data import Variable
from Orange.widgets import gui
from Orange.widgets.data.owgroupby import AggregateListViewSearch
from Orange.widgets.settings import ContextSetting, DomainContextHandler, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview

from orangecontrib.cloud.protocol.recipes.group_by import (
    AGGREGATIONS,
    GroupBy,
    default_aggregations,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.step import OWCloudStepWidget

__all__ = ["OWCloudGroupBy"]

#: Aggregations below each other in the first two columns of boxes, as in Orange.
BOXES_IN_COLUMN = 6
#: Aggregations that the table names, before "and … more".
NAMES_SHOWN = 3


def _summary(names: list[str]) -> str:
    """A column's aggregations for the table, as in Orange's widget."""
    more = len(names) - NAMES_SHOWN
    return ", ".join(names[:NAMES_SHOWN]) + (f" and {more} more" if more > 0 else "")


class OWCloudGroupBy(OWCloudStepWidget):
    """Aggregates the values of each group of a cloud table's rows, on the machine."""

    name = "Cloud Group By"
    description = (
        "Compute means, sums, counts ... of the values in each group of rows of a "
        "cloud table, as Orange's Group by does, on the machine."
    )
    icon = "icons/CloudGroupBy.svg"
    category = sections.TRANSFORM
    priority = 1210
    keywords = "cloud group by, aggregate, mean, median, sum, count, mode, concatenate"
    want_main_area = True
    resizing_enabled = True
    working_text = "Aggregating all rows"

    # Orange's Group by's settings, with its names. The aggregations are lists, not
    # sets as there: Orange can't save sets as plain values.
    settingsHandler = DomainContextHandler()
    gb_attrs: list = ContextSetting([])
    aggregations: dict = ContextSetting({})
    auto_commit: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.gb_attrs_model = DomainModel(separators=False)
        gui.listView(
            self.controlArea, self, "gb_attrs", box="Group by", model=self.gb_attrs_model,
            viewType=AggregateListViewSearch, callback=self.commit.deferred,
            selectionMode=AggregateListViewSearch.SelectionMode.ExtendedSelection,
        )  # fmt: skip
        gui.auto_send(self.buttonsArea, self, "auto_commit")

        #: The columns with their aggregations: the columns of ``self.aggregations``.
        self.columns_model = QStandardItemModel(self)
        self.columns_view = view = QTableView()
        view.setModel(self.columns_model)
        view.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        view.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        view.selectionModel().selectionChanged.connect(self._update_boxes)
        view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        gui.vBox(self.mainArea, " ").layout().addWidget(view)

        grid = QGridLayout()
        gui.widgetBox(self.mainArea, orientation=grid, box="Aggregations")
        self.boxes: dict[str, QCheckBox] = {}
        for i, name in enumerate(AGGREGATIONS):
            self.boxes[name] = box = QCheckBox(name)
            box.clicked.connect(partial(self._box_clicked, name))
            column = min(i // BOXES_IN_COLUMN, 2)
            grid.addWidget(box, i - column * BOXES_IN_COLUMN, column)
        self._show_columns()

    # ------------------------------------------------------------------
    # The columns and their aggregations

    def data_changed(self) -> None:
        """Offer the new data's columns, with the first one or the last choice to
        group by, and the default or the last aggregations of each."""
        self.closeContext()
        domain = self.data.domain if self.data is not None else None
        self.gb_attrs_model.set_domain(domain)
        self.gb_attrs, self.aggregations = [], {}
        if domain is not None:
            self.openContext(domain)
        # Hidden columns can be in the context, but not in the list.
        chosen = [var for var in self.gb_attrs if var in self.gb_attrs_model]
        self.gb_attrs = chosen or self.gb_attrs_model[:1]
        columns = domain.variables + domain.metas if domain is not None else ()
        self.aggregations = {
            var: list(self.aggregations.get(var, default_aggregations(var))) for var in columns
        }
        self._show_columns()

    def _show_columns(self) -> None:
        self.columns_model.clear()
        self.columns_model.setHorizontalHeaderLabels(["Attributes", "Aggregations"])
        for var, names in self.aggregations.items():
            item = QStandardItem(gui.attributeIconDict[var], var.name)
            self.columns_model.appendRow([item, QStandardItem(_summary(names))])
        self._update_boxes()

    def _selected(self) -> dict[Variable, int]:
        """The columns selected in the table, with their rows there."""
        columns = list(self.aggregations)
        rows = [index.row() for index in self.columns_view.selectionModel().selectedRows()]
        return {columns[row]: row for row in rows}

    def _update_boxes(self) -> None:
        """Show which aggregations the selected columns can have, and whether all,
        some or none of them have it."""
        selected = self._selected()
        for name, box in self.boxes.items():
            box.setEnabled(any(type(var) in AGGREGATIONS[name].types for var in selected))
            having = sum(name in self.aggregations[var] for var in selected)
            state = Qt.CheckState.PartiallyChecked if having else Qt.CheckState.Unchecked
            box.setCheckState(Qt.CheckState.Checked if 0 < having == len(selected) else state)

    def _box_clicked(self, name: str) -> None:
        """Give the aggregation to all selected columns that can have it, or take it
        from them if they all have it, as Orange's boxes do."""
        types = AGGREGATIONS[name].types
        able = {var: row for var, row in self._selected().items() if type(var) in types}
        remove = all(name in self.aggregations[var] for var in able)
        for var, row in able.items():
            having = {*self.aggregations[var], name} - ({name} if remove else set())
            names = [other for other in AGGREGATIONS if other in having]
            self.aggregations[var] = names
            self.columns_model.item(row, 1).setText(_summary(names))
        self._update_boxes()
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The step

    def check(self) -> bool:
        """Whether the table has a column to group by."""
        return bool(self.gb_attrs)

    def recipe(self) -> GroupBy:
        """The step for the options."""
        aggregations = {var.name: names for var, names in self.aggregations.items()}
        return GroupBy([var.name for var in self.gb_attrs], aggregations)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudGroupBy).run()
