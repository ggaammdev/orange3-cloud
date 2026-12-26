"""The recipe of Orange's Apply Domain with a cloud table as the template.

Apply Domain makes the columns of its Template Data from its Data, also those that a step learned
from the template: with the template's means, cut points or components. The user's computer
has only part of these formulas (``learned.py``), and the machine refuses formulas that come
from there (``server/ops/derive.py``), because Orange's own widgets learn them from the placeholder
row. So the recipe names the template's table, and the machine takes the formulas from its own.
"""

from __future__ import annotations

from typing import Any

from Orange.data import Domain, Table

from orangecontrib.cloud.protocol.memory import transform_bytes
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe

__all__ = ["TemplateColumns"]


class TemplateColumns(TablesRecipe):
    """The columns of the table ``template``, computed for the data. As in Orange, one that the
    data hasn't and that has no formula is missing in all rows."""

    widget = "Apply Domain"

    def __init__(self, template: Any):
        super().__init__("Data", [OtherTable("Template Data", template)])

    @property
    def new_domain(self) -> Domain:
        """The template's columns, on the machine."""
        return self.tables[0].domain

    def result_bytes(self, data: Table) -> int:
        """The memory of the result."""
        return transform_bytes(data, self.new_domain)

    def __call__(self, data: Table) -> Table:
        """All rows of ``data`` with the template's columns."""
        return data.transform(self.new_domain)
