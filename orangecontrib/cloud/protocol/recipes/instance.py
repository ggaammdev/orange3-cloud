"""A new row with given values (Cloud Create Instance): :class:`CreatedInstance` is the
row alone, and :class:`WithInstance` the table with the row below its own.

As in Orange's Create Instance, a new meta column says where each row is from, and a
table that has such a column from another Create Instance keeps that one. Orange marks
the column with its widget's class, which the machine can't import (it needs Qt), so the
recipe marks its own with a text, :data:`MARK`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.recipes.new_rows import new_row_ids

__all__ = ["CREATED", "MARK", "SOURCE_NAME", "CreatedInstance", "WithInstance"]

#: The attribute of the column that says where a row is from, and its value.
SOURCE_LABEL, MARK = "__source_widget", "Cloud Create Instance"
SOURCE_NAME = "Source ID"
#: The name of the new row's table.
CREATED = "created"


class CreatedInstance(Preprocess):
    """A table with one row, which has the ``values`` (by the columns' names: a number,
    a category's index, or a text), and none in the other columns."""

    def __init__(self, values: Mapping[str, float | str]):
        self.values = dict(values)

    def result_bytes(self, data: Table) -> int:
        """One row."""
        return 8 * (len(data.domain.variables) + len(data.domain.metas))

    def domain(self, domain: Domain) -> Domain:
        """The result's columns."""
        return domain

    def __call__(self, data: Table) -> Table:
        """The row."""
        domain = data.domain
        row = Table.from_domain(domain, 1)
        with row.unlocked():
            row.X[:] = np.nan
            row.Y[:] = np.nan
            for i, var in enumerate(domain.metas):
                row.metas[:, i] = var.Unknown if var.is_string else np.nan
            for name, value in self.values.items():
                row[:, name] = value
        row.name = CREATED
        row.ids = new_row_ids(self, data, 1)
        return row


class WithInstance(Preprocess):
    """The rows of the table and the row that ``instance`` makes, which is the same row,
    with the same ID, as in its own table. ``name`` is the table's, for the new column
    that says where a row is from."""

    def __init__(self, instance: CreatedInstance, name: str):
        self.instance = instance
        self.name = name

    def result_bytes(self, data: Table) -> int:
        """The new table, and its metas once more while it is made."""
        return array_bytes(data) + 8 * len(data) * (2 * len(data.domain.metas) + 4)

    def _source(self, domain: Domain) -> tuple[Variable, bool]:
        """The column that says where a row is from, and whether it is a new one."""
        for var in domain.variables + domain.metas:
            mark = var.attributes.get(SOURCE_LABEL)
            if mark == MARK or getattr(mark, "__name__", "") == "OWCreateInstance":
                return var, False
        # Orange's gives the values the same names if the table is called "created".
        values = (self.name, get_unique_names([self.name], CREATED))
        var = DiscreteVariable(get_unique_names(domain, SOURCE_NAME), values=values)
        var.attributes[SOURCE_LABEL] = MARK
        return var, True

    def domain(self, domain: Domain) -> Domain:
        """The result's columns."""
        source, new = self._source(domain)
        metas = (*domain.metas, source) if new else domain.metas
        return Domain(domain.attributes, domain.class_vars, metas)

    def __call__(self, data: Table) -> Table:
        """``data`` with the row below."""
        source, new = self._source(data.domain)
        row = self.instance(data)
        if data.has_weights():
            with row.unlocked_reference():
                row.W = np.ones(1)
        tables = [data, row]
        if new:
            domain = self.domain(data.domain)
            tables = [_with_meta(table, domain, float(i)) for i, table in enumerate(tables)]
        else:
            with row.unlocked():
                row[:, source.name] = 1.0
        result = Table.concatenate(tables)
        result.name = data.name
        return result


def _with_meta(table: Table, domain: Domain, value: float) -> Table:
    """``table`` with a last meta column more, which has the ``value`` in each row."""
    column = np.full((len(table), 1), value, dtype=object)
    metas = table.metas
    if hasattr(metas, "tocsr"):  # sparse
        metas = metas.toarray()
    new = table[:]  # as for Concatenate: Table.from_numpy would change infinity
    new.domain = domain
    with new.unlocked_reference(new.metas):
        new.metas = np.hstack([metas, column])
    return new
