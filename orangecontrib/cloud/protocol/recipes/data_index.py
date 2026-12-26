"""Cloud Select by Data Index's recipe: the rows of a cloud table that are also
in another one.

Rows are compared by their IDs (Orange's ``Table.ids``), as in Orange's Select by
Data Index (``Orange/widgets/data/owselectbydataindex.py``). All tables that the
machine makes from one loaded table keep the IDs of its rows, and make them again
the same; every loaded table has IDs of its own ("Row IDs" in ``docs/dev.md``).
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np
from Orange.data import Domain, Table

from orangecontrib.cloud.protocol.memory import array_bytes, feature_bytes
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe
from orangecontrib.cloud.protocol.recipes.selection import as_slice, filled, with_columns

__all__ = ["NOTHING_SHARED", "ByDataIndex", "Rows"]

#: In ``messages`` of the matching rows when there are none.
NOTHING_SHARED = "Input tables do not share any instances."
#: Memory in bytes per row of both tables while their IDs are compared.
COMPARING_BYTES = 40


class Rows(IntEnum):
    """The outputs of Orange's widget."""

    MATCHING = 0
    UNMATCHED = 1
    ANNOTATED = 2  #: all rows, with a column "Selected"


class ByDataIndex(TablesRecipe):
    """The rows of the data that are in ``subset``, those that aren't, or all rows
    with a column that says which are. Without a ``subset``, none are."""

    widget = "Cloud Select by Data Index"

    def __init__(self, subset: OtherTable | None, rows: int):
        super().__init__("Data", () if subset is None else (subset,))
        self.rows = Rows(rows)
        self.messages: tuple[str, ...] = ()

    def domain(self, domain: Domain) -> Domain:
        """The result's domain for data with ``domain``."""
        if self.rows != Rows.ANNOTATED:
            return domain
        return with_columns(domain, [("Selected", ("No", "Yes"))])

    def _in_subset(self, data: Table) -> np.ndarray:
        """Whether each row of ``data`` is in the subset."""
        if not self.tables:
            return np.zeros(len(data), dtype=bool)
        return np.isin(data.ids, self.tables[0].ids)

    def result_bytes(self, data: Table) -> int:
        """The memory of the result and of comparing the IDs."""
        comparing = COMPARING_BYTES * (len(data) + sum(len(table) for table in self.tables))
        if self.rows == Rows.ANNOTATED:  # new metas or a target
            new = 8 * (len(data.domain.metas) + 2) * len(data)
            return comparing + new + feature_bytes(data)
        n_rows = np.count_nonzero(self._in_subset(data) == (self.rows == Rows.MATCHING))
        return comparing + int(array_bytes(data) * n_rows / max(1, len(data))) + 16 * n_rows

    def __call__(self, data: Table) -> Table:
        """The rows of ``data``, in their order."""
        chosen = self._in_subset(data)
        if self.rows == Rows.ANNOTATED:
            return filled(data, self.domain(data.domain), [chosen.astype(float)])
        if self.rows == Rows.MATCHING and self.tables and not chosen.any():
            self.messages = (NOTHING_SHARED,)
        return data[as_slice(np.flatnonzero(chosen == (self.rows == Rows.MATCHING)))]
