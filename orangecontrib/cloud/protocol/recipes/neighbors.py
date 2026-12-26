"""The output of Cloud Neighbors: the rows that are nearest to the reference rows, as Orange's
Neighbors gives them (:class:`NeighborRows`).

The recipe doesn't compute the distances, because that can take many minutes. The
``neighbors`` job has left them on the machine for all rows
(:class:`~orangecontrib.cloud.protocol.neighbors.ReferenceDistances`), and the recipe picks
the nearest rows, for any number of them. The distances stay there until the widget has
others, so the machine can make the table again.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from Orange.data import ContinuousVariable, Domain, Table
from Orange.data.util import get_unique_names

from orangecontrib.cloud.protocol.recipes.found import UsesFound
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable, TablesRecipe
from orangecontrib.cloud.protocol.recipes.selection import as_slice, filled

__all__ = ["NeighborRows"]


class NeighborRows(UsesFound, TablesRecipe):
    """The ``limit`` rows that are nearest to the reference rows, or all of them if it is
    ``None``, the nearest first, with a new meta column that has the distance. After them come
    the rows of the ``reference`` table, if it is given."""

    widget = "Cloud Neighbors"
    GONE = (
        "The distances to the reference rows are no longer on the cloud machine. Compute them "
        "again with Cloud Neighbors."
    )
    OTHER_ROWS = "The distances are those of {:,} rows, but the table has {:,}."

    def __init__(self, found: Any, limit: int | None, reference: OtherTable | None = None):
        super().__init__("Data", () if reference is None else (reference,))
        self.found = found
        self.limit = limit

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        distance = ContinuousVariable(get_unique_names(domain, "distance"))
        return Domain(domain.attributes, domain.class_vars, (*domain.metas, distance))

    def result_bytes(self, data: Table) -> int:
        """The memory for picking the rows, for their values, and with the reference rows for
        a copy of them all."""
        found = self.found_for(data)
        n_rows = found.n_others if self.limit is None else min(self.limit, found.n_others)
        n_rows += sum(len(table) for table in self.tables)
        domain = data.domain
        metas = len(domain.metas) + 1
        numbers = sum(var.is_primitive() for var in domain.metas) + 1
        # Numbers next to text become Python's.
        per_row = 8 * (len(domain.variables) + metas) + (24 * numbers if numbers < metas else 0)
        return 40 * len(data) + n_rows * (1 + bool(self.tables)) * (per_row + 16)

    def __call__(self, data: Table) -> Table:
        found = self.found_for(data)
        rows = found.nearest(self.limit)
        domain = self.domain(data.domain)
        neighbors = filled(data[as_slice(rows)], domain, [found.distances[rows]])
        if not self.tables:
            return neighbors
        # First without the new column: the table may have one of that name.
        reference = self.tables[0].transform(data.domain)
        reference = filled(reference, domain, [np.full(len(reference), np.nan)])
        return Table.concatenate([neighbors, reference])
