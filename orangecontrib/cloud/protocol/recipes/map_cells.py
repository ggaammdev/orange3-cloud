"""The outputs of Cloud Self-Organizing Map, as Orange's Self-Organizing Map gives them: the rows
in the selected cells, or all rows that are in the map, with columns for the selection, the cell
and how far the row is from it.

As with the outliers (:mod:`.outliers`), the recipe doesn't train the map. A ``som`` job has
trained it, and left on the machine in which cell each row is
(:class:`~orangecontrib.cloud.protocol.self_organizing_map.TrainedMap`, ten bytes per row). The
recipe names it by its ID, and has the selected cells. The new columns have no formula, as in the
other widgets like this: other data has missing values there.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import feature_bytes
from orangecontrib.cloud.protocol.recipes.found import UsesFound
from orangecontrib.cloud.protocol.recipes.selection import (
    as_slice,
    filled,
    meta_bytes,
    with_columns,
)
from orangecontrib.cloud.protocol.self_organizing_map import MapGrid

__all__ = ["MapRows"]


class MapRows(UsesFound, Preprocess):
    """The rows in the cells of ``groups``, pairs of a cell's number and its group (1, 2, ...),
    or with ``all_rows`` those in the map, with new columns: ``selected``, the name and values
    of one that has the group of each row, and Orange's four for its cell. ``codes`` has the
    index in these values for the groups 0 (not selected), 1, 2, ..."""

    GONE = (
        "The map is no longer known on the cloud machine. Train it again with Cloud "
        "Self-Organizing Map: press Start."
    )
    OTHER_ROWS = "The map was made of {:,} rows, but the table has {:,}."

    def __init__(
        self,
        found: Any,
        grid: MapGrid,
        groups: Iterable[tuple[int, int]],
        selected: tuple[str, tuple[str, ...], tuple[int, ...]],
        all_rows: bool,
    ):
        self.found, self.grid, self.all_rows = found, grid, all_rows
        self.groups = tuple((int(cell), int(group)) for cell, group in groups)
        self.name, self.values, self.codes = selected

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        names = ("som_cell", "som_row", "som_col", "som_error")
        cell, row, column, error = get_unique_names(domain, names)
        new = (
            DiscreteVariable(cell, values=tuple(self.grid.names())),
            ContinuousVariable(row, number_of_decimals=0),
            ContinuousVariable(column, number_of_decimals=0),
            ContinuousVariable(error),
        )
        domain = with_columns(domain, [(self.name, self.values)])
        return Domain(domain.attributes, domain.class_vars, (*domain.metas, *new))

    def _groups_of_rows(self, data: Table) -> tuple[np.ndarray, np.ndarray]:
        """The rows of the result, and the group of each."""
        cells = self.found_for(data).cells
        groups = np.zeros(self.grid.n_cells + 1, dtype=np.int32)
        for cell, group in self.groups:
            groups[cell] = group
        groups[-1] = 0  # that of the rows without a cell, whose number is -1
        of_rows = groups[cells]
        rows = np.flatnonzero(cells >= 0 if self.all_rows else of_rows)
        return rows, of_rows[rows]

    def result_bytes(self, data: Table) -> int:
        """The memory for the new array of the metas, for sparse features, and for the rows if
        some are left out."""
        rows, _ = self._groups_of_rows(data)
        needed = meta_bytes(data.domain, 5) + 8 * 7
        if len(rows) < len(data):
            domain = data.domain
            needed += 8 * (len(domain.variables) + len(domain.metas))
        return needed * len(rows) + feature_bytes(data) * len(rows) // max(1, len(data))

    def __call__(self, data: Table) -> Table:
        rows, groups = self._groups_of_rows(data)
        cells = self.found.cells[rows]
        columns, lines = (place[cells] + 1.0 for place in self.grid.places())
        codes = np.array(self.codes, dtype=float)[groups]
        new = [codes, cells, lines, columns, self.found.errors[rows]]
        kept = data[as_slice(rows)]
        return filled(kept, self.domain(data.domain), new)
