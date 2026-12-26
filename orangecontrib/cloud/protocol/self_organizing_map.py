"""A self-organizing map of a table's rows: its cells (:class:`MapGrid`), what a ``som`` job of
Cloud Self-Organizing Map leaves on the machine for the recipe of the widget's outputs
(:class:`TrainedMap`, see :mod:`~orangecontrib.cloud.protocol.recipes.map_cells`), and what a
``som_colors`` job counts for drawing it (:class:`CellColors`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

__all__ = ["LARGEST_SIDE", "SMALLEST_SIDE", "CellColors", "MapGrid", "TrainedMap"]

#: How many cells a side of the map has, as Orange's widget offers it.
SMALLEST_SIDE, LARGEST_SIDE = 5, 100


class MapGrid(NamedTuple):
    """The cells of a map, numbered from 0, row by row from the top. In a hexagonal one, every
    other row is half a cell further to the right, and has one cell less."""

    size_x: int
    size_y: int
    hexagonal: bool

    @classmethod
    def for_rows(cls, n_rows: int, hexagonal: bool) -> MapGrid:
        """The map that Orange's widget proposes for a table with this many rows."""
        side = math.ceil(math.sqrt(5 * math.sqrt(n_rows)))
        side = min(max(side, SMALLEST_SIDE), LARGEST_SIDE)
        return cls(side, side, hexagonal)

    @property
    def n_cells(self) -> int:
        """How many cells there are."""
        return self.size_x * self.size_y - self.hexagonal * (self.size_y // 2)

    def number(self, x: Any, y: Any) -> Any:
        """The number of the cell in column ``x`` and row ``y``, both from 0; or of many."""
        return y * self.size_x + x - self.hexagonal * (y // 2)

    def places(self) -> tuple[np.ndarray, np.ndarray]:
        """The columns and the rows of all cells."""
        y, x = np.mgrid[: self.size_y, : self.size_x]
        there = x < self.size_x - self.hexagonal * (y % 2)
        return x[there], y[there]

    def names(self) -> list[str]:
        """Orange's names of the cells: r1c1, r1c2, ..."""
        return [f"r{y + 1}c{x + 1}" for x, y in np.column_stack(self.places()).tolist()]


@dataclass(frozen=True, eq=False)
class TrainedMap:
    """Where a map has each row of a table."""

    grid: MapGrid
    #: The number of each row's cell; -1 for a row with missing values, which has none.
    cells: np.ndarray
    #: The squared distance of each row from what its cell stands for; NaN without a cell.
    errors: np.ndarray

    def __len__(self) -> int:
        return len(self.cells)


@dataclass(frozen=True, eq=False)
class CellColors:
    """How many rows of each cell have each value of a column, or are in each of its bins."""

    #: The number of values or bins, which are also numbered from 0. The rows without a value
    #: count as one more. None at all: a numeric column without any value.
    n_values: int
    #: For each cell and value that rows have: the two numbers, and how many rows. In the
    #: order of the cells, and then of the values.
    cells: np.ndarray
    values: np.ndarray
    counts: np.ndarray
    #: The bins of a numeric column, as Orange's ``BinDefinition``.
    binning: Any = None

    def of(self, cell: int) -> np.ndarray:
        """How many rows of the ``cell`` have each value, and as the last one none."""
        counts = np.zeros(self.n_values + 1, dtype=int)
        part = slice(*np.searchsorted(self.cells, (cell, cell + 1)))
        counts[self.values[part]] = self.counts[part]
        return counts
