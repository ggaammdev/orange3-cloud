"""How far the rows of a table are from the nearest of some reference rows: what the
``neighbors`` job of Cloud Neighbors finds, and leaves on the machine for the recipe of the
widget's output (:mod:`~orangecontrib.cloud.protocol.recipes.neighbors`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ReferenceDistances"]


@dataclass(frozen=True, eq=False)
class ReferenceDistances:
    """A distance for each row of a table, by the rows' positions."""

    #: From the nearest reference row; NaN where the distance isn't defined.
    distances: np.ndarray
    #: Which rows are reference rows themselves, and so nobody's neighbors.
    is_reference: np.ndarray

    def __len__(self) -> int:
        return len(self.distances)

    @property
    def n_others(self) -> int:
        """How many rows can be neighbors."""
        return len(self) - int(np.count_nonzero(self.is_reference))

    def nearest(self, limit: int | None = None) -> np.ndarray:
        """The positions of the ``limit`` nearest rows, or of all, the nearest first. Rows
        at the same distance are in the table's order, and those without one come last."""
        rows = np.flatnonzero(~self.is_reference)
        distances = self.distances[rows]
        if limit is not None and 0 < limit < len(rows):
            farthest = np.partition(distances, limit - 1)[limit - 1]
            if not np.isnan(farthest):  # else all rows with a distance are among them
                near = distances <= farthest
                rows, distances = rows[near], distances[near]
        return rows[np.argsort(distances, kind="stable")[:limit]]
