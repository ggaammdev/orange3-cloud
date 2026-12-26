"""The Local Outlier Factor of all rows of a table, as Orange's Outliers finds it with
scikit-learn, for many rows.

A row's factor compares the density of the rows around it, its ``k`` nearest ones, with the
densities around those. Nearly all the time goes into finding the nearest rows of each row
(:mod:`.nearest_rows`).

**As in Orange,** the factors that decide are those that scikit-learn gives for new rows
(``novelty=True``): each row then counts as the nearest one to itself. The threshold comes
from the factors without that. So fewer rows are outliers than the contamination says, and
with one or two neighbours hardly any. scikit-learn's documentation advises against it, but
other outliers than Orange's would surprise more.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.server.ops.nearest_rows import (
    NeighborSearch,
    all_pairs_bytes,
    search_bytes,
    without_itself,
)
from orangecontrib.cloud.server.ops.parallel import Report

__all__ = ["FEW_ROWS", "Factors", "bytes_needed"]

#: scikit-learn does all the work for so many rows, as in Orange, with the same result also
#: where rows are equally near.
FEW_ROWS = 10_000
#: How many neighbours' numbers are worked on at a time.
VALUES_AT_ONCE = 2**22
#: scikit-learn's: against a division by zero.
TINY = 1e-10


def bytes_needed(n_rows: int, n_neighbors: int, metric: str) -> float:
    """The memory for the nearest rows of each row, their distances and what follows
    (measured)."""
    if n_rows > FEW_ROWS:
        return search_bytes(n_rows, n_neighbors + 1) + 40 * n_rows
    return all_pairs_bytes(n_rows, metric) + 40 * n_rows * (n_neighbors + 1)


class Factors:
    """The local outlier factors of the rows of ``search``, and of others among them.
    scikit-learn gives them with the opposite sign, and so does this class."""

    def __init__(self, search: NeighborSearch, report: Report):
        self.search = search
        # One more than the neighbours: a row is also its own.
        self.nearest = search.way.nearest(search.X, search.k + 1, report)
        distances, rows = self.nearest
        parts = self._parts(len(rows))
        #: How far the kth neighbour is, the density around each row, and its factor if it
        #: isn't its own neighbour: scikit-learn's ``negative_outlier_factor_``.
        self.reach, self.densities, self.negative = (np.empty(len(rows)) for _ in range(3))
        for part in parts:
            self.reach[part] = without_itself(distances[part], rows[part], part.start)[0][:, -1]
        for part in parts:
            others = without_itself(distances[part], rows[part], part.start)
            self.densities[part] = self._density(*others)
        for part in parts:
            _, others = without_itself(distances[part], rows[part], part.start)
            self.negative[part] = self._compared(others, self.densities[part])

    def _parts(self, n_rows: int) -> list[slice]:
        step = max(1, VALUES_AT_ONCE // (self.search.k + 1))
        return [slice(start, start + step) for start in range(0, n_rows, step)]

    def _density(self, distances: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return 1.0 / (np.maximum(distances, self.reach[rows]).mean(axis=1) + TINY)

    def _compared(self, rows: np.ndarray, densities: np.ndarray) -> np.ndarray:
        return -np.mean(self.densities[rows] / densities[:, None], axis=1)

    def of(self, X: Any, report: Report) -> np.ndarray:
        """The factors of the rows ``X``. Those of ``search`` are among their own neighbours."""
        k = self.search.k
        if X is self.search.X:
            distances, rows = (found[:, :k] for found in self.nearest)
        else:
            distances, rows = self.search.way.nearest(X, k, report)
        negative = np.empty(len(rows))
        for part in self._parts(len(rows)):
            density = self._density(distances[part], rows[part])
            negative[part] = self._compared(rows[part], density)
        return negative
