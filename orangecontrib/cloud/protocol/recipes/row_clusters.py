"""Clusters of rows that the machine found with k-means, for a heat map that draws a row
for each of them.

:class:`RowClusters` holds the clusters' centres, and what stands for missing values. A
row is in the cluster whose centre is the nearest, so the machine counts the rows that a
drawn row stands for, and finds them again when the user selects it, with the same few
numbers and the same arithmetic. Fitting k-means again wouldn't do: its threads add up
the same rows in another order each time, and a row may change sides.

:class:`InClusters` is the filter for the rows of some clusters, which a selection's
recipes take.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from Orange.data import Table
from scipy.spatial.distance import cdist

from orangecontrib.cloud.protocol.recipes.groups import Groups
from orangecontrib.cloud.protocol.recipes.selection import RowsFilter

__all__ = ["InClusters", "RowClusters"]

#: Numbers (values and distances) that each thread has in memory.
NUMBERS_AT_ONCE = 1_000_000


class RowClusters:
    """Clusters of rows by the numeric features ``columns`` (their names): ``centers`` has
    a row for each cluster, and ``averages`` what counts as the value of each column where
    a row has none."""

    def __init__(self, columns: Iterable[str], averages: np.ndarray, centers: np.ndarray):
        self.columns = tuple(columns)
        self.averages = np.array(averages, dtype=float)
        self.centers = np.array(centers, dtype=float)

    def __len__(self) -> int:
        return len(self.centers)

    def of(self, data: Table) -> np.ndarray:
        """The cluster of each row of ``data``; the first one of several equally near."""
        columns = [data.domain.index(name) for name in self.columns]
        clusters = np.empty(len(data), dtype=np.int32)
        n_rows = max(1, NUMBERS_AT_ONCE // (len(self) + len(columns)))

        def assign(start: int) -> None:
            values = data.X[start : start + n_rows][:, columns]
            values = values.toarray() if hasattr(values, "toarray") else values
            values = np.where(np.isfinite(values), values, self.averages)
            distances = cdist(values, self.centers, "sqeuclidean")
            clusters[start : start + n_rows] = distances.argmin(axis=1)

        with ThreadPoolExecutor(os.cpu_count()) as threads:
            for _ in threads.map(assign, range(0, len(data), n_rows)):
                pass
        return clusters


class InClusters(RowsFilter):
    """The rows in some of the ``clusters``: ``picked`` has their numbers, and the rows
    come in this order, those of a cluster in the table's."""

    def __init__(self, clusters: RowClusters, picked: Iterable[int]):
        super().__init__()
        self.clusters = clusters
        self.picked = tuple(int(number) for number in picked)

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``."""
        groups = Groups.of(self.clusters.of(data).astype(np.int16), len(self.clusters))
        rows = np.split(groups.rows, groups.starts[1:])
        return np.concatenate([np.empty(0, dtype=int), *(rows[i] for i in self.picked)])
