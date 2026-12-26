"""The clusters of a table's rows: what the ``dbscan`` and ``louvain`` jobs of Cloud DBSCAN and
Cloud Louvain Clustering find, and leave on the machine for the recipes of the widgets' outputs
(:mod:`~orangecontrib.cloud.protocol.recipes.clusters`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FoundClusters"]


@dataclass(frozen=True, eq=False)
class FoundClusters:
    """The clusters of a table, by the positions of its rows."""

    #: The number of each row's cluster, from 0; -1 for a row that is in none.
    labels: np.ndarray
    #: For each row, whether it is a core row, if the method has them.
    is_core: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.labels)
