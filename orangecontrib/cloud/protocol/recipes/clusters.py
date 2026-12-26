"""The outputs of Cloud DBSCAN and Cloud Louvain Clustering, as Orange's widgets give them: the
table with a column that says in which cluster each row is, and for DBSCAN another one that
says whether it is a core row.

As with the outliers (:mod:`.outliers`), the recipes don't find the clusters. A job has found
them, and left them on the machine
(:class:`~orangecontrib.cloud.protocol.clusters.FoundClusters`, a few bytes per row). The
recipes name this object by its ID. The new columns have no formula, as in Orange: other data
has missing values there.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import feature_bytes
from orangecontrib.cloud.protocol.recipes.found import UsesFound
from orangecontrib.cloud.protocol.recipes.selection import filled, meta_bytes

__all__ = ["CommunityColumn", "DensityColumns"]


class _ClusterColumns(UsesFound, Preprocess):
    """The table with new meta columns for the ``n_clusters`` clusters that a job ``found``."""

    OTHER_ROWS = "The clusters were found for {:,} rows, but the table has {:,}."
    #: The name of the column that says which rows are core rows, if there is one.
    core_name: str | None = None

    def __init__(self, found: Any, n_clusters: int):
        self.found, self.n_clusters = found, n_clusters

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        clusters = [f"C{i + 1}" for i in range(self.n_clusters)]
        for name, values in (("Cluster", clusters), (self.core_name, ("0", "1"))):
            if name is not None:
                var = DiscreteVariable(get_unique_names(domain, name), values=values)
                domain = Domain(domain.attributes, domain.class_vars, (*domain.metas, var))
        return domain

    def result_bytes(self, data: Table) -> int:
        """The memory for a new array of the metas, and for sparse features."""
        n_new = 1 if self.core_name is None else 2
        return (meta_bytes(data.domain, n_new) + 8 * n_new) * len(data) + feature_bytes(data)

    def __call__(self, data: Table) -> Table:
        found = self.found_for(data)
        columns = [np.where(found.labels < 0, np.nan, found.labels)]
        if self.core_name is not None:
            columns.append(found.is_core.astype(float))
        return filled(data, self.domain(data.domain), columns)


class DensityColumns(_ClusterColumns):
    """The clusters that Cloud DBSCAN found, and the core rows."""

    GONE = (
        "The clusters are no longer known on the cloud machine. Find them again with Cloud DBSCAN."
    )
    core_name = "DBSCAN Core"


class CommunityColumn(_ClusterColumns):
    """The clusters that Cloud Louvain Clustering found."""

    GONE = (
        "The clusters are no longer known on the cloud machine. Find them again with Cloud "
        "Louvain Clustering."
    )
