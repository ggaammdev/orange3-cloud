"""What a ``heat_map`` job gives, for a heat map to draw: :class:`HeatMap`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from orangecontrib.cloud.protocol.recipes.row_clusters import RowClusters

__all__ = ["HeatMap", "HeatMapPart"]


class HeatMapPart(NamedTuple):
    """A group of the drawn rows or columns."""

    #: The value of the column that splits the rows, by its index, or the group of
    #: columns, by its place in the request; ``None``: the rows without a value, or
    #: everything, when nothing is split.
    group: int | None
    #: The places in ``HeatMap.values`` of the group's rows or columns.
    items: np.ndarray
    #: Their hierarchical clustering as SciPy's linkage matrix, whose tree also gives
    #: their order; ``None`` without one.
    linkage: np.ndarray | None = None


@dataclass(eq=False)
class HeatMap:
    """The values that a heat map draws, and how it arranges them."""

    n_rows: int  #: the table's rows
    #: The columns drawn, as indices in the table's domain. K-means and the clustering of
    #: columns leave out those without any value.
    columns: list[int]
    #: A row for each drawn row, in the table's order or that of the clusters, and a column
    #: for each of ``columns``; NaN: missing. No rows if there are no values at all.
    values: np.ndarray
    rows: list[HeatMapPart] = field(default_factory=list)
    column_parts: list[HeatMapPart] = field(default_factory=list)
    #: The clusters that the drawn rows stand for, and how many rows each has; ``None`` if
    #: each drawn row is one of the table's.
    clusters: RowClusters | None = None
    counts: np.ndarray | None = None
    #: How many clusters that k-means was asked for have no rows. They are left out.
    empty_clusters: int = 0
    #: The clustering that was done (0, 1 or 2), and the most that the number of rows and of
    #: columns allows, as in Orange.
    row_clustering: int = 0
    column_clustering: int = 0
    most_row_clustering: int = 2
    most_column_clustering: int = 2
    #: The annotations of the drawn rows: texts, and values of the column that colours them
    #: (of a cluster: the mean, or the most frequent value).
    text: list[str] | None = None
    color: np.ndarray | None = None
