"""Which rows of a table are outliers: what the ``outliers`` job of Cloud Outliers finds, and
leaves on the machine for the recipes of the widget's outputs
(:mod:`~orangecontrib.cloud.protocol.recipes.outliers`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["FoundOutliers"]


@dataclass(frozen=True, eq=False)
class FoundOutliers:
    """The outliers of a table, by the positions of its rows."""

    #: For each row, whether it is an outlier.
    is_outlier: np.ndarray
    #: The rows' squared Mahalanobis distances from the centre, if the method has them.
    mahalanobis: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.is_outlier)

    @property
    def n_outliers(self) -> int:
        """How many rows are outliers."""
        return int(np.count_nonzero(self.is_outlier))
