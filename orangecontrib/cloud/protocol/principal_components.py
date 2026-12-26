"""Principal components of a table's features, as the numbers that give each row's.

The machine finds them from all rows (the ``pca`` job, or a ``project`` job for the plane of
Cloud Linear Projection). They are all that anything needs afterwards: the widget's scree
plot and its table of components, and the step that adds the rows' components to the cloud
table (:mod:`~orangecontrib.cloud.protocol.recipes.components`), here and on the machine.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np
from Orange.data import Domain, Table, Variable
from Orange.preprocess.continuize import DomainContinuizer

__all__ = ["MAX_COMPONENTS", "PrincipalComponents", "feature_values", "numeric_features"]

#: The most components that Orange's PCA computes.
MAX_COMPONENTS = 100


def numeric_features(domain: Domain) -> tuple[Variable, ...]:
    """The columns that Orange's PCA computes with: the features of ``domain``, and for a
    categorical one a column of zeros and ones for each of its values (none if it has only
    one value)."""
    return DomainContinuizer()(domain).attributes


def feature_values(table: Table, variables: Iterable[Variable]) -> Any:
    """The rows' values of the ``variables`` from :func:`numeric_features`, sparse if the
    table's features are. Orange looks at the variables instead, and makes the values dense
    unless most are marked as sparse. Those of a ``.basket`` file aren't."""
    if hasattr(table.X, "tocsr"):
        variables = [var.copy() for var in variables]
        for var in variables:
            var.sparse = True
    return table.transform(Domain(variables)).X


@dataclass(frozen=True, eq=False)
class PrincipalComponents:
    """How the values of some columns give a row's principal components: a missing value is
    the column's mean, each value ``x`` becomes ``(x - mean) * factor``, and a component is
    their sum, multiplied by its row of ``loadings``. Those with the same numbers are equal."""

    #: Which columns these are: their places among the :func:`numeric_features`. The others
    #: have no values.
    columns: np.ndarray
    means: np.ndarray
    #: One over the standard deviation; 1 for a column that isn't normalized.
    factors: np.ndarray
    #: A row for each component, with a number per column.
    loadings: np.ndarray
    #: The share of the variance that each component explains, largest first. NaN: the data
    #: is constant.
    variance_ratio: np.ndarray
    #: Names the numbers.
    key: str = field(init=False, default="")

    def __post_init__(self) -> None:
        hashed = hashlib.sha256()
        for item in fields(self):
            if item.name != "key":
                array = np.ascontiguousarray(getattr(self, item.name))
                object.__setattr__(self, item.name, array)
                hashed.update(f"{item.name} {array.dtype} {array.shape}".encode())
                hashed.update(array)
        object.__setattr__(self, "key", hashed.hexdigest())

    def __len__(self) -> int:
        return len(self.loadings)

    def __eq__(self, other: Any) -> bool:
        return type(self) is type(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def first(self, n: int) -> PrincipalComponents:
        """Only the first ``n`` components."""
        return replace(self, loadings=self.loadings[:n], variance_ratio=self.variance_ratio[:n])

    def of_rows(self, X: Any) -> np.ndarray:
        """The components of rows, a row for each, from their values in the columns (a
        matrix, dense or sparse)."""
        weights = (self.loadings * self.factors).T
        if hasattr(X, "tocsr"):
            X = X.tocsr(copy=True)
            missing = np.isnan(X.data)
            X.data[missing] = self.means[X.indices[missing]]
            return np.asarray(X @ weights) - self.means @ weights
        X = X - self.means
        X[np.isnan(X)] = 0.0
        return X @ weights
