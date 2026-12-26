"""The rows' principal components as columns of a cloud table (Cloud PCA).

:class:`ComponentColumns` makes both outputs of Orange's PCA: the table with the components
as new metas, and the one with the components as its only features. It holds the numbers
that the ``pca`` job found on all rows
(:class:`~orangecontrib.cloud.protocol.principal_components.PrincipalComponents`), only of
the components that the user chose, so the machine finds nothing again when it replays the
step, and another number of components needs no job. The new columns' formulas have the
numbers too: a model that was trained on them can predict from a table without them, and
columns with the same numbers are equal, also after a pickle.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from Orange.data import Domain, Table, Variable
from Orange.data.util import get_unique_names

from orangecontrib.cloud.protocol.principal_components import (
    PrincipalComponents,
    feature_values,
    numeric_features,
)
from orangecontrib.cloud.protocol.recipes.projected import ProjectedColumns

__all__ = ["ComponentColumns", "ComponentValues", "component_names"]

#: For how many rows Orange computes new columns at a time.
ROWS_AT_ONCE = 5000


def component_names(domain: Domain, components: PrincipalComponents) -> list[str]:
    """What Orange calls the components of a table with ``domain``: PC1, PC2, …, or all with
    a number if one of these names is taken."""
    features = numeric_features(domain)
    others = (*domain.class_vars, *domain.metas)
    names = [f"PC{i + 1}" for i in range(len(components))]
    for taken in ((features[i] for i in components.columns), domain.attributes):
        # Orange looks for each new name in all of these: 5 s with 30,000 columns.
        similar = [var.name for var in (*taken, *others) if var.name.startswith("PC")]
        names = get_unique_names(similar, names)
    return names


class ComponentValues:
    """The principal components of a table's rows, which the new columns share: Orange
    computes them once for all."""

    def __init__(self, variables: Iterable[Variable], components: PrincipalComponents):
        self.variables = tuple(variables)
        self.components = components

    def __call__(self, data: Table) -> np.ndarray:
        with np.errstate(invalid="ignore"):  # infinite values
            return self.components.of_rows(feature_values(data, self.variables))

    def __eq__(self, other: Any) -> bool:
        return (
            type(self) is type(other)
            and self.components == other.components
            and self.variables == other.variables
        )

    def __hash__(self) -> int:
        return hash((type(self), self.components))


class ComponentColumns(ProjectedColumns):
    """The table with a column named by ``names`` for each of the ``components`` of its
    rows: a new meta column, or with ``as_features`` a feature in the place of the table's.
    ``domain`` has the features that the components were found for."""

    def __init__(
        self,
        domain: Domain,
        components: PrincipalComponents,
        names: Iterable[str],
        as_features: bool = False,
    ):
        features = numeric_features(domain)
        variables = [features[i] for i in components.columns]
        self.coordinates = ComponentValues(variables, components)
        self.names = tuple(names)
        self.as_features = as_features

    def new_variables(self) -> tuple[Variable, ...]:
        """The components' columns, which say how much of the variance each explains."""
        new = super().new_variables()
        for var, ratio in zip(new, self.coordinates.components.variance_ratio, strict=True):
            var.attributes["variance"] = round(float(ratio), 6)
        return new

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        if self.as_features:
            return Domain(self.new_variables(), domain.class_vars, domain.metas)
        return super().domain(domain)

    def result_bytes(self, data: Table) -> int:
        """The memory for a new array of the metas or the features, and for the components
        and the rows' values while they are computed."""
        if hasattr(data.X, "tocsr"):  # with the places of the values, in several orders
            for_row = 60 * data.X.nnz // max(1, len(data))
        else:
            for_row = 2 * 8 * len(self.coordinates.variables)
        at_once = for_row * min(len(data), ROWS_AT_ONCE)
        if self.as_features:
            return 8 * 2 * len(self.names) * len(data) + at_once
        return super().result_bytes(data) + at_once
