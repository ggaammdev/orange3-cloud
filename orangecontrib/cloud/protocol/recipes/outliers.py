"""The outputs of Cloud Outliers, as Orange's Outliers gives them: the rows that are outliers
or those that aren't (:class:`OutlierRows`), and all rows with a column that tells them
(:class:`OutlierColumns`).

The recipes don't find the outliers, because that can take many minutes, and with random
numbers it finds others each time. The ``outliers`` job has found them, and left on the
machine which rows they are (:class:`~orangecontrib.cloud.protocol.outliers.FoundOutliers`,
one byte for each row). The recipes name this object by its ID, and the machine puts it in
its place. It stays there until the widget has found others, so the machine can make the
tables again.

In Orange, the new columns' formulas have the fitted model, so other data transformed to the
table's columns gets its outliers. Here the columns have no formula: other data has missing
values there.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.outliers import FoundOutliers
from orangecontrib.cloud.protocol.recipes.selection import as_slice, filled

__all__ = ["OutlierColumns", "OutlierRows"]

NOT_THERE = (
    "Which rows are outliers is no longer known on the cloud machine. Find them again with "
    "Cloud Outliers."
)
OTHER_ROWS = "The outliers were found among {:,} rows, but the table has {:,}."


class _WithOutliers(Preprocess):
    """A step that needs the outliers which a job ``found``: the object's ID."""

    def __init__(self, found: Any):
        self.found = found

    def with_objects(self, objects: Mapping[str, Any]) -> _WithOutliers:
        """The same recipe with the outliers in the place of their ID, if they're still
        there: the table that it makes may be, and then nothing needs them."""
        if self.found not in objects:
            return self
        recipe = copy.copy(self)
        recipe.found = objects[self.found]
        return recipe

    def outliers_of(self, data: Table) -> FoundOutliers:
        """The outliers, if they are those of ``data``."""
        if isinstance(self.found, str):
            raise RecipeError(NOT_THERE)
        if len(self.found) != len(data):
            raise RecipeError(OTHER_ROWS.format(len(self.found), len(data)))
        return self.found


class OutlierRows(_WithOutliers):
    """The rows of the table that are ``outliers``, or those that aren't."""

    def __init__(self, found: Any, outliers: bool):
        super().__init__(found)
        self.outliers = outliers

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result: the same."""
        return domain

    def result_share(self, data: Table) -> float:
        """The rows of the result, as a share of the table's."""
        found = self.outliers_of(data)
        n_rows = found.n_outliers if self.outliers else len(found) - found.n_outliers
        return n_rows / max(1, len(found))

    def __call__(self, data: Table) -> Table:
        rows = np.flatnonzero(self.outliers_of(data).is_outlier == self.outliers)
        return data[as_slice(rows)]


class OutlierColumns(_WithOutliers):
    """The table with a new meta column that says of each row whether it is an outlier, and
    with ``distances`` another one with its squared Mahalanobis distance."""

    def __init__(self, found: Any, distances: bool = False):
        super().__init__(found)
        self.distances = distances

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        new = [DiscreteVariable(get_unique_names(domain, "Outlier"), values=("Yes", "No"))]
        if self.distances:
            new.append(ContinuousVariable(get_unique_names(domain, "Mahalanobis")))
        return Domain(domain.attributes, domain.class_vars, (*domain.metas, *new))

    def result_bytes(self, data: Table) -> int:
        """The memory for a new array of the metas: numbers next to text become Python's."""
        new, metas = 1 + self.distances, data.domain.metas
        numbers = sum(var.is_primitive() for var in metas) + new
        n_metas = len(metas) + new
        per_row = 8 * n_metas + (24 * numbers if numbers < n_metas else 0)
        return (per_row + 8 * new) * len(data)

    def __call__(self, data: Table) -> Table:
        found = self.outliers_of(data)
        columns = [np.where(found.is_outlier, 0.0, 1.0)]
        if self.distances:
            columns.append(found.mahalanobis)
        return filled(data, self.domain(data.domain), columns)
