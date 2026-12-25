"""Steps with a projection of the rows (:mod:`~orangecontrib.cloud.protocol.projections`):

* :class:`ProjectedColumns` adds the coordinates to a table, as Orange's Linear Projection,
  Radviz and FreeViz do to their outputs;
* :class:`InProjection` is a filter for the rows within a rectangle of the plane, which a
  selection's recipes take. It has the projection with which the user drew the rectangle, so
  its rows stay the same when the widget shows another one.

Both hold the projection's numbers, which the machine found on all rows, so the machine
finds nothing again when it replays them. The new columns' formulas have the numbers too
(:class:`Coordinates`): a model that was trained on them can predict from a table without
them, and columns with the same numbers are equal, also after a pickle.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from Orange.data import ContinuousVariable, Domain, Table, Variable
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess
from Orange.projection.base import ComputeValueProjector

from orangecontrib.cloud.protocol.projections import Projection
from orangecontrib.cloud.protocol.recipes.selection import RowsFilter

__all__ = ["Coordinates", "InProjection", "ProjectedColumns", "column_names"]


def _values(data: Table, var: Variable) -> np.ndarray:
    """The values of ``var`` for ``data``, a table that may not have it."""
    if var in data.domain or var.compute_value is not None:
        return data.get_column(var)
    return np.full(len(data), np.nan)


class Coordinates:
    """The coordinates of a table's rows, which the new columns share: Orange computes them
    once for both."""

    def __init__(self, variables: Iterable[Variable], projection: Projection):
        self.variables = tuple(variables)
        self.projection = projection

    def __call__(self, data: Table) -> np.ndarray:
        columns = (_values(data, var) for var in self.variables)
        return self.projection.coordinates(columns, len(data))

    def __eq__(self, other: Any) -> bool:
        return (
            type(self) is type(other)
            and self.variables == other.variables
            and self.projection == other.projection
        )

    def __hash__(self) -> int:
        return hash((type(self), self.variables, self.projection))


def column_names(domain: Domain, used: Domain, names: Sequence[str]) -> list[str]:
    """What Orange calls the new columns: ``names``, or with a number if one of them is
    taken in ``used``, the columns that it projects, and then in the table's ``domain``."""
    return get_unique_names(domain, get_unique_names(used, list(names)))


class ProjectedColumns(Preprocess):
    """The table with a new meta column for each coordinate of its rows."""

    def __init__(self, variables: Iterable[Variable], projection: Projection, names: Iterable[str]):
        self.coordinates = Coordinates(variables, projection)
        self.names = tuple(names)

    def new_variables(self) -> tuple[Variable, ...]:
        """The coordinates' columns."""
        return tuple(
            ContinuousVariable(
                name, compute_value=ComputeValueProjector(feature=i, transform=self.coordinates)
            )
            for i, name in enumerate(self.names)
        )

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        new = self.new_variables()
        return Domain(domain.attributes, domain.class_vars, domain.metas + new)

    def __call__(self, data: Table) -> Table:
        return data.transform(self.domain(data.domain))

    def result_bytes(self, data: Table) -> int:
        """The memory for a new array of the metas: numbers next to text become Python's."""
        n_metas = len(data.domain.metas) + len(self.names)
        numbers = sum(var.is_primitive() for var in data.domain.metas) + len(self.names)
        per_row = 8 * n_metas + (24 * numbers if numbers < n_metas else 0)
        return (per_row + 16 * len(self.names)) * len(data)


class InProjection(RowsFilter):
    """The rows that a projection of the columns ``variables`` puts between ``low`` and
    ``high`` (x and y), ends included."""

    def __init__(
        self,
        variables: Iterable[Variable],
        projection: Projection,
        low: tuple[float, float],
        high: tuple[float, float],
    ):
        super().__init__()
        self.coordinates = Coordinates(variables, projection)
        self.low, self.high = tuple(low), tuple(high)

    def indices(self, data: Table) -> np.ndarray:
        """The rows' indices in ``data``."""
        columns = (_values(data, var) for var in self.coordinates.variables)
        x, y = self.coordinates.projection.plane(columns, len(data))
        (x0, y0), (x1, y1) = self.low, self.high
        return np.flatnonzero((x0 <= x) & (x <= x1) & (y0 <= y) & (y <= y1))
