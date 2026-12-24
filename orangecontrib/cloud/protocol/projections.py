"""Projections of rows into a plane (Linear Projection, Radviz, FreeViz) as a few numbers.

The machine finds them on all rows (the ``project`` job), and then they are all that
anything needs to place a row: the ``histogram2d`` and ``regions`` statistics, the steps
that add the coordinates to a table or select its rows
(:mod:`~orangecontrib.cloud.protocol.recipes.projected`), and the widget that draws the
anchors and lets the user move them. So all of them agree on where a row is.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

__all__ = ["Extent", "Projection", "circular_anchors", "extent"]


def circular_anchors(n: int) -> np.ndarray:
    """``n`` anchors around the unit circle, one per row, as Orange places them."""
    angles = [0, np.pi / 2][:n] if n < 3 else np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.cos(angles), np.sin(angles)])


@dataclass(frozen=True)
class Projection:
    """How the values of some columns give a row's coordinates: missing ones are filled in
    (if there is a ``fill``), each value ``x`` becomes ``(x - offset) * factor``, and a
    coordinate is their sum, multiplied by its row of ``components``."""

    #: For each coordinate (x and y, or only x), a number per column. Those of a column
    #: are where its anchor is.
    components: tuple[tuple[float, ...], ...]
    offsets: tuple[float, ...]
    factors: tuple[float, ...]
    fill: tuple[float, ...] | None = None
    #: Radviz divides by the sum of the row's values.
    by_sum: bool = False

    @classmethod
    def of(
        cls,
        anchors: np.ndarray,
        offsets: Iterable[float] | None = None,
        factors: Iterable[float] | None = None,
        **options: object,
    ) -> Projection:
        """The projection with these ``anchors``, one per row."""
        n = len(anchors)
        return cls(
            tuple(tuple(row) for row in np.asarray(anchors, dtype=float).T.tolist()),
            (0.0,) * n if offsets is None else tuple(float(x) for x in offsets),
            (1.0,) * n if factors is None else tuple(float(x) for x in factors),
            **options,
        )

    @property
    def anchors(self) -> np.ndarray:
        """Where each column's anchor is drawn. With only one coordinate, Orange draws
        that of the only column at 1."""
        if len(self.components) == 1:
            return np.array([[1.0, 0.0]])
        return np.array(self.components).T

    def with_anchors(self, anchors: np.ndarray) -> Projection:
        """The same projection with other anchors, one per row."""
        return replace(self, components=Projection.of(anchors).components)

    def coordinates(self, columns: Iterable[np.ndarray], n_rows: int) -> np.ndarray:
        """The coordinates of ``n_rows`` rows, a row for each, from the values in the
        projection's ``columns``, which are read one after the other. NaN: the row has a
        missing value."""
        result = np.zeros((len(self.components), n_rows))
        total = np.zeros(n_rows) if self.by_sum else None
        for i, column in enumerate(columns):
            values = np.asarray(column, dtype=float)
            if self.fill is not None:
                values = np.where(np.isnan(values), self.fill[i], values)
            with np.errstate(invalid="ignore"):  # infinite values
                values = (values - self.offsets[i]) * self.factors[i]
                for coordinate, component in zip(result, self.components, strict=True):
                    coordinate += component[i] * values
                if total is not None:
                    total += values
        if total is not None:
            # A row of zeros has no place. Orange leaves it to chance.
            with np.errstate(invalid="ignore"):
                result /= np.where(total == 0, 1.0, total)
        return result.T

    def plane(self, columns: Iterable[np.ndarray], n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """The coordinates x and y; y is 0 for a projection with only one."""
        coordinates = self.coordinates(columns, n_rows)
        x = coordinates[:, 0]
        return x, coordinates[:, 1] if coordinates.shape[1] > 1 else np.where(np.isnan(x), x, 0.0)


class Extent(NamedTuple):
    """Where the rows are that have a place: what a plot needs to scale them."""

    low: tuple[float, float]  #: of x and y
    high: tuple[float, float]
    mean: tuple[float, float]
    radius: float  #: the largest distance from the middle of the plane


def extent(x: np.ndarray, y: np.ndarray) -> Extent:
    """The :class:`Extent` of rows, of which there is at least one, without missing values."""
    return Extent(
        (float(x.min()), float(y.min())),
        (float(x.max()), float(y.max())),
        (float(x.mean()), float(y.mean())),
        float(np.hypot(x, y).max()),
    )
