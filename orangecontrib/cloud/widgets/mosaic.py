"""Where the cells and the names of a mosaic are, as in Orange's Mosaic Display.

The first column divides the square from left to right, by the number of rows with each of
its values. The second one divides each of these parts from the bottom up, by the number of
its rows with each value, the third one again from left to right, and the fourth one from
the bottom up. Between the parts is an empty space, wider for the first columns. A part
without rows isn't divided further.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

__all__ = ["SPACING", "Mosaic", "Part", "Square", "expected_rows"]

#: Pixels between the parts of the last column; twice as many for the one before, ...
SPACING = 4


class Square(NamedTuple):
    """A rectangle by its edges."""

    left: float
    right: float
    top: float
    bottom: float


class Part(NamedTuple):
    """A value of a column along a side of the mosaic: its place among the column's
    values, and where its cells begin and end."""

    code: int
    start: float
    stop: float


def _parts(low: float, high: float, counts: Sequence[int], space: float) -> list[tuple]:
    """Divide the pixels from ``low`` to ``high`` by ``counts``, with ``space`` between."""
    n_spaces = len(counts) - 1
    whole = high - low - space * n_spaces
    if whole <= 0 and n_spaces:  # no room for the parts: only the spaces
        whole, space = 0, (high - low) / n_spaces
    total = sum(counts)
    shares = np.cumsum([0, *counts]) / total if total else np.linspace(0, 1, len(counts) + 1)
    edges = (low + whole * shares).tolist()
    return [
        (edge + i * space, stop + i * space)
        for i, (edge, stop) in enumerate(zip(edges, edges[1:], strict=False))
    ]


@dataclass(eq=False)
class Mosaic:
    """The cells of ``counts``, the rows with each combination of values (the last place of
    each dimension: a missing value), in ``square``. ``orders`` has the order in which
    each column's values are drawn, by their places."""

    counts: np.ndarray
    orders: list[list[int]]
    square: Square

    def __post_init__(self):
        n_columns = self.counts.ndim
        #: The rows with the first 0, 1, ... columns' values, whatever the others' are.
        self.totals = [
            self.counts.sum(axis=tuple(range(depth, n_columns)))[(slice(-1),) * depth]
            for depth in range(n_columns + 1)
        ]
        #: The cells: the places of their values (of the first columns only, for a part
        #: without rows), and their edges.
        self.cells: list[tuple[tuple[int, ...], Square]] = []
        #: The values of each column, along the bottom, the left, the top and the right.
        self.sides: list[list[Part]] = [[] for _ in range(n_columns)]
        self._best: list[tuple | None] = [None] * n_columns
        self._divide((), (), self.square)

    def _divide(self, codes: tuple[int, ...], places: tuple[int, ...], edges: Square) -> None:
        """Add the cells of a part: that of the values ``codes``, whose places in the drawing
        order are ``places``."""
        depth = len(codes)
        if depth == len(self.sides) or not self.totals[depth][codes]:
            self.cells.append((codes, _visible(edges)))
            return
        across = depth % 2 == 0
        # From the bottom up is from the last value to the first one.
        order = self.orders[depth] if across else self.orders[depth][::-1]
        counts = [int(self.totals[depth + 1][(*codes, code)]) for code in order]
        space = SPACING * (len(self.sides) - depth)
        low, high = (edges.left, edges.right) if across else (edges.top, edges.bottom)
        parts = _parts(low, high, counts, space)
        self._name_side(codes, places, [Part(c, *p) for c, p in zip(order, parts, strict=True)])
        for place, (code, (start, stop)) in enumerate(zip(order, parts, strict=True)):
            part = (
                edges._replace(left=start, right=stop)
                if across
                else edges._replace(top=start, bottom=stop)
            )
            self._divide((*codes, code), (*places, place), part)

    def _name_side(self, codes: tuple[int, ...], places: tuple[int, ...], parts: list) -> None:
        """Put a column's names along the cells that this part is divided into, if they are
        the best place for them. The second column's go to the left of the first part with
        rows. For the others there is a choice, and the largest part has the most room (in
        Orange, the names often overlap in the first one): on top, the widest one, and at
        the right, the highest one of those that end there."""
        depth, rows = len(codes), [self.totals[i][codes[:i]] for i in range(len(codes) + 1)]
        rank = places
        if depth == 2:
            rank = (-rows[1], *places)
        elif depth == 3:
            rank = (-places[0], -rows[2], places[1], -places[2])
        if self._best[depth] is None or rank < self._best[depth]:
            self._best[depth] = rank
            some = self.totals[depth + 1].reshape(-1, len(parts)).sum(axis=0)
            self.sides[depth] = [part for part in parts if some[part.code]]


def _visible(edges: Square) -> Square:
    """The cell, at least a pixel wide and high, as in Orange."""
    left, right, top, bottom = edges
    right += left == right
    bottom += top == bottom
    return Square(left, right, top, bottom + (right - left + bottom - top == 2))


def expected_rows(counts: np.ndarray) -> np.ndarray:
    """The rows that each cell would have if the columns were independent, as in Orange:
    from the rows with each value, and those that have a value of the first column."""
    n_columns = counts.ndim
    shares = [
        counts.sum(axis=tuple(other for other in range(n_columns) if other != i))[:-1]
        for i in range(n_columns)
    ]
    n_rows = shares[0].sum()
    expected = np.asarray(float(n_rows))
    for share in shares:
        expected = np.multiply.outer(expected, share / n_rows if n_rows else 0 * share)
    return expected
