"""Looking at a distance matrix that stays on the machine (``/v1/distances/{id}``).

A matrix of 20,000 rows has 3.2 GB of distances, so only what is on the screen leaves the
machine: a page of them, or a picture of the whole matrix in which each cell is the average
of a block of distances. :class:`CellsRequest` asks for both, and :class:`MatrixCells`
answers. Items (rows or columns of the table) are named by their positions from 0, in the
order of the matrix, or in one that an ``order_distances`` job left on the machine, whose
tree is drawn from a :class:`TreeTop`. A ``select_distances`` job makes a smaller matrix, and a
``transform_distances`` job one with each distance changed in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

__all__ = [
    "ATTRIBUTE_NAMES",
    "MAX_CELLS",
    "MAX_ORDERED_LEAVES",
    "CellsRequest",
    "ItemLabels",
    "MatrixCells",
    "MatrixInfo",
    "OrderDistancesParams",
    "SelectDistancesParams",
    "TransformDistancesParams",
    "TreeTop",
    "n_blocks",
    "ordered_leaves_message",
    "second_matrix_too_large_message",
    "selection_too_large_message",
]

#: Most cells in one answer (8 MB): a picture of 1,000 x 1,000.
MAX_CELLS = 1_000_000
#: The only labels of distances between columns, as Orange's widgets call them.
ATTRIBUTE_NAMES = "Attribute names"

#: Most items whose clustering gets its leaves in the optimal order, as in Orange. That
#: took 8 s for 1,000 rows in ten groups, 35 s for 2,000 and 6 minutes for 4,000, and
#: nothing can stop it.
MAX_ORDERED_LEAVES = 2000


def ordered_leaves_message(n_items: int, axis: str) -> str:
    """Why the machine won't order the leaves of ``n_items`` rows or columns (``axis``)."""
    return (
        f"Clustering with ordered leaves is only for up to {MAX_ORDERED_LEAVES:,} {axis}, "
        f"because it takes too long for {n_items:,}. Choose Clustering, or no sorting."
    )


def selection_too_large_message(n_items: int, needed: int, free: int) -> str:
    """Why the machine won't copy the distances between ``n_items`` selected items."""
    gb = 1024**3
    return (
        f"The distances between the {n_items:,} selected items need {needed / gb:.1f} GB of "
        f"memory, but the cloud machine has {free / gb:.1f} GB free. Select fewer, or use a "
        "machine with more memory (Cloud settings…)."
    )


def second_matrix_too_large_message(n_items: int, axis: str, needed: int, free: int) -> str:
    """Why the machine won't make a second matrix for ``n_items`` rows or columns (``axis``)."""
    gb = 1024**3
    return (
        f"The transformed distances between {n_items:,} {axis} are a second matrix of "
        f"{needed / gb:.1f} GB, but the cloud machine can give it {free / gb:.1f} GB. Use a "
        f"machine with more memory (Cloud settings…) or fewer {axis}."
    )


def n_blocks(n_items: int, block: int) -> int:
    """The number of blocks of ``block`` items; the last one may have fewer."""
    return -(-n_items // block)


class MatrixInfo(BaseModel):
    """``GET /v1/distances/{id}``: what a widget has to know of all distances."""

    n_items: int
    axis: str  #: what was compared: "rows" or "columns"
    #: Whether it is square and symmetric, within the tolerance of Orange's
    #: ``DistMatrix.is_symmetric``.
    symmetric: bool
    #: The least and the largest distance, but for infinite ones.
    least: float
    largest: float
    #: Whether some distances are infinite, or so large that their sum is.
    infinite: bool = False
    #: Whether the distance of each item to itself is 0.
    zero_diagonal: bool
    #: The columns of the table that can label the rows, in Orange's order, or
    #: :data:`ATTRIBUTE_NAMES` between columns.
    label_columns: list[str] = Field(default_factory=list)
    #: The one that Orange's Distance Matrix shows first, if there is one.
    label: str | None = None


class CellsRequest(BaseModel):
    """``POST /v1/distances/{id}/cells``: some of the distances, or averages of them. The
    answer is a pickled :class:`MatrixCells`."""

    #: The positions of the rows and columns: the first one, and the one after the last.
    rows: tuple[int, int]
    columns: tuple[int, int]
    #: Each cell is the average of all distances in a block of this many rows and columns.
    #: The last ones may have fewer.
    block: int = Field(default=1, ge=1)
    #: The ID of an ``order_distances`` job's ``order``: the positions are in it.
    order: str | None = None
    #: Label the rows and columns by this one of :attr:`MatrixInfo.label_columns`, or by
    #: their numbers from 1 in the order of the matrix.
    labels: str | None = None
    numbers: bool = False

    @field_validator("rows", "columns")
    @classmethod
    def _a_range(cls, positions: tuple[int, int]) -> tuple[int, int]:
        if not 0 <= positions[0] <= positions[1]:
            raise ValueError("positions are the first one and the one after the last")
        return positions

    @model_validator(mode="after")
    def _fits_a_screen(self) -> CellsRequest:
        rows, columns = (n_blocks(b - a, self.block) for a, b in (self.rows, self.columns))
        if rows * columns > MAX_CELLS:
            raise ValueError(f"at most {MAX_CELLS:,} cells at once, not {rows * columns:,}")
        return self


@dataclass(eq=False)
class ItemLabels:
    """The labels of consecutive rows or columns."""

    #: A text for each. That of a block has those of its first items, and how many more it has.
    texts: list[str]
    #: The values that color single items, if the column has colors, and the least and the
    #: largest value of the whole column.
    values: np.ndarray | None = None
    span: tuple[float, float] | None = None


@dataclass(eq=False)
class MatrixCells:
    """The answer to a :class:`CellsRequest`: a row of ``cells`` for each row or block."""

    cells: np.ndarray
    row_labels: ItemLabels | None = None
    column_labels: ItemLabels | None = None


class OrderDistancesParams(BaseModel):
    """The ``params`` of an ``order_distances`` job."""

    #: Also put the leaves of the tree in the optimal order: neighbors are then as
    #: similar as the clustering lets them be. For up to :data:`MAX_ORDERED_LEAVES` items.
    ordered_leaves: bool = False
    #: The most merges in the :class:`TreeTop`.
    merges: int = Field(default=1000, ge=1, le=10_000)


class SelectDistancesParams(BaseModel):
    """The ``params`` of a ``select_distances`` job."""

    #: Ranges of the items' positions in the matrix, one after another: the first one, and
    #: the one after the last.
    ranges: list[tuple[int, int]] = Field(min_length=1)

    @field_validator("ranges")
    @classmethod
    def _one_after_another(cls, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        ends = [end for positions in ranges for end in positions]
        if ends[0] < 0 or any(a >= b for a, b in ranges) or ends != sorted(ends):
            raise ValueError("the ranges must have items and be one after another")
        return ranges


class TransformDistancesParams(BaseModel):
    """The ``params`` of a ``transform_distances`` job: the choices of Orange's Distance
    Transformation. The distances are normalized first and then inverted."""

    #: ``unit``: to the interval [0, 1]; ``symmetric``: to [-1, 1]; ``sigmoid``:
    #: 1 / (1 + exp(-X)).
    normalization: Literal["none", "unit", "symmetric", "sigmoid"] = "none"
    #: ``negative``: -X; ``one_minus``: 1 - X; ``largest_minus``: max(X) - X;
    #: ``reciprocal``: 1 / X.
    inversion: Literal["none", "negative", "one_minus", "largest_minus", "reciprocal"] = "none"


@dataclass(eq=False)
class TreeTop:
    """The highest merges of a hierarchical clustering, as lines to draw: a row or an
    element for each merge, the highest one last. Items are at 0.5, 1.5, ... in the order
    of the clustering."""

    centers: np.ndarray  #: where the two clusters are (their middle, as Orange draws them)
    children: np.ndarray  #: the heights of the two clusters; 0 for an item
    heights: np.ndarray  #: the heights of the merges
    n_items: int
