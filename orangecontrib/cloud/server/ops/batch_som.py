"""Trains a self-organizing map with the batch algorithm, for the ``som`` job of Cloud
Self-Organizing Map.

Orange's algorithm moves the map a little for one row after the other, 200 times for each row.
That can't be shared among cores, and takes hours for a million rows. Kohonen's batch algorithm
(T. Kohonen, *Essentials of the self-organizing map*, Neural Networks 37, 2013) looks at all rows
in each pass: it finds the nearest cell of every row, and then each cell stands for the mean of
all rows, weighted by how near their cells are to it on the map (a Gaussian). Its width shrinks
with each pass, from half of the map to Orange's last one (:attr:`BatchMap.widths`).

As long as it is wide, cells next to each other stand for nearly the same. So a pass only uses
some of the cells, as far apart as the Gaussian is wide, which finds the same map in half of the
time (``docs/dev.md`` has the comparison, also with Orange's).

The parts of the rows are added up in their order, so the same table gives the same map again on
the same machine.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from orangecontrib.cloud.protocol.memory import sparse_bytes
from orangecontrib.cloud.protocol.self_organizing_map import MapGrid
from orangecontrib.cloud.server.ops.parallel import Report

__all__ = ["BatchMap", "ScaledRows", "copied_bytes", "training_bytes"]

PASSES = 30
#: The width of the Gaussian in the last pass, in cells: that of Orange's last iteration.
LAST_WIDTH = 0.3
#: With at most this many columns, a k-d tree of the cells finds the nearest one the fastest
#: (measured). The choice doesn't depend on the time: another way may round otherwise.
TREE_COLUMNS = 12
#: Rows that a core works on at a time, unless they have more values than this in all.
ROWS_AT_ONCE, VALUES_AT_ONCE = 1024, 2**21
#: Products of rows and cells in memory at a time.
PRODUCTS_AT_ONCE = 2**25
#: Numbers of the map in the array that :meth:`BatchMap._smoothed` works on.
SMOOTHED_AT_ONCE = 2**23
#: Smaller sums of weights have lost their digits.
TINY = 1e-250


def training_bytes(rows: ScaledRows, grid: MapGrid, threads: int) -> int:
    """The memory for training a map, besides the table, at most (measured)."""
    n_rows, n_columns, n_cells = rows.n_rows, rows.n_columns, grid.n_cells
    needed = 20 * n_rows + 5 * 8 * n_cells * n_columns
    # The start and the smoothing aren't at the same time.
    needed += 8 * max(4 * min(n_rows * n_columns, VALUES_AT_ONCE), 3 * SMOOTHED_AT_ONCE)
    products = 2 * 8 * n_cells if rows.sparse else 0
    needed += threads * _rows_at_once(rows, n_cells) * (4 * 8 * n_columns + products)
    if n_columns > TREE_COLUMNS and not rows.sparse:
        needed += _rows_multiplied(rows, n_cells) * (4 * n_cells + 20 * n_columns)
    return needed


def _rows_at_once(rows: ScaledRows, n_cells: int) -> int:
    """How many rows a core works on at a time. For sparse ones, it also has their products with
    the ``n_cells`` cells of a map in memory."""
    n_values = max(rows.n_columns, n_cells) if rows.sparse else rows.n_columns
    return min(rows.n_rows, max(16, min(ROWS_AT_ONCE, VALUES_AT_ONCE // n_values)))


def _rows_multiplied(rows: ScaledRows, n_cells: int) -> int:
    """How many rows are multiplied with the cells of a map at a time. The passes that use only
    some of them take as many, because the rows need memory too."""
    return max(1, min(rows.n_rows, PRODUCTS_AT_ONCE // max(n_cells, rows.n_columns)))


def _numeric(table: Any) -> list[int]:
    """The places of the numeric features."""
    return [i for i, var in enumerate(table.domain.attributes) if var.is_continuous]


def copied_bytes(table: Any) -> int:
    """The memory for the copies that :class:`ScaledRows` makes of the features at most: of
    sparse ones, unless it can use them as they are."""
    if not hasattr(table.X, "tocsr"):
        return 0
    copies = (table.X.format != "csr") + (len(_numeric(table)) < table.X.shape[1])
    return copies * sparse_bytes(table.X)


class ScaledRows:
    """The numeric features of the rows that have a value in all of them, as Orange's
    Self-Organizing Map compares them: the lowest value of each feature is 0, and its highest
    one 1. In a sparse table, they are as they are."""

    def __init__(self, table: Any, report: Report):
        self.sparse = hasattr(table.X, "tocsr")
        columns = _numeric(table)
        self.X = table.X.tocsr() if self.sparse else table.X
        #: The columns to take from ``X``; ``None``: all.
        self._columns: list[int] | None = columns
        if self.sparse and len(columns) < self.X.shape[1]:
            self.X = self.X[:, columns]
        if len(columns) == self.X.shape[1]:
            self._columns = None
        self.n_columns = len(columns)
        complete = self._complete_sparse() if self.sparse else self._complete(report)
        #: Which rows have all values.
        self.complete = complete
        self._rows = None if complete.all() else np.flatnonzero(complete)
        self.n_rows = len(complete) if self._rows is None else len(self._rows)

    def _complete_sparse(self) -> np.ndarray:
        complete = np.ones(self.X.shape[0], dtype=bool)
        wrong = np.flatnonzero(~np.isfinite(self.X.data))
        complete[np.searchsorted(self.X.indptr, wrong, side="right") - 1] = False
        return complete

    def _complete(self, report: Report) -> np.ndarray:
        """Which rows are complete. Also finds the extremes of the features among them."""
        n_rows, n_at_once = len(self.X), max(1, VALUES_AT_ONCE // max(1, self.n_columns))
        complete = np.empty(n_rows, dtype=bool)
        low, high = np.full(self.n_columns, np.inf), np.full(self.n_columns, -np.inf)
        for start in range(0, n_rows, n_at_once):
            report(start, n_rows)
            part = slice(start, start + n_at_once)
            values = self._values(part)
            complete[part] = kept = np.isfinite(values).all(axis=1)
            if not kept.all():
                values = values[kept]
            if len(values):
                low, high = np.minimum(low, values.min(0)), np.maximum(high, values.max(0))
        with np.errstate(invalid="ignore"):
            self._low, self._range = low, high - low
        self._range[self._range == 0] = 1
        return complete

    def _values(self, rows: Any) -> np.ndarray:
        return self.X[rows] if self._columns is None else self.X[rows][:, self._columns]

    def part(self, rows: Any) -> Any:
        """Some of the complete rows, by their numbers: a slice or an array."""
        values = self._values(rows if self._rows is None else self._rows[rows])
        return values if self.sparse else (values - self._low) / self._range


class _Tree:
    """Finds the nearest cell with a k-d tree of them."""

    n_at_once: int | None = None

    def __init__(self, rows: ScaledRows, weights: np.ndarray):
        self.rows = rows
        self.tree = cKDTree(weights, leafsize=32, balanced_tree=False)

    def get_ready(self, rows: slice) -> None:
        """Called before :meth:`nearest`, with at most ``n_at_once`` rows."""

    def nearest(self, part: slice) -> tuple[Any, np.ndarray]:
        """Some rows, and the nearest cell of each."""
        values = self.rows.part(part)
        return values, self.tree.query(values)[1]


class _SparseProducts(_Tree):
    """Compares sparse rows with all cells by their products: that of each cell with itself
    decides together with that of the row and the cell."""

    def __init__(self, rows: ScaledRows, weights: np.ndarray):
        self.rows, self.weights = rows, weights.T
        self.half = np.einsum("ij,ij->i", weights, weights) / 2

    def nearest(self, part: slice) -> tuple[Any, np.ndarray]:
        values = self.rows.part(part)
        return values, (values @ self.weights - self.half).argmax(axis=1)


class _Products(_Tree):
    """The same for rows that aren't sparse. All cores together multiply many of them at once,
    in single precision, which is enough for values from 0 to 1."""

    def __init__(self, rows: ScaledRows, weights: np.ndarray, n_at_once: int):
        self.rows, self.weights = rows, weights.astype(np.float32).T
        self.half = np.einsum("ij,ij->i", weights, weights).astype(np.float32) / 2
        self.n_at_once = n_at_once
        self._memory = np.empty((n_at_once, len(weights)), np.float32)

    def get_ready(self, rows: slice) -> None:
        self.start, self.values = rows.start, self.rows.part(rows)
        self.products = self._memory[: len(self.values)]
        np.dot(self.values.astype(np.float32), self.weights, out=self.products)

    def nearest(self, part: slice) -> tuple[Any, np.ndarray]:
        part = slice(part.start - self.start, part.stop - self.start)
        products = self.products[part]
        products -= self.half
        return self.values[part], products.argmax(axis=1)


def _sums(_: slice, values: Any, nearest: np.ndarray) -> tuple[np.ndarray, np.ndarray, Any]:
    """The cells that are the nearest one of some rows, how many rows, and their sums."""
    cells, places = np.unique(nearest, return_inverse=True)
    n_rows = len(nearest)
    of_cell = csr_matrix(
        (np.ones(n_rows), places, np.arange(n_rows + 1)), shape=(n_rows, len(cells))
    )
    return cells, np.bincount(places), of_cell.T @ values


class BatchMap:
    """A map with the cells of ``grid`` for ``rows``."""

    def __init__(self, rows: ScaledRows, grid: MapGrid, threads: int):
        self.rows, self.grid, self.threads = rows, grid, threads
        #: The width of the Gaussian in each pass, in cells.
        self.widths = np.geomspace(max(grid.size_x, grid.size_y) / 2, LAST_WIDTH, PASSES)
        x, self._y = grid.places()
        #: Where the cells are in their row, in halves of a cell.
        self._half_x = 2 * x + grid.hexagonal * (self._y % 2)
        #: The cells that each pass uses.
        self.used = [self._some_cells(max(1, int(width))) for width in self.widths]

    def _some_cells(self, apart: int) -> np.ndarray:
        """The numbers of cells that are ``apart`` from each other in both directions, at least
        two in each. With a single one, the next cells in this direction would all stand for
        the same, and stay so."""
        chosen = np.ones(self.grid.n_cells, dtype=bool)
        for places, size in zip(self.grid.places(), self.grid[:2], strict=True):
            step = min(apart, size // 2)
            chosen &= places % step == step // 2
        return np.flatnonzero(chosen)

    # ------------------------------------------------------------------
    # All rows

    def _over_rows(
        self, weights: np.ndarray, work: Callable, report: Report, n_rows: int | None = None
    ) -> Iterator[Any]:
        """What ``work(part, values, nearest)`` gives for each part of the rows, or of the first
        ``n_rows``, in their order: it gets the values, and the nearest of the cells that
        ``weights`` stand for."""
        n_rows = n_rows or self.rows.n_rows
        if self.rows.sparse:
            search = _SparseProducts(self.rows, weights)
        elif self.rows.n_columns <= TREE_COLUMNS:
            search = _Tree(self.rows, weights)
        else:
            n_multiplied = _rows_multiplied(self.rows, self.grid.n_cells)
            search = _Products(self.rows, weights, n_multiplied)
        size = _rows_at_once(self.rows, self.grid.n_cells)
        n_at_once = search.n_at_once or 8 * self.threads * size

        def one(part: slice) -> Any:
            return work(part, *search.nearest(part))

        with ThreadPoolExecutor(self.threads) as pool:
            for start in range(0, n_rows, n_at_once):
                stop = min(start + n_at_once, n_rows)
                search.get_ready(slice(start, stop))
                parts = range(start, stop, size)
                yield from pool.map(one, [slice(a, min(a + size, stop)) for a in parts])
                report(stop, n_rows)

    def _means(
        self, weights: np.ndarray, report: Report, n_rows: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """How many rows are nearest to each cell, and their sums."""
        counts, sums = np.zeros(len(weights)), np.zeros_like(weights)
        for cells, n, added in self._over_rows(weights, _sums, report, n_rows):
            counts[cells] += n
            if self.rows.sparse:
                added = added.tocoo()
                sums[cells[added.row], added.col] += added.data
            else:
                sums[cells] += added
        return counts, sums

    def seconds(self) -> float:
        """How long the training takes, about: some rows are compared with as many others as
        there are cells."""
        n_rows = min(self.rows.n_rows, 16 * self.threads * ROWS_AT_ONCE)
        others = self._random_rows(self.grid.n_cells, np.random.RandomState(0))
        started = time.perf_counter()
        self._means(others, lambda *_: None, n_rows)
        took = (time.perf_counter() - started) * self.rows.n_rows / n_rows
        # The passes with fewer cells take less, at least this share (measured), and one more
        # finds each row's cell in the end.
        least = 0.2 if self.rows.sparse or self.rows.n_columns > TREE_COLUMNS else 0.5
        shares = [len(used) / self.grid.n_cells for used in self.used]
        return took * (np.maximum(shares, least).sum() + 1)

    # ------------------------------------------------------------------
    # Training

    def start(self, pca: bool, seed: int) -> np.ndarray:
        """What the cells of the first pass stand for: values in the plane in which the rows
        differ most (``pca``), or random rows."""
        cells, random = self.used[0], np.random.RandomState(seed)
        if not pca or self.rows.sparse or self.rows.n_columns < 2:  # as in Orange
            return self._random_rows(len(cells), random)
        mean, axes = self._plane(random)
        x, y = (2 * places[cells] / places.max() - 1 for places in (self._half_x, self._y))
        if self.grid.size_x < self.grid.size_y:
            x, y = y, x
        return mean + 2 * (np.outer(x, axes[0]) + np.outer(y, axes[1]))

    def _random_rows(self, n: int, random: np.random.RandomState) -> np.ndarray:
        values = self.rows.part(random.randint(0, self.rows.n_rows, n))
        return values.toarray() if self.rows.sparse else values

    def _plane(self, random: np.random.RandomState) -> tuple[np.ndarray, np.ndarray]:
        """The mean of all rows and their first two principal components, about, each as long as
        the rows' standard deviation in its direction. Some random directions are multiplied
        with the covariances a few times, which are never in memory."""
        n_rows, n_columns = self.rows.n_rows, self.rows.n_columns
        n_at_once = max(1, VALUES_AT_ONCE // n_columns)
        parts = [slice(a, min(a + n_at_once, n_rows)) for a in range(0, n_rows, n_at_once)]
        mean = sum(self.rows.part(part).sum(axis=0) for part in parts) / n_rows
        directions = random.normal(size=(n_columns, min(n_columns, 10)))
        for _ in range(4):
            directions = np.linalg.qr(directions)[0]
            before, directions = directions, np.zeros_like(directions)
            for part in parts:
                values = self.rows.part(part) - mean
                directions += values.T @ (values @ before) / n_rows
        variances, turns = np.linalg.eigh(before.T @ directions)
        axes = (before @ turns[:, :-3:-1]).T
        axes *= np.sign(axes[[0, 1], np.abs(axes).argmax(axis=1)])[:, None]
        return mean, axes * np.sqrt(np.maximum(variances[:-3:-1], 0))[:, None]

    def train(self, weights: np.ndarray, progress: Callable[[int], Report]) -> np.ndarray:
        """What all cells stand for after the training. ``progress(i)`` gives the
        :data:`~.parallel.Report` for the pass ``i``."""
        everything = np.arange(self.grid.n_cells)
        for i in range(PASSES):
            counts, sums = self._means(weights, progress(i))
            following = self.used[i + 1] if i + 1 < PASSES else everything
            weights = self._moved(weights, np.column_stack([sums, counts]), i, following)
        return weights

    def _moved(
        self, weights: np.ndarray, sums: np.ndarray, i: int, following: np.ndarray
    ) -> np.ndarray:
        """What the cells of the next pass stand for: the mean of all rows, weighted by how near
        their cells are. A cell that is too far from all of them gets that of its neighbors."""
        sums = self._smoothed(sums, i, following)
        reached = sums[:, -1] > TINY
        moved = np.empty((len(following), weights.shape[1]))
        moved[reached] = sums[reached, :-1] / sums[reached, -1:]
        if not reached.all():
            ones = np.ones((len(weights), 1))
            near = self._smoothed(np.hstack([weights, ones]), i, following[~reached])
            moved[~reached] = near[:, :-1] / near[:, -1:]
        return moved

    def _smoothed(self, numbers: np.ndarray, i: int, cells: np.ndarray) -> np.ndarray:
        """For each of ``cells``, the sum of the ``numbers`` of those of pass ``i``, weighted by
        how near they are. The weights are products of one for the distance along the rows and
        one for that across them, so the sums are computed in two steps, on a grid with a place
        for each half of a cell."""

        def nearness(places: np.ndarray) -> np.ndarray:
            return np.exp(-(((places[:, None] - places) / self.widths[i]) ** 2) / 2)

        n_x, used = self._half_x.max() + 1, self.used[i]
        along = nearness(np.arange(n_x) / 2)
        across = nearness(np.arange(self.grid.size_y) * (0.75**0.5 if self.grid.hexagonal else 1))
        smoothed = np.empty((len(cells), numbers.shape[1]))
        n_at_once = max(1, SMOOTHED_AT_ONCE // (self.grid.size_y * n_x))
        for start in range(0, numbers.shape[1], n_at_once):
            part = slice(start, start + n_at_once)
            values = numbers[:, part]
            grid = np.zeros((self.grid.size_y, n_x, values.shape[1]))
            grid[self._y[used], self._half_x[used]] = values
            grid = np.tensordot(along, np.tensordot(across, grid, 1), (1, 1))
            smoothed[:, part] = grid[self._half_x[cells], self._y[cells]]
        return smoothed

    # ------------------------------------------------------------------
    # The result

    def cells_of_rows(self, weights: np.ndarray, report: Report) -> tuple[np.ndarray, np.ndarray]:
        """The number of the nearest cell of each row, and its squared distance."""
        found = np.empty(self.rows.n_rows, dtype=np.int16)
        errors = np.empty(self.rows.n_rows)

        def keep(part: slice, values: Any, nearest: np.ndarray) -> None:
            found[part] = nearest
            values = values.toarray() if self.rows.sparse else values
            differences = np.subtract(weights[nearest], values)
            errors[part] = np.einsum("ij,ij->i", differences, differences)

        for _ in self._over_rows(weights, keep, report):
            pass
        return found, errors
