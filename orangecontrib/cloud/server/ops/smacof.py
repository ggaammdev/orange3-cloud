"""Multidimensional scaling of the rows of a table without matrices, for Cloud Manifold Learning:
scikit-learn's SMACOF, as Orange's MDS uses it.

scikit-learn keeps the distances between all rows and between their positions, and three more
such matrices, and computes mostly on one core. Here each iteration goes through the pairs of
rows once, some rows with some others at a time, on all cores, and adds up what the new
positions and the stress need. The distances between the rows stay in memory if there is room
for them (each pair once), and are computed again each time if not.

An iteration (Guttman's transform) moves each point to the mean of the places where the others
would have it. The search ends when the stress, relative to the squared distances between the
points, falls by less than ``eps``, as in scikit-learn since version 1.7.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

from orangecontrib.cloud.server.ops.eigenvectors import largest, signed

__all__ = ["Pairs", "Placed", "pairs_bytes", "principal_positions", "smacof"]

#: Rows that are compared with as many others at a time.
TILE = 512
#: From more components, only the needed ones are computed.
FEW_COMPONENTS = 500
#: scikit-learn has this distance between points at the same position.
SMALLEST = 1e-5


class _Sums(NamedTuple):
    """What a part of the pairs adds to the next positions of its rows and of the others, to
    the stress and to the sum of the squared distances."""

    rows: np.ndarray
    others: np.ndarray
    stress: float
    squares: float


class Placed(NamedTuple):
    """The positions, their stress, and the number of iterations."""

    positions: np.ndarray
    stress: float
    n_iter: int


def pairs_bytes(n_rows: int) -> int:
    """The memory for the distances between the rows, each pair once."""
    return 4 * n_rows * (n_rows + TILE)


class Pairs:
    """All pairs of the rows ``X``, in parts that ``threads`` cores go through. With ``keep``,
    the distances stay in memory."""

    def __init__(self, X: np.ndarray, threads: int, keep: bool):
        self.X, self.threads = X, threads
        self.n_tiles = -(-len(X) // TILE)
        self.n_parts = self.n_tiles * (self.n_tiles + 1) // 2
        self.kept: list[np.ndarray | None] | None = [None] * self.n_parts if keep else None

    def part(self, i: int) -> tuple[slice, slice]:
        """The rows of part ``i`` and those that they are compared with: a tile of the upper
        triangle, row by row. (A list of all would take gigabytes for a few million rows.)"""
        after = self.n_parts - 1 - i
        below = (math.isqrt(8 * after + 1) - 1) // 2  # the rows of tiles below this one
        row = self.n_tiles - 1 - below
        column = self.n_tiles - 1 - (after - below * (below + 1) // 2)
        rows, others = (slice(tile * TILE, (tile + 1) * TILE) for tile in (row, column))
        return rows, others

    def distances(self, i: int) -> np.ndarray:
        """The distances between the rows of part ``i``."""
        if self.kept is not None and self.kept[i] is not None:
            return self.kept[i]
        rows, others = self.part(i)
        found = cdist(self.X[rows], self.X[others])
        if self.kept is not None:
            self.kept[i] = found
        return found

    def _add_up(self, i: int, positions: np.ndarray) -> _Sums:
        rows, others = self.part(i)
        wanted = self.distances(i)
        now = cdist(positions[rows], positions[others])
        share = 0.5 if rows == others else 1.0  # there, each pair counts twice
        stress = share * float(np.square(now - wanted).sum())
        squares = share * float(np.square(now).sum())
        now[now == 0] = SMALLEST
        ratio = np.divide(wanted, now, out=now)
        to_rows = ratio.sum(axis=1)[:, None] * positions[rows] - ratio @ positions[others]
        if rows == others:
            return _Sums(to_rows, np.zeros_like(to_rows), stress, squares)
        to_others = ratio.sum(axis=0)[:, None] * positions[others] - ratio.T @ positions[rows]
        return _Sums(to_rows, to_others, stress, squares)

    def _all(
        self, positions: np.ndarray, parts: Sequence[int], check: Callable[[], None]
    ) -> Iterator[tuple[int, _Sums]]:
        """What ``parts`` of the pairs add, one after the other. Only a few are waiting."""
        pool, waiting = ThreadPoolExecutor(self.threads), deque()
        try:
            for i in parts:
                waiting.append((i, pool.submit(self._add_up, i, positions)))
                if len(waiting) > 4 * self.threads:
                    first, sums = waiting.popleft()
                    check()
                    yield first, sums.result()
            for i, sums in waiting:
                check()
                yield i, sums.result()
        finally:
            pool.shutdown(cancel_futures=True)

    def moved(
        self, positions: np.ndarray, check: Callable[[], None]
    ) -> tuple[np.ndarray, float, float]:
        """The next positions, and the stress and the sum of the squared distances of these.
        ``check`` is called often and may raise an error."""
        new, stress, squares = np.zeros_like(positions), 0.0, 0.0
        for i, sums in self._all(positions, range(self.n_parts), check):
            rows, others = self.part(i)
            new[rows] += sums.rows
            new[others] += sums.others
            stress += sums.stress
            squares += sums.squares
        return new / len(positions), stress, squares

    def seconds(self, n_components: int) -> float:
        """How long an iteration takes, about: some parts are timed, the second time if the
        distances are kept."""
        positions = np.random.default_rng(0).uniform(size=(len(self.X), n_components))
        some = range(0, self.n_parts, -(-self.n_parts // (2 * self.threads)))
        for _ in range(1 if self.kept is None else 2):
            started = time.perf_counter()
            for _ in self._all(positions, some, lambda: None):
                pass
            seconds = time.perf_counter() - started
        return seconds * self.n_parts / len(some)


def principal_positions(X: np.ndarray, n_components: int) -> np.ndarray:
    """The rows' principal components. Orange finds them from the distances (Torgerson)."""
    centered = X - X.mean(axis=0)
    if min(centered.shape) > FEW_COMPONENTS:
        n_columns = centered.shape[1]
        product, nothing = lambda vector: centered.T @ (centered @ vector), lambda *_: None
        return signed(centered @ largest(product, n_columns, n_components, nothing)[1])
    turned = centered.shape[0] < centered.shape[1]
    products = centered @ centered.T if turned else centered.T @ centered
    values, vectors = np.linalg.eigh(products)
    vectors = vectors[:, ::-1][:, :n_components]
    if turned:
        return signed(vectors) * np.sqrt(np.maximum(values[::-1][:n_components], 0))
    return signed(centered @ vectors)


def smacof(
    pairs: Pairs,
    positions: np.ndarray,
    max_iter: int,
    eps: float,
    check: Callable[[int], None],
) -> Placed:
    """Move the points from ``positions`` until their distances are as near to those of the
    rows as they get. ``check`` gets the number of iterations, often, and may raise an error."""
    old_stress = np.inf
    for n_iter in range(max_iter + 1):

        def checked(done: int = n_iter) -> None:
            check(done)

        moved, stress, squares = pairs.moved(positions, checked)
        # The stress of the first positions doesn't count: they come from elsewhere.
        if n_iter == max_iter or (n_iter > 1 and old_stress - stress < eps * squares):
            break
        old_stress, positions = stress, moved
    return Placed(positions, stress, n_iter)
