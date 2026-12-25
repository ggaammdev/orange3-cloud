"""The forces between all pairs of points in a plane, for FreeViz (:mod:`.project`).

FreeViz pulls the rows of a class together, with a force that grows with their distance
``d``, and pushes rows of different classes apart, with a force of ``1 / d``. With a
numeric target, it pushes all rows apart, with the squared difference of their targets
over ``d``. Orange computes the force between each two rows, which for a million rows are
500 billion pairs, in each of some hundred iterations.

:class:`PairForces` gives the same sums, of all pairs:

* **Within a class** they are ``n z - sum(w)``, from the number and the sum of its points.
* **Up to** :data:`EVERY_PAIR` **points**, the rest is computed for each pair, as in Orange.
* **Of more points**, it is computed for each pair of points that are near each other. A
  group of points that is far from another one acts on it through a series (the fast
  multipole method): with complex numbers, a force is ``1 / (z - w)``, and its sum over a
  group's points ``w`` is a power series around the group's centre, whose coefficients are
  sums over all these points. No point is left out. The series end after :data:`ORDER`
  terms (:data:`FAR` says what is far). Of 30,000 points, FreeViz' gradients differed by at
  most 0.002 % from those of each pair, and with gravity by at most 0.04 %.

**The groups** are the nodes of a binary tree: each level splits every node into halves
with as many points, so the nodes of a level are the rows of an array, and NumPy computes
them at once. The time grows a little faster than the number of points, and all threads
share the work.

**Outliers.** All leaves have as many points, so one of points far out, or of some of them
and others near the middle, is large, and near most other leaves: some values that are far
from the others make several times as many pairs. They take longer, but no more memory: a
thread goes through the pairs depth first, and has a fixed number of them at a time
(:meth:`_Tree.visit`).

**Many classes.** Each class has series of its own, because it doesn't push its own points.
For more than :data:`CLASSES_AT_ONCE`, the forces between all points are computed without
regard to the classes, and then those within each class are taken away.

**Gravity** in FreeViz scales the repulsion by two sums over all pairs: of the distances
within the classes, and of the inverse distances between them. For far groups these come
from series too, in the distance and its complex conjugate.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Executor
from math import comb
from typing import Any, NamedTuple

import numpy as np

__all__ = ["EVERY_PAIR", "PairForces"]

#: Up to this many points, each pair is computed: Orange's FreeViz takes no more rows.
EVERY_PAIR = 10_000
#: Most points in the smallest groups.
LEAF = 32
#: Terms of the series of the forces, and of those of the two sums for gravity.
ORDER, SUMS_ORDER = 16, 10
#: Two groups are far from each other if the sum of their radii is less than this share of
#: the distance between their centres.
FAR = 0.7
CLASSES_AT_ONCE = 6
#: Orange counts no repulsion between points that are nearer than this.
TINY = float(np.finfo(float).eps * 100)
#: Pairs of points, and pairs of groups, that a thread works on at a time: for the forces,
#: and for the two sums for gravity.
POINT_PAIRS_AT_ONCE, GROUP_PAIRS_AT_ONCE, SUMMED_AT_ONCE = 200_000, 20_000, 5_000
#: Parts that the nodes of a level are worked on in.
PARTS = 32
#: Each group on this level is one thread's, with all its pairs. In a smaller tree, it is a
#: higher level, so that a group has at least 2**LEAF_LEVELS leaves.
SHARED_LEVEL, LEAF_LEVELS = 6, 5
#: OpenBLAS computes products of matrices with up to 2**18 multiplications in one thread.
SMALL_PRODUCT = 2**18


class _Threads:
    """Threads that share the work. ``check`` is called again and again, and raises an
    exception to stop them."""

    def __init__(self, threads: Executor, check: Callable[[], None]):
        self.threads, self.check = threads, check

    def run(self, work: Callable[[Any], Any], items: Iterable[Any]) -> list:
        """The results of ``work`` for each item, in their order."""

        def checked(item: Any) -> Any:
            self.check()
            return work(item)

        return list(self.threads.map(checked, items))


def _slices(n: int) -> list[slice]:
    size = max(1, -(-n // PARTS))
    return [slice(start, min(start + size, n)) for start in range(0, n, size)]


def _powers(x: np.ndarray, n: int, axis: int = -1) -> np.ndarray:
    """The powers 0 to ``n`` - 1 of ``x``, in a new axis: the last or the first (0)."""
    powers = np.ones((*x.shape, n) if axis else (n, *x.shape), dtype=x.dtype)
    each = np.moveaxis(powers, axis, 0)
    for i in range(1, n):
        np.multiply(each[i - 1], x, out=each[i])
    return powers


def _product(matrix: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``matrix @ values``, in parts so small that OpenBLAS starts no threads of its own:
    those would wait for ours, which use all cores."""
    size = max(1, SMALL_PRODUCT // matrix.size)
    result = np.empty((len(matrix), values.shape[1]))
    for start in range(0, values.shape[1], size):
        part = slice(start, start + size)
        np.matmul(matrix, values[:, part], out=result[:, part])
    return result


class _Pairs(NamedTuple):
    """Pairs of nodes of a tree, by their numbers."""

    targets: np.ndarray
    sources: np.ndarray

    @classmethod
    def together(cls, some: list[_Pairs]) -> _Pairs:
        """The pairs of ``some``, in the order of their targets."""
        none = np.zeros(0, dtype=np.int64)
        targets = np.concatenate([none, *(pairs.targets for pairs in some)])
        sources = np.concatenate([none, *(pairs.sources for pairs in some)])
        order = np.argsort(targets, kind="stable")
        return cls(targets[order], sources[order])

    @classmethod
    def gathered(cls, parts: Iterable[_Pairs], size: int) -> Iterator[_Pairs]:
        """The pairs of the ``parts``, each time at least ``size`` of them, but the last."""
        some: list[_Pairs] = []
        for part in parts:
            some.append(part)
            if sum(len(pairs.targets) for pairs in some) >= size:
                yield cls.together(some)
                some = []
        if some:
            yield cls.together(some)

    def parts(self, size: int) -> list[_Pairs]:
        """``size`` pairs at a time."""
        starts = range(0, len(self.targets), size)
        return [_Pairs(self.targets[i : i + size], self.sources[i : i + size]) for i in starts]

    def add(self, sums: np.ndarray, values: np.ndarray) -> None:
        """Add the ``values`` of each pair to those of its target in ``sums``, for pairs in
        the order of their targets."""
        firsts = np.flatnonzero(np.diff(self.targets, prepend=-1))
        sums[self.targets[firsts]] += np.add.reduceat(values, firsts, axis=0)


class _Tree:
    """Points in groups (see the module's documentation), which are ``far`` from each other
    if the sum of their radii is less than this share of the distance between them.

    The root is node 1, and the halves of node ``i`` are ``2 * i`` and ``2 * i + 1``, so the
    nodes of a level are one after the other (:meth:`nodes`). Arrays with a row for each
    node have one more, for the number 0."""

    def __init__(self, points: np.ndarray, far: float, threads: _Threads):
        self.far, self.threads, n = far, threads, len(points)
        self.depth = 0
        while n > LEAF * 2**self.depth:
            self.depth += 1
        self.size = -(-n // 2**self.depth)
        # All leaves have as many points: the first one is there again, but doesn't count.
        self.order = np.arange(self.size * 2**self.depth)
        self.counts = self.order < n
        self.order[n:] = 0
        columns = [points.real[self.order], points.imag[self.order], self.order, self.counts]
        for level in range(self.depth):
            self._split(columns, 2**level)
        self.x, self.y, _, counts = (column.reshape(-1, self.size) for column in columns)
        self.points, self.counted = self.x + 1j * self.y, counts.astype(float)
        self._measure()

    def _split(self, columns: list[np.ndarray], n_nodes: int) -> None:
        """Sort the points of each node so that its halves are its children, along the
        longer side of the rectangle around them."""
        size = len(self.order) // n_nodes

        def split(nodes: slice) -> None:
            parts = [c[nodes.start * size : nodes.stop * size].reshape(-1, size) for c in columns]
            x, y = parts[:2]
            along = np.where(np.ptp(x, axis=1)[:, None] >= np.ptp(y, axis=1)[:, None], x, y)
            order = np.argpartition(along, size // 2, axis=1)
            for part in parts:
                part[:] = np.take_along_axis(part, order, axis=1)

        self.threads.run(split, _slices(n_nodes))

    def nodes(self, level: int) -> slice:
        """The numbers of the nodes on a level; those of the leaves are on ``depth``."""
        return slice(2**level, 2 ** (level + 1))

    def _measure(self) -> None:
        """The centre and the radius of each node."""
        low = np.stack([self.x.min(axis=1), self.y.min(axis=1)])
        high = np.stack([self.x.max(axis=1), self.y.max(axis=1)])
        self.centers = np.zeros(2 ** (self.depth + 1), dtype=complex)
        self.radii = np.zeros(len(self.centers))
        for level in range(self.depth, -1, -1):
            middle, half = (low + high) / 2, (high - low) / 2
            self.centers[self.nodes(level)] = middle[0] + 1j * middle[1]
            self.radii[self.nodes(level)] = np.hypot(*half)
            if level:
                low = low.reshape(2, -1, 2).min(axis=2)
                high = high.reshape(2, -1, 2).max(axis=2)
        #: The radii to divide by. That of points at one place is 0.
        self.scales = np.where(self.radii > 0, self.radii, 1.0)
        leaves = self.nodes(self.depth)
        self.offsets = self.points - self.centers[leaves, None]
        self.offsets /= self.scales[leaves, None]

    def _pairs(self, pairs: _Pairs, last: int) -> Iterator[tuple[_Pairs, bool]]:
        """The points of these ``pairs`` of nodes on a level, as pairs of nodes that are far
        from each other (``True``), and those on the level ``last`` that aren't. Nodes at
        the same place are left out. Depth first, so that few pairs are there at a time,
        however many there are."""
        waiting = pairs.parts(GROUP_PAIRS_AT_ONCE)
        while waiting:
            self.threads.check()
            targets, sources = waiting.pop()
            distances = np.abs(self.centers[targets] - self.centers[sources])
            sizes = self.radii[targets] + self.radii[sources]
            apart = distances + sizes > TINY
            is_far = apart & (sizes < self.far * distances)
            if is_far.any():
                yield _Pairs(targets[is_far], sources[is_far]), True
            near = apart & ~is_far
            is_last = targets[0] >= 2**last
            targets, sources = targets[near], sources[near]
            if is_last:
                yield _Pairs(targets, sources), False
                continue
            targets = (2 * targets[:, None] + np.array([0, 0, 1, 1])).ravel()
            sources = (2 * sources[:, None] + np.array([0, 1, 0, 1])).ravel()
            waiting += _Pairs(targets, sources).parts(GROUP_PAIRS_AT_ONCE)

    def visit(self, work: Callable[[_Pairs], Any], far: bool) -> list[Any]:
        """Go through all pairs of points, as pairs of nodes that are ``far`` from each
        other, or else as pairs of leaves that aren't: call ``work`` with some of them at a
        time, in the order of their targets, and give the results.

        Only one thread at a time has pairs of a target, so ``work`` can add to its sums.
        And the pairs come in the same order however many threads there are, so the last
        bits of the sums don't depend on that either."""

        def results(pairs: _Pairs) -> list[Any]:
            wanted = (some for some, is_far in self._pairs(pairs, self.depth) if is_far == far)
            return [work(some) for some in _Pairs.gathered(wanted, GROUP_PAIRS_AT_ONCE)]

        root = np.ones(1, dtype=np.int64)
        shared = min(SHARED_LEVEL, max(0, self.depth - LEAF_LEVELS))
        above = list(self._pairs(_Pairs(root, root), shared))
        found = [work(_Pairs.together([some])) for some, is_far in above if is_far and far]
        below = _Pairs.together([some for some, is_far in above if not is_far])
        cuts = np.flatnonzero(np.diff(below.targets)) + 1
        blocks = map(_Pairs, *(np.split(side, cuts) for side in below))
        return [*found, *(one for some in self.threads.run(results, blocks) for one in some)]

    def shift(self, level: int, child: int) -> tuple[np.ndarray, np.ndarray]:
        """Where the first or the second children on ``level`` are in their parents, and
        their size there."""
        parents, children = self.nodes(level - 1), self.nodes(level)
        scales = self.scales[parents]
        offsets = self.centers[children][child::2] - self.centers[parents]
        return offsets / scales, self.scales[children][child::2] / scales

    def by_leaf(self, values: np.ndarray) -> np.ndarray:
        """``values`` of the points, a row for each leaf."""
        return values[self.order].reshape(self.points.shape)

    def by_point(self, values: np.ndarray) -> np.ndarray:
        """Values with a row for each leaf, in the order of the points."""
        counted = self.counted.ravel() > 0
        result = np.empty(np.count_nonzero(counted), dtype=values.dtype)
        result[self.order[counted]] = values.ravel()[counted]
        return result


# --------------------------------------------------------------------------
# Far groups: the series of the forces

_BINOMIALS = np.array([[comb(n, k) for k in range(ORDER)] for n in range(ORDER)], dtype=float)
#: From the moments of a group (rows) to the series around another one (columns).
_ACROSS = np.array(
    [[(-1) ** n * comb(n + k, k) for n in range(ORDER)] for k in range(ORDER)], dtype=float
)


def _shift_matrix(tree: _Tree, level: int, child: int, order: int) -> np.ndarray:
    """For each parent of ``level``, the matrix from the moments of its first or second
    child to its own. Its transpose takes the parent's series to the child."""
    offsets, sizes = tree.shift(level, child)
    offsets, sizes = _powers(offsets, order), _powers(sizes, order)
    matrix = np.zeros((len(offsets), order, order), dtype=complex)
    for n in range(order):
        for k in range(n + 1):
            matrix[:, n, k] = _BINOMIALS[n, k] * offsets[:, n - k] * sizes[:, k]
    return matrix


def _far_forces(tree: _Tree, charges: np.ndarray) -> np.ndarray:
    """``sum(charge / (z - w))`` over the points ``w`` of all groups that are far from the
    one of ``z``, for each point ``z``. ``charges`` and the result have a row for each leaf."""
    leaves = tree.nodes(tree.depth)
    moments, series = np.zeros((2, len(tree.centers), ORDER), dtype=complex)
    forces = np.empty_like(tree.points)

    def gather(some: slice) -> None:
        powers = _powers(tree.offsets[some], ORDER)
        moments[leaves][some] = np.einsum("ij,ijn->in", charges[some], powers)

    def across(pairs: _Pairs) -> None:
        targets, sources = pairs
        inverse = 1 / (tree.centers[targets] - tree.centers[sources])
        terms = moments[sources].T * _powers(tree.scales[sources] * inverse, ORDER, axis=0)
        # The real and the imaginary parts are columns of their own.
        values = _product(_ACROSS.T, terms.view(float)).view(complex)
        values *= _powers(tree.scales[targets] * inverse, ORDER, axis=0)
        values *= inverse
        pairs.add(series, values.T)

    def spread(some: slice) -> None:
        coefficients, offsets = series[leaves][some], tree.offsets[some]
        total = np.repeat(coefficients[:, -1:], tree.size, axis=1)
        for n in range(ORDER - 2, -1, -1):
            total *= offsets
            total += coefficients[:, n : n + 1]
        forces[some] = total

    tree.threads.run(gather, _slices(len(charges)))
    for level in range(tree.depth, 0, -1):
        for i in (0, 1):
            matrix, children = _shift_matrix(tree, level, i, ORDER), moments[tree.nodes(level)]
            moments[tree.nodes(level - 1)] += np.einsum("inm,im->in", matrix, children[i::2])
    tree.visit(across, far=True)
    for level in range(1, tree.depth + 1):
        for i in (0, 1):
            matrix, parents = _shift_matrix(tree, level, i, ORDER), series[tree.nodes(level - 1)]
            series[tree.nodes(level)][i::2] += np.einsum("imn,im->in", matrix, parents)
    tree.threads.run(spread, _slices(len(charges)))
    return forces


# --------------------------------------------------------------------------
# Far groups: the sums of distances and of inverse distances


def _power_matrix(power: float) -> np.ndarray:
    """The coefficients of ``u**i * v**k`` in the series of ``(1 + u - v) ** power``."""
    binomials = [1.0]
    for n in range(1, 2 * SUMS_ORDER):
        binomials.append(binomials[-1] * (power - n + 1) / n)
    degrees = range(SUMS_ORDER)
    return np.array(
        [[(-1) ** k * comb(i + k, i) * binomials[i + k] for k in degrees] for i in degrees]
    )


#: A distance is ``|1 + x| = (1 + x)**0.5 * conj(1 + x)**0.5`` times that of the centres.
_DISTANCE, _INVERSE_DISTANCE = _power_matrix(0.5), _power_matrix(-0.5)


def _mixed_moments(tree: _Tree, charges: np.ndarray) -> np.ndarray:
    """``sum(charge * u**i * conj(u)**j)`` of the points of each node."""
    moments = np.zeros((len(tree.centers), SUMS_ORDER, SUMS_ORDER), dtype=complex)

    def gather(some: slice) -> None:
        powers = _powers(tree.offsets[some], SUMS_ORDER)
        charged = powers * charges[some][..., None]
        moments[tree.nodes(tree.depth)][some] = np.matmul(charged.transpose(0, 2, 1), powers.conj())

    tree.threads.run(gather, _slices(len(charges)))
    for level in range(tree.depth, 0, -1):
        for i in (0, 1):
            matrix = _shift_matrix(tree, level, i, SUMS_ORDER)
            shifted = np.matmul(matrix, moments[tree.nodes(level)][i::2])
            moments[tree.nodes(level - 1)] += np.matmul(shifted, matrix.conj().transpose(0, 2, 1))
    return moments


def _far_sums(tree: _Tree, charges: np.ndarray) -> np.ndarray:
    """The sum of the distances between all points of far groups, and that of the inverse
    distances. ``charges`` (1 or 0) say which points count, with a row for each leaf."""
    moments = _mixed_moments(tree, charges)

    def product(matrix: np.ndarray, sides: list[np.ndarray]) -> np.ndarray:
        """The sum over the pairs of points of two groups. As the moments (i, j) and (j, i)
        are conjugates, both sides are multiplied from the left."""
        first, second = (
            _product(m, side.view(float).reshape(SUMS_ORDER, -1)).view(complex).reshape(side.shape)
            for m, side in zip((matrix.T, matrix), sides, strict=True)
        )
        return np.einsum("ipj,jpi->p", first, second.conj()).real

    def sums(pairs: _Pairs) -> np.ndarray:
        # Each two groups are there twice, with the same sums.
        once = pairs.targets < pairs.sources
        parts = _Pairs(pairs.targets[once], pairs.sources[once]).parts(SUMMED_AT_ONCE)
        return np.sum([(0.0, 0.0), *map(part_sums, parts)], axis=0)

    def part_sums(part: _Pairs) -> tuple[float, float]:
        between = tree.centers[part.targets] - tree.centers[part.sources]
        sides = []
        for side in part:
            powers = _powers(tree.scales[side] / between, SUMS_ORDER)
            side_moments = moments[side].transpose(1, 0, 2) * powers.T[..., None]
            sides.append(np.ascontiguousarray(side_moments * powers.conj()))
        distances = np.abs(between)
        return (
            2 * float(product(_DISTANCE, sides) @ distances),
            2 * float(product(_INVERSE_DISTANCE, sides) @ (1 / distances)),
        )

    return np.sum([(0.0, 0.0), *tree.visit(sums, far=True)], axis=0)


# --------------------------------------------------------------------------
# Near points, and all together


class _Sums(NamedTuple):
    """What the points of other classes, or all, do to each point, as complex numbers. And
    the two sums for gravity over all pairs, each of which counts twice."""

    forces: np.ndarray
    distances: float = 0.0  #: within the classes
    inverse_distances: float = 0.0  #: between the classes


def _near_sums(tree: _Tree, labels: np.ndarray | None, discrete: bool, gravity: bool) -> _Sums:
    """The part of the near points, pair by pair; its forces have a row for each leaf.
    ``labels`` are the points' classes or targets; ``None``: all points push each other."""
    forces = np.zeros_like(tree.points)
    n = max(1, POINT_PAIRS_AT_ONCE // tree.size**2)
    # New memory for each part would take as long as the sums.
    memory = threading.local()

    def differences(values: np.ndarray, part: _Pairs, room: np.ndarray) -> np.ndarray:
        """Between each point of the targets and each of the sources, in ``room``."""
        left, right = values[part.targets][:, :, None], values[part.sources][:, None, :]
        return np.subtract(left, right, out=room[: len(part.targets)])

    def near(pairs: _Pairs) -> np.ndarray:
        pairs = _Pairs(pairs.targets - len(tree.x), pairs.sources - len(tree.x))  # the leaves
        if not hasattr(memory, "rooms"):
            memory.rooms = np.empty((6 if gravity else 4, n, tree.size, tree.size))
        sums = (add(part, memory.rooms) for part in pairs.parts(n))
        return np.sum([(0.0, 0.0), *sums], axis=0)

    def add(part: _Pairs, rooms: np.ndarray) -> tuple[float, float]:
        dx, dy = differences(tree.x, part, rooms[0]), differences(tree.y, part, rooms[1])
        weights = np.multiply(dx, dx, out=rooms[2][: len(dx)])
        weights += np.multiply(dy, dy, out=rooms[3][: len(dx)])  # the squared distances
        if gravity:
            distances = np.sqrt(weights, out=rooms[4][: len(dx)])
        weights[weights <= TINY**2] = np.inf
        np.reciprocal(weights, out=weights)
        counted = tree.counted[part.sources][:, :, None]
        if labels is not None:
            apart = differences(labels, part, rooms[3])
            weights *= apart != 0 if discrete else np.multiply(apart, apart, out=apart)
        dx *= weights
        dy *= weights
        values = np.empty((*dx.shape[:2], 1), dtype=complex)
        values.real, values.imag = np.matmul(dx, counted), -np.matmul(dy, counted)
        part.add(forces, values[..., 0])
        if not gravity:
            return 0.0, 0.0
        both = tree.counted[part.targets]
        inverses = np.multiply(weights, distances, out=rooms[5][: len(dx)])
        inverse = np.vdot(both, np.matmul(inverses, counted)[..., 0])
        if labels is not None:
            distances *= apart == 0
        return float(np.vdot(both, np.matmul(distances, counted)[..., 0])), float(inverse)

    return _Sums(forces, *np.sum([(0.0, 0.0), *tree.visit(near, far=False)], axis=0))


class PairForces:
    """The forces that move the rows in FreeViz: :meth:`__call__` gives them for the rows'
    places. ``labels`` has the class of each row (NaN: none, so that the row is pushed away
    by all others), or, if they aren't ``discrete``, the numeric target. ``check`` is called
    every moment in the ``threads``, and may raise an exception to stop."""

    def __init__(
        self,
        labels: np.ndarray,
        discrete: bool,
        threads: Executor,
        check: Callable[[], None] = lambda: None,
    ):
        self.discrete, self.threads = discrete, _Threads(threads, check)
        if not discrete:
            self.labels = labels - labels.mean()
            return
        self.classes, codes = np.unique(labels[~np.isnan(labels)], return_inverse=True)
        #: The classes as 0, 1, ...; and a negative number for each row without one.
        self.labels = -1.0 - np.arange(len(labels))
        self.labels[~np.isnan(labels)] = codes

    def __call__(self, points: np.ndarray, gravity: float | None = None) -> np.ndarray:
        """The force on each of the ``points``, complex numbers as they are."""
        if not self.discrete:
            return -self._between(points, self.labels, False).forces.conj()
        members = self.labels >= 0
        codes, n_classes = self.labels[members].astype(int), len(self.classes)
        inside = points[members]
        sums = np.bincount(codes, inside.real, n_classes) + 1j * np.bincount(
            codes, inside.imag, n_classes
        )
        forces = np.zeros_like(points)
        forces[members] = np.bincount(codes, minlength=n_classes)[codes] * inside - sums[codes]
        between = self._between_classes(points, gravity is not None)
        repulsion = between.forces.conj()
        if gravity is not None:
            repulsion *= between.distances / between.inverse_distances / gravity
        return forces - repulsion

    def _between_classes(self, points: np.ndarray, gravity: bool) -> _Sums:
        """The sums over the pairs of different classes."""
        if len(points) <= EVERY_PAIR or len(self.classes) <= CLASSES_AT_ONCE:
            return self._between(points, self.labels, gravity)
        forces, distances, inverse = self._between(points, None, gravity)
        distances = 0.0
        rows = np.argsort(self.labels, kind="stable")
        firsts = np.searchsorted(self.labels[rows], np.arange(len(self.classes) + 1))
        for start, stop in zip(firsts[:-1], firsts[1:], strict=True):
            members = rows[start:stop]
            inside = self._between(points[members], None, gravity)
            forces[members] -= inside.forces
            distances += inside.distances
            inverse -= inside.inverse_distances
        return _Sums(forces, distances, inverse)

    def _between(self, points: np.ndarray, labels: np.ndarray | None, gravity: bool) -> _Sums:
        """The sums over the pairs of points with different ``labels``, or over all pairs."""
        tree = _Tree(points, 0 if len(points) <= EVERY_PAIR else FAR, self.threads)
        by_leaf = None if labels is None else tree.by_leaf(labels)
        sums = _near_sums(tree, by_leaf, self.discrete, gravity)
        if not tree.far:
            return sums._replace(forces=tree.by_point(sums.forces))
        forces, distances, inverse = sums
        for charges, factors in self._charges(by_leaf):
            forces += factors * _far_forces(tree, charges * tree.counted)
        if gravity:
            everything = _far_sums(tree, tree.counted)
            distances, inverse = np.array([distances, inverse]) + everything
            if labels is not None:
                distances -= everything[0]
                for i in range(len(self.classes)):
                    within = _far_sums(tree, (by_leaf == i) * tree.counted)
                    distances += within[0]
                    inverse -= within[1]
        return _Sums(tree.by_point(forces), distances, inverse)

    def _charges(self, labels: np.ndarray | None) -> Iterable[tuple[Any, Any]]:
        """What to put into the series, and by what to multiply the sums that they give at
        each point: together, for two points, that they push each other, and how much."""
        if labels is None:
            return [(1.0, 1.0)]
        if not self.discrete:
            return [(1.0, labels**2), (labels, -2 * labels), (labels**2, 1.0)]
        charges = [
            ((labels == i).astype(float), (labels != i).astype(float))
            for i in range(len(self.classes))
        ]
        without = (labels < 0).astype(float)
        return [*charges, (without, 1.0)] if without.any() else charges
