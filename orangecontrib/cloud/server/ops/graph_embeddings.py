"""Embeddings that come from a graph of the rows and their nearest ones, for Cloud Manifold
Learning: Isomap, Locally Linear Embedding and Spectral Embedding.

They give what scikit-learn's classes give, which Orange uses. They need the memory for one
matrix of all rows at most, where scikit-learn needs several, and use all cores:

* **Isomap** needs the length of the shortest path between each two rows. SciPy finds the paths
  from some rows at a time, in processes, because it holds Python's lock. They all write into
  one matrix, which has 32 bits for each number of a large table.
* **Locally Linear Embedding** needs the smallest eigenvectors of a matrix that is mostly 0. The
  triangles that scikit-learn divides it into aren't, unless the rows lie on a line or a plane:
  with eight columns, a third to two thirds of them were numbers. So the matrix has a place for
  each number at once (:class:`~.eigenvectors.Triangle`).
* **Spectral Embedding** with the nearest neighbors connects each row with a tenth of all rows,
  and only needs to know which these are. With the RBF kernel, it needs a matrix.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

from orangecontrib.cloud.protocol.memory import FEW_ROWS
from orangecontrib.cloud.server.ops.eigenvectors import largest, shared_matrix, signed, smallest
from orangecontrib.cloud.server.ops.local_weights import METHODS as LOCAL_METHODS
from orangecontrib.cloud.server.ops.manifold_methods import Method, Undefined
from orangecontrib.cloud.server.ops.nearest_rows import NeighborSearch, without_itself
from orangecontrib.cloud.server.ops.parallel import JobProgress, Report, in_processes, in_threads

__all__ = ["Isomap", "LocallyLinear", "Spectral"]

#: How many pairs of rows all cores compare at a time.
PAIRS_AT_ONCE = 2**25
#: From how many rows a process finds the paths at a time.
PATHS_AT_ONCE = 64
#: In how many parts a core does its share of the paths, each in a new process.
PARTS_FOR_CORE = 4
#: Numbers of the small matrices that a core has at a time.
LOCAL_NUMBERS = 200_000
#: Rows whose connections are looked at together, to count the groups of a graph.
GROUPS_ROWS = 100
#: Isomap connects at most this many groups with each other: half a million connections.
MOST_GROUPS = 1000
#: The bytes that a product of a large matrix and a vector reads in a second, and how many
#: such products the search for the eigenvectors needs, about.
BYTES_PER_SECOND, USUAL_PRODUCTS = 1e10, 80
#: What is added to the diagonal: by scikit-learn for the spectral embedding, and as a share
#: of the diagonal for the locally linear one. The eigenvectors stay the same.
SPECTRAL_SHIFT, LOCAL_SHIFT = 1e-5, 1e-9
#: An eigenvalue smaller than this share of the diagonal is only rounding.
ROUNDING = 1e-13

TOO_FEW_ROWS = "Neighbors must be fewer than the {:,} rows of the table."
TOO_MANY_GROUPS = (
    "The neighbors connect the rows only within {:,} groups, so there are hardly any paths between "
    "them. Choose more neighbors, or another method."
)
NOT_ENOUGH = (
    "The neighbors of each row don't tell where it is. Choose more neighbors, or another method."
)
NO_PLACES = (
    "The distances along the neighbors can't be shown in {} components. Choose fewer, or more "
    "neighbors."
)


def _parts(n_rows: int, size: int) -> list[slice]:
    """The rows in parts of this size."""
    return [slice(i, min(i + size, n_rows)) for i in range(0, n_rows, size)]


def triangle_seconds(n_rows: int, n_vectors: int = USUAL_PRODUCTS) -> float:
    """How long the smallest eigenvectors of a matrix of ``n_rows`` take, about: a product of
    small matrices is timed."""
    some = np.ones((1000, 1000))
    started = time.perf_counter()
    for _ in range(3):
        some @ some
    speed = 3 * 2e9 / (time.perf_counter() - started)
    return n_rows**3 / 3 / speed + n_vectors * 8 * n_rows**2 / BYTES_PER_SECOND


class _NearestRows:
    """Finds the ``k`` nearest rows of each row, itself usually among them."""

    def __init__(self, X: np.ndarray, k: int, threads: int):
        self.X, self.k = X, k
        self.search = None
        self.seconds = 0.0
        # Few rows as in Orange: then of rows that are equally near, the same ones count.
        if len(X) > FEW_ROWS:
            self.search = NeighborSearch(X, k - 1, "euclidean", threads)
            self.seconds = self.search.seconds

    def find(self, report: Report) -> tuple[np.ndarray, np.ndarray]:
        """The distances and the numbers of these rows, the nearest first."""
        if self.search is not None:
            return self.search.way.nearest(self.X, self.k, report)
        return NearestNeighbors(n_neighbors=self.k).fit(self.X).kneighbors(self.X)


def _graph(distances: np.ndarray, rows: np.ndarray) -> csr_matrix:
    """The rows connected with their nearest ones, also with those at the distance 0."""
    n_rows, k = rows.shape
    starts = np.arange(0, n_rows * k + 1, k)
    return csr_matrix((distances.ravel(), rows.ravel(), starts), shape=(n_rows, n_rows))


class _Bridges:
    """Connects the ``groups`` of a graph as scikit-learn does it: each two of them where
    their rows are the nearest. ``groups`` has the number of each row's group."""

    def __init__(self, X: np.ndarray, groups: np.ndarray, n_groups: int):
        self.order = np.argsort(groups, kind="stable")
        self.X, self.groups = X[self.order], groups[self.order]
        self.n_groups = n_groups
        self.bounds = np.append(np.searchsorted(self.groups, np.arange(n_groups)), len(X))
        self.nearest = np.full((n_groups, n_groups), np.inf)
        self.rows = np.zeros((n_groups, n_groups), dtype=np.int32)

    def _compare(self, part: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The groups of some rows, the distances from these groups to all others, and the
        rows where they are."""
        between = np.minimum.reduceat(cdist(self.X[part], self.X), self.bounds[:-1], axis=1)
        groups, starts = np.unique(self.groups[part], return_index=True)
        rows = np.empty((len(groups), self.n_groups), dtype=np.int32)
        for i, some in enumerate(np.split(between, starts[1:])):
            rows[i] = some.argmin(axis=0) + starts[i]
        return groups, between[rows, np.arange(self.n_groups)], rows + part.start

    def find(self, threads: int, report: Report) -> tuple[list[int], list[int], list[float]]:
        """The rows to connect with each other, and their distances."""
        parts = _parts(len(self.X), max(1, PAIRS_AT_ONCE // len(self.X) // threads))
        found: list[Any] = [None] * len(parts)

        def compare(i: int) -> None:
            found[i] = self._compare(parts[i])

        in_threads(compare, range(len(parts)), threads, report)
        for groups, distances, rows in found:  # the first of rows at the same distance counts
            nearer = distances < self.nearest[groups]
            self.nearest[groups] = np.where(nearer, distances, self.nearest[groups])
            self.rows[groups] = np.where(nearer, rows, self.rows[groups])
        return self._pairs(report)

    def _pairs(self, report: Report) -> tuple[list[int], list[int], list[float]]:
        left, right, lengths = [], [], []
        for group in range(1, self.n_groups):
            report(1, 1)
            rows, places = np.unique(self.rows[group, :group], return_inverse=True)
            distances = cdist(self.X[rows], self.X[: self.bounds[group]])
            for other, place in enumerate(places):
                start, stop = self.bounds[other : other + 2]
                nearest = start + distances[place, start:stop].argmin()
                left.append(self.order[rows[place]])
                right.append(self.order[nearest])
                lengths.append(distances[place, nearest])
        return left, right, lengths


class Isomap(Method):
    """The places whose distances are the lengths of the shortest paths between the rows,
    from each row to one of its nearest ones."""

    name = "Isomap"

    def check(self, n_rows: int) -> None:
        if self.params.n_neighbors >= n_rows:
            raise Undefined(TOO_FEW_ROWS.format(n_rows))

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        n_rows = len(X)
        nearest = _NearestRows(X, self.params.n_neighbors + 1, run.threads)
        self.graph = _graph(*without_itself(*nearest.find(run.progress(0.0, 0.05))))
        n_groups, groups = connected_components(self.graph)
        self.values["groups"] = int(n_groups)
        if n_groups > MOST_GROUPS:
            raise Undefined(TOO_MANY_GROUPS.format(n_groups))
        if n_groups > 1:
            bridges = _Bridges(X, groups, n_groups).find(run.threads, run.progress(0.05, 0.1))
            left, right, lengths = bridges
            old = self.graph.tocoo()
            both = (old.data, lengths), (old.row, left), (old.col, right)
            distances, places, others = (np.concatenate(parts) for parts in both)
            self.graph = csr_matrix((distances, (places, others)), shape=self.graph.shape)
        self.dtype = np.float32 if n_rows > FEW_ROWS else np.float64
        some = np.linspace(0, n_rows - 1, min(n_rows, 8)).astype(int)
        started = time.perf_counter()
        dijkstra(self.graph, directed=False, indices=some)
        self.path_seconds = (time.perf_counter() - started) * n_rows / len(some) / run.threads
        reading = n_rows**2 * np.dtype(self.dtype).itemsize / BYTES_PER_SECOND
        self.seconds = self.path_seconds + USUAL_PRODUCTS * reading

    def _kernel(self, run: JobProgress, report: Report) -> np.ndarray:
        """Minus half of the squared lengths of all paths."""
        n_rows, graph = self.graph.shape[0], self.graph
        kernel = shared_matrix(n_rows, self.dtype)
        parts = _parts(n_rows, max(PATHS_AT_ONCE, -(-n_rows // (PARTS_FOR_CORE * run.threads))))

        def find(i: int) -> None:
            for some in _parts(parts[i].stop - parts[i].start, PATHS_AT_ONCE):
                rows = slice(parts[i].start + some.start, parts[i].start + some.stop)
                lengths = dijkstra(graph, directed=False, indices=np.arange(rows.start, rows.stop))
                kernel[rows] = -0.5 * np.square(lengths, out=lengths)

        in_processes(run.ctx, find, len(parts), report)
        return kernel

    def embed(self, run: JobProgress) -> np.ndarray:
        share = 0.1 + 0.85 * self.path_seconds / self.seconds
        kernel = self._kernel(run, run.progress(0.1, share))

        def product(vector: np.ndarray) -> np.ndarray:
            """Of the kernel, centered."""
            centered = (vector - vector.mean()).astype(self.dtype)
            found = (kernel @ centered).astype(float)
            return found - found.mean()

        report = run.progress(share, 0.95)
        tolerance = 0.0 if self.dtype == np.float64 else 1e-7
        values, vectors = largest(product, len(kernel), self.n_components, report, tolerance)
        if values[-1] < -1e-5 * values[0] or values[0] <= 0:
            raise Undefined(NO_PLACES.format(self.n_components))
        return signed(vectors) * np.sqrt(np.maximum(values, 0))


class LocallyLinear(Method):
    """The places that the nearest rows of each row describe as they describe the row
    (:mod:`.local_weights`)."""

    name = "Locally Linear Embedding"

    def check(self, n_rows: int) -> None:
        method, k, n = self.params.lle_method, self.params.n_neighbors, self.n_components
        if k >= n_rows:
            raise Undefined(TOO_FEW_ROWS.format(n_rows))
        least = {"hessian": n * (n + 3) // 2 + 1, "modified": n, "ltsa": n + 1}.get(method, 1)
        if k < least:
            raise Undefined(
                f"For the chosen method and {n} components, there must be at least {least} "
                "neighbors."
            )

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        self.X, n_rows, k = X, len(X), self.params.n_neighbors
        self.nearest = _NearestRows(X, k + 1, run.threads)
        self.local = LOCAL_METHODS[self.params.lle_method](self.n_components)
        self.size = max(1, min(n_rows, LOCAL_NUMBERS // (k + 1) ** 2))
        some = np.arange(min(self.size, 256))
        started = time.perf_counter()
        twice = LOCAL_METHODS[self.params.lle_method](self.n_components)
        near = X[np.arange(k) % n_rows] - X[some][:, None]
        twice.prepare(near)
        twice.of(near)
        local = 2 * (time.perf_counter() - started) * n_rows / len(some)
        self.seconds = self.nearest.seconds + local + triangle_seconds(n_rows)

    def _matrix(self, rows: np.ndarray, run: JobProgress, report: Report) -> np.ndarray:
        """The sum of the small matrices of all rows."""
        n_rows, local = len(rows), self.local
        found, lock = shared_matrix(n_rows, np.float64), threading.Lock()
        parts = _parts(n_rows, self.size)

        def near(part: slice) -> np.ndarray:
            return self.X[rows[part]] - self.X[part][:, None]

        def add(part: slice) -> None:
            places = np.column_stack([np.arange(part.start, part.stop), rows[part]])
            small = local.of(near(part))
            left = np.broadcast_to(places[:, :, None], small.shape).ravel()
            right = np.broadcast_to(places[:, None], small.shape).ravel()
            # Added up here, because several of these rows can have the same nearest ones.
            total = csr_matrix((small.ravel(), (left, right)), shape=found.shape).tocoo()
            with lock:
                found[total.row, total.col] += total.data

        if local.needs_all_rows:
            in_threads(lambda part: local.prepare(near(part)), parts, run.threads, lambda *_: None)
        in_threads(add, parts, run.threads, report)
        return found

    def embed(self, run: JobProgress) -> np.ndarray:
        distances, rows = self.nearest.find(run.progress(0.0, 0.1))
        distances, rows = distances[:, 1:], rows[:, 1:]  # as scikit-learn, also if it is another
        self.values["groups"] = int(connected_components(_graph(distances, rows))[0])
        matrix = self._matrix(rows, run, run.progress(0.1, 0.3))
        placed = np.ones(len(matrix), dtype=bool)
        if not self.local.places_row:
            placed = np.bincount(rows.ravel(), minlength=len(rows)) > 0
        diagonal = matrix.trace() / len(matrix)
        if not diagonal > 0:
            raise Undefined(NOT_ENOUGH)
        # Nothing tells where the others are. So that they don't matter, they get an
        # eigenvalue that isn't one of the smallest.
        matrix.flat[:: len(matrix) + 1] += np.where(placed, 0, diagonal)
        values, vectors = smallest(
            matrix,
            placed.astype(float),
            self.n_components,
            LOCAL_SHIFT * diagonal,
            run.progress(0.3, 0.95),
            self.params.max_iter,
        )
        self.values["undetermined"] = bool(values[0] < ROUNDING * diagonal)
        self.values["not_placed"] = int(np.count_nonzero(~placed))
        vectors[~placed] = np.nan
        return signed(vectors)


def _count_groups(
    n_rows: int, connected: Callable[[np.ndarray], np.ndarray], check: Callable[[], None]
) -> int:
    """The number of groups of a graph without connections between them. ``connected``
    gives the rows that are connected with at least one of some rows, as booleans. ``check``
    is called often and may raise an error."""
    left, n_groups = np.ones(n_rows, dtype=bool), 0
    while left.any():
        new = left.argmax()[None]
        left[new] = False
        n_groups += 1
        while len(new):
            check()
            next_ones = connected(new[:GROUPS_ROWS]) & left
            left[next_ones] = False
            new = np.concatenate([new[GROUPS_ROWS:], np.flatnonzero(next_ones)])
    return n_groups


class _Neighborhood:
    """The rows connected with their nearest ``rows``, without a matrix. A connection counts a
    half in each direction, as scikit-learn has it."""

    def __init__(self, rows: np.ndarray, threads: int):
        n_rows, k = rows.shape
        self.rows, self.threads = rows, threads
        starts = np.arange(0, n_rows * k + 1, k)
        marks = np.ones(rows.size, dtype=np.int8)
        self.turned = csr_matrix((marks, rows.ravel(), starts), shape=(n_rows, n_rows)).T.tocsr()
        self.turned.data = marks[:0]  # not needed
        self.own = (rows == np.arange(n_rows)[:, None]).sum(axis=1)
        self.degrees = 0.5 * (k + np.diff(self.turned.indptr)) - self.own
        self.parts = _parts(n_rows, max(1, min(n_rows, 2**22 // k)))

    def _turned(self, part: slice) -> tuple[np.ndarray, np.ndarray]:
        """The rows that have the rows ``part`` among their nearest ones, one after the other,
        and where those of each begin."""
        starts = self.turned.indptr[part.start : part.stop + 1]
        return self.turned.indices[starts[0] : starts[-1]], starts - starts[0]

    def product(self, vector: np.ndarray) -> np.ndarray:
        """Of the connections with a vector, without those of a row with itself."""
        found = np.empty_like(vector)

        def multiply(part: slice) -> None:
            sums = vector.take(self.rows[part]).sum(axis=1)
            others, starts = self._turned(part)
            used = np.diff(starts) > 0
            if used.any():
                sums[used] += np.add.reduceat(vector.take(others), starts[:-1][used])
            found[part] = 0.5 * sums

        in_threads(multiply, self.parts, self.threads, lambda *_: None)
        return found - self.own * vector

    def connected(self, rows: np.ndarray) -> np.ndarray:
        """The rows that are connected with some of these."""
        marked = np.zeros(len(self.rows), dtype=bool)
        bounds = self.turned.indptr
        marked[self.rows[rows].ravel()] = True
        for row in rows:
            marked[self.turned.indices[bounds[row] : bounds[row + 1]]] = True
        return marked


class Spectral(Method):
    """The places that connected rows have near each other."""

    name = "Spectral Embedding"

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        self.X, n_rows = X, len(X)
        self.k = max(n_rows // 10, 1)
        self.size = max(1, min(n_rows, PAIRS_AT_ONCE // n_rows // run.threads))
        some = X[: min(self.size, 64)]
        started = time.perf_counter()
        if self.params.affinity == "rbf":
            np.exp(cdist(some, X, "sqeuclidean"))
            work = triangle_seconds(n_rows)
        else:
            np.argpartition(some @ X.T, self.k - 1, axis=1)
            work = USUAL_PRODUCTS * 32 * n_rows * self.k / BYTES_PER_SECOND
        comparing = (time.perf_counter() - started) * n_rows / len(some) / run.threads
        self.seconds = comparing + work

    def embed(self, run: JobProgress) -> np.ndarray:
        with_kernel = self.params.affinity == "rbf"
        vectors, roots = self._with_kernel(run) if with_kernel else self._with_nearest(run)
        return signed(vectors / roots[:, None])

    def _nearest(self, run: JobProgress) -> np.ndarray:
        """The nearest tenth of the rows for each row."""
        n_rows, k = len(self.X), self.k
        if n_rows <= FEW_ROWS:  # as in Orange: also those of rows that are equally near
            nearest = NearestNeighbors(n_neighbors=k).fit(self.X)
            return nearest.kneighbors(self.X, return_distance=False).astype(np.int32)
        X = self.X - self.X.mean(axis=0)
        squares = np.einsum("ij,ij->i", X, X)
        found = np.empty((n_rows, k), dtype=np.int32)

        def compare(part: slice) -> None:
            distances = X[part] @ X.T
            distances *= -2
            distances += squares
            found[part] = np.argpartition(distances, k - 1, axis=1)[:, :k]

        parts = _parts(n_rows, self.size)
        in_threads(compare, parts, run.threads, run.progress(0.0, 0.4))
        return found

    def _with_nearest(self, run: JobProgress) -> tuple[np.ndarray, np.ndarray]:
        """The eigenvectors, and the roots of the numbers of connections."""
        graph = _Neighborhood(self._nearest(run), run.threads)
        check = run.ctx.check_cancelled
        self.values["groups"] = _count_groups(len(self.X), graph.connected, check)
        roots = np.sqrt(np.where(graph.degrees > 0, graph.degrees, 1))
        known = roots / np.linalg.norm(roots)

        def product(vector: np.ndarray) -> np.ndarray:
            # The known vector, whose eigenvalue is the largest, gets the smallest one.
            return graph.product(vector / roots) / roots - 2 * known * (known @ vector)

        report = run.progress(0.4, 0.95)
        return largest(product, len(self.X), self.n_components, report)[1], roots

    def _with_kernel(self, run: JobProgress) -> tuple[np.ndarray, np.ndarray]:
        X, n_rows = self.X, len(self.X)
        gamma, matrix = 1 / X.shape[1], shared_matrix(n_rows, np.float64)
        parts, degrees = _parts(n_rows, self.size), np.empty(n_rows)

        def compare(part: slice) -> None:
            near = cdist(X[part], X, "sqeuclidean", out=matrix[part])  # no other large arrays
            near *= -gamma
            np.exp(near, out=near)
            near.flat[part.start :: n_rows + 1] = 0  # not connected with itself
            degrees[part] = near.sum(axis=1)

        in_threads(compare, parts, run.threads, run.progress(0.0, 0.1))
        self.values["groups"] = _count_groups(
            n_rows, lambda rows: (matrix[rows] > 0).any(axis=0), run.ctx.check_cancelled
        )
        roots = np.sqrt(np.where(degrees > 0, degrees, 1))

        def divide(part: slice) -> None:
            matrix[part] /= -roots[part][:, None]
            matrix[part] /= roots

        in_threads(divide, parts, run.threads, run.progress(0.1, 0.15))
        matrix.flat[:: n_rows + 1] = 1
        report = run.progress(0.15, 0.95)
        values, vectors = smallest(matrix, roots, self.n_components, SPECTRAL_SHIFT, report)
        self.values["undetermined"] = bool(values[0] < ROUNDING)
        return vectors, roots
