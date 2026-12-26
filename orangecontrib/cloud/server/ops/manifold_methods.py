"""The methods of Cloud Manifold Learning: what they share, and those that need no graph of the
rows, t-SNE and multidimensional scaling. The others are in :mod:`.graph_embeddings`.

They start from the same positions each time, and so find the same embedding again. Orange's
widget starts from others each time, if the first positions or a part of the method are random.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.jobs import ManifoldParams
from orangecontrib.cloud.server.ops.nearest_rows import NeighborSearch, without_itself
from orangecontrib.cloud.server.ops.parallel import JobProgress
from orangecontrib.cloud.server.ops.smacof import Pairs, pairs_bytes, principal_positions, smacof
from orangecontrib.cloud.server.resources import memory_budget

__all__ = ["MDS", "RANDOM_STATE", "TSNE", "Method", "Undefined"]

RANDOM_STATE = 0


class Undefined(ValueError):
    """The method finds no embedding of these rows; the message says why."""


class Method:
    """A way to place the rows. It gets the values of all rows, says how many ``seconds`` it
    needs, about, and then places the rows."""

    #: As in Orange's widget.
    name = ""

    def __init__(self, params: ManifoldParams):
        self.params = params
        self.n_components = params.n_components
        self.seconds = 0.0
        #: What the user should know about the embedding.
        self.values: dict[str, Any] = {}

    def check(self, n_rows: int) -> None:
        """Raise :class:`Undefined` if the parameters don't fit the size of the table."""

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        """Get the values, and find out how many ``seconds`` it takes."""
        raise NotImplementedError

    def embed(self, run: JobProgress) -> np.ndarray:
        """The rows' places, a column for each component."""
        raise NotImplementedError


class TSNE(Method):
    """Orange's own t-SNE, with openTSNE."""

    name = "t-SNE"
    #: openTSNE's algorithm for more can crash, and then the machine loses its tables.
    MOST_COMPONENTS = 3
    #: openTSNE's approximate search for near rows, which it uses for so many rows, only has
    #: these metrics. In Orange, the others fail there.
    APPROXIMATE_ROWS, APPROXIMATE_METRICS = 1000, ("euclidean", "manhattan")
    #: Seconds with 8 cores (measured). To find the near rows of a row: some, and more for each
    #: unit of the perplexity.
    NEAR_SECONDS = 1e-4, 5e-6
    #: For an iteration with fewer than ``MANY_ROWS``, for each row and component.
    ITERATION_SECONDS, MANY_ROWS = 0.6e-6, 10_000
    #: For an iteration with more, and two components at most: some, and more for each row.
    FAST_ITERATION_SECONDS = 1.5e-2, 2.7e-7
    EARLY_ITERATIONS = 250

    def check(self, n_rows: int) -> None:
        if self.n_components > self.MOST_COMPONENTS:
            raise Undefined(
                f"t-SNE makes at most {self.MOST_COMPONENTS} components here: its algorithm for "
                "more isn't reliable, and could make the machine lose its tables. Choose fewer "
                "components, or another method."
            )

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        self.X, params, self.search = X, self.params, None
        self.done, self.report = 0, run.progress(0.0, 0.1)
        self.optimizing = run.progress(0.1, 0.99)
        self.total = self.EARLY_ITERATIONS + params.max_iter
        self.slow = params.n_components == self.MOST_COMPONENTS
        self.seconds = self._seconds(len(X)) / (run.threads / 8) ** 0.5
        if len(X) >= self.APPROXIMATE_ROWS and params.metric not in self.APPROXIMATE_METRICS:
            self.search = NeighborSearch(X, int(3 * params.perplexity), params.metric, run.threads)
            self.seconds += self.search.seconds

    def _embedder(self, run: JobProgress) -> Any:
        """Orange's class with the parameters."""
        from openTSNE.nearest_neighbors import PrecomputedNeighbors
        from Orange.projection import TSNE as OrangeTSNE

        params, neighbors = self.params, "auto"
        if self.search is not None:
            found = self.search.way.nearest(self.X, self.search.k + 1, self.report)
            distances, rows = without_itself(*found)
            neighbors = PrecomputedNeighbors(rows.astype(np.int64), distances)
        return OrangeTSNE(
            n_components=params.n_components,
            metric=params.metric,
            perplexity=params.perplexity,
            early_exaggeration=params.early_exaggeration,
            learning_rate=params.learning_rate,
            n_iter=params.max_iter,
            initialization=params.initialization,
            neighbors=neighbors,
            # The faster way, for 10,000 rows or more, doesn't have three components.
            negative_gradient_method="bh" if self.slow else "auto",
            callbacks=self._watch,
            callbacks_every_iters=10,
            n_jobs=run.threads,
            random_state=RANDOM_STATE,
        )

    def _seconds(self, n_rows: int) -> float:
        """How long it takes with 8 cores."""
        near, for_perplexity = self.NEAR_SECONDS
        iteration = self.ITERATION_SECONDS * n_rows * (4 if self.slow else 2)
        if n_rows >= self.MANY_ROWS and not self.slow:
            some, for_row = self.FAST_ITERATION_SECONDS
            iteration = some + for_row * n_rows
        near += for_perplexity * self.params.perplexity
        return n_rows * near + self.total * iteration

    def _watch(self, iteration: int, error: float, embedding: Any) -> bool:
        """Called every few iterations; the result says whether to stop."""
        self.done += 10
        self.optimizing(self.done, self.total)
        return False

    def embed(self, run: JobProgress) -> np.ndarray:
        # The steps of ``TSNE.fit``, to be able to stop between them.
        tsne = self._embedder(run)
        run.ctx.check_cancelled()
        affinities = tsne.compute_affinities(self.X)
        run.ctx.check_cancelled()
        embedding = tsne.prepare_embedding(affinities, tsne.compute_initialization(self.X))
        for n_iter, exaggeration in (
            (self.EARLY_ITERATIONS, self.params.early_exaggeration),
            (self.params.max_iter, None),
        ):
            embedding.optimize(
                n_iter, exaggeration=exaggeration, inplace=True, momentum=0.8,
                propagate_exception=True,
            )  # fmt: skip
        return np.asarray(embedding)


class MDS(Method):
    """Multidimensional scaling, as Orange's widget runs scikit-learn's."""

    name = "MDS"
    #: Orange's: when the search ends, and how many random positions it begins with. The best
    #: embedding is taken.
    EPS, RANDOM_STARTS = 1e-3, 4
    #: About so many iterations are enough, from random positions and from the components.
    USUAL_ITERATIONS = {"random": 15, "pca": 7}
    #: With more columns, it is faster to keep the distances than to compute them again.
    FEW_COLUMNS = 30

    def get_ready(self, X: np.ndarray, run: JobProgress) -> None:
        self.X, params = X, self.params
        n_rows = len(X)
        keep = X.shape[1] > self.FEW_COLUMNS and pairs_bytes(n_rows) < memory_budget() / 2
        self.pairs = Pairs(X, run.threads, keep)
        self.n_starts = self.RANDOM_STARTS if params.initialization == "random" else 1
        usual = min(params.max_iter, self.USUAL_ITERATIONS[params.initialization])
        self.usual = usual * self.n_starts
        self.seconds = self.pairs.seconds(params.n_components) * (self.usual + self.n_starts)

    def _starts(self) -> list[np.ndarray]:
        shape = (len(self.X), self.n_components)
        if self.params.initialization == "pca":
            return [principal_positions(self.X, self.n_components)]
        random = np.random.RandomState(RANDOM_STATE)
        return [random.uniform(size=shape) for _ in range(self.n_starts)]

    def embed(self, run: JobProgress) -> np.ndarray:
        report, done, best = run.progress(0.05, 0.95), 0, None

        def check(n_iter: int) -> None:
            report(min(done + n_iter, self.usual), self.usual)

        for start in self._starts():
            placed = smacof(self.pairs, start, self.params.max_iter, self.EPS, check)
            done += placed.n_iter
            if best is None or placed.stress < best.stress:
                best = placed
        return best.positions
