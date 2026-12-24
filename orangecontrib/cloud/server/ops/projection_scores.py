"""How well projections of a few columns separate a colour's values, for "Suggest Features"
of Cloud Linear Projection and Cloud Radviz: Orange's scores, of all rows.

* **Linear Projection**: the share of the rows' :data:`NEIGHBORS` nearest neighbours in the
  projection that have their class, or for a numeric colour, how well the neighbours'
  average predicts it (R²).
* **Radviz**: how well a classifier or a regression by the three nearest neighbours does in
  a cross-validation with three folds.

The neighbours are looked for among all rows, with scikit-learn as in Orange, but with all
threads. A combination counts the rows that have a value in all its columns and the colour;
its score is multiplied by their share, as in Orange. ``None``: there are fewer than
:data:`NEIGHBORS`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from itertools import combinations, islice, permutations
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.jobs import PlotScoresParams
from orangecontrib.cloud.protocol.projections import circular_anchors
from orangecontrib.cloud.server.ops.combinations import (
    RELIEF_BYTES,
    PlotScores,
    order_by_relevance,
)
from orangecontrib.cloud.server.ops.project import fitted, plain_variable, projector
from orangecontrib.cloud.server.ops.stats.columns import StatsError, column_values, variable
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import JobContext

__all__ = ["LinearProjectionScores", "RadvizScores"]

#: Orange's number of neighbours, and the least rows that it scores.
NEIGHBORS = 10
#: Bytes per row for a combination, and besides for each of its columns.
SCORING_BYTES, COLUMN_BYTES = 450, 60


def _orders(n: int) -> int:
    """In how many orders Orange scores ``n`` columns: around a circle, in one direction."""
    return math.factorial(n - 1) // 2


def _threads(points: np.ndarray) -> int:
    """How many threads look for neighbours: starting several takes longer than looking for
    those of a few points."""
    return worker_threads() if len(points) > 10_000 else 1


class ProjectionScores(PlotScores):
    """The scores of projections; ``least`` to ``most`` are their numbers of columns."""

    def __init__(self, ctx: JobContext, table: Any, params: PlotScoresParams):
        if params.color is None or params.least < 3:
            raise StatsError("Projections of at least three columns are scored by a color.")
        super().__init__(ctx, table, params)
        self.color = self.read(params.color)
        if params.sort:
            self.report(ctx, 0, "Ordering the columns by relevance")
            key = ctx.inputs["data"], params.plot, tuple(self.order), params.color
            self.order = order_by_relevance(ctx, key, self._by_relevance)

    @classmethod
    def row_bytes(cls, table: Any, params: PlotScoresParams) -> int:
        n_columns = len(params.columns)
        scoring = SCORING_BYTES + COLUMN_BYTES * min(params.most, n_columns)
        return 8 * (n_columns + 1) + max(scoring, RELIEF_BYTES * (n_columns + 1))

    def read(self, index: int) -> np.ndarray:
        var = variable(self.table, index)
        if not var.is_primitive():
            raise StatsError(f"'{var.name}' is a text column.")
        values = column_values(self.table, var)
        values[~np.isfinite(values)] = np.nan
        return values

    def _rows(self, indices: tuple[int, ...]) -> tuple[Any, np.ndarray]:
        """The rows with values in all these columns, as a table with only these and the
        colour as its target; and its values."""
        from Orange.data import Domain, Table

        values = np.column_stack([self.columns[index] for index in indices])
        known = ~(np.isnan(values).any(axis=1) | np.isnan(self.color))
        attributes = [plain_variable(self.table, index) for index in indices]
        color = plain_variable(self.table, self.params.color)
        data = Table.from_numpy(Domain(attributes, color), values[known], self.color[known])
        return data, data.get_column(color)

    def _by_relevance(self) -> list[int]:
        """The columns in Orange's order: the most relevant ones first."""
        from Orange.data import Domain, Table
        from Orange.preprocess.score import ReliefF, RReliefF

        color = plain_variable(self.table, self.params.color)
        attributes = [plain_variable(self.table, i) for i in self.order]
        X = self.scaled(np.column_stack([self.columns[index] for index in self.order]))
        data = Table.from_numpy(Domain(attributes, color), X, self.color)
        relief = ReliefF if color.is_discrete else RReliefF
        weights = relief(n_iterations=100, k_nearest=NEIGHBORS)(data)
        found = zip(weights, attributes, self.order, strict=False)
        ordered = sorted(found, key=lambda item: (-item[0], item[1].name))
        return [index for _, _, index in ordered]

    def scaled(self, X: np.ndarray) -> np.ndarray:
        """The columns as ReliefF gets them."""
        return X

    def count(self) -> int:
        sizes = range(self.params.least, self.params.most + 1)
        return sum(math.comb(len(self.order), size) * _orders(size) for size in sizes)

    def combinations(self) -> Iterator[tuple[int, ...]]:
        return (
            (first, *order)
            for size in range(self.params.least, self.params.most + 1)
            for first, *others in combinations(range(len(self.order)), size)
            for order in islice(permutations(others), _orders(size))
        )

    def score(self, combination: tuple[int, ...]) -> float | None:
        data, color = self._rows(tuple(self.order[i] for i in combination))
        if len(data) < NEIGHBORS:
            return None
        score = self.score_points(self.points(data), color, data.domain.class_var.is_discrete)
        return float(score) * len(data) / len(self.table)

    def points(self, data: Any) -> np.ndarray:
        """The coordinates of the rows of ``data``, projected by its features. Override."""
        raise NotImplementedError

    def score_points(self, points: np.ndarray, color: np.ndarray, discrete: bool) -> float:
        """The score of these ``points``. Override."""
        raise NotImplementedError


class LinearProjectionScores(ProjectionScores):
    """Those of Orange's ``LinearProjectionVizRank``."""

    def scaled(self, X: np.ndarray) -> np.ndarray:
        span = np.max(X, axis=0) - np.min(X, axis=0)
        span[span == 0] = 1
        return (X - np.mean(X, axis=0)) / span

    def points(self, data: Any) -> np.ndarray:
        # As Orange computes them, to the last bit: it decides between two rows that are
        # equally far.
        if self.params.placement == "circular":
            return data.X @ np.asfortranarray(circular_anchors(data.X.shape[1]))
        return projector(self.params.placement)(data)(data).X

    def score_points(self, points: np.ndarray, color: np.ndarray, discrete: bool) -> float:
        from sklearn.metrics import r2_score
        from sklearn.neighbors import NearestNeighbors

        n = min(NEIGHBORS, len(points) - 1)
        nearest = NearestNeighbors(n_neighbors=n, n_jobs=_threads(points)).fit(points)
        colors = color[nearest.kneighbors(return_distance=False)]
        if discrete:
            return -np.count_nonzero(colors == color[:, None]) / n
        return -r2_score(color, np.mean(colors, axis=1))


class RadvizScores(ProjectionScores):
    """Those of Orange's ``RadvizVizRank``."""

    def points(self, data: Any) -> np.ndarray:
        # Orange's own goes through the rows one by one.
        columns = (data.X[:, i] for i in range(data.X.shape[1]))
        return fitted(data, "radviz").coordinates(columns, len(data))

    def score_points(self, points: np.ndarray, color: np.ndarray, discrete: bool) -> float:
        from sklearn.model_selection import cross_val_score
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        kind = KNeighborsClassifier if discrete else KNeighborsRegressor
        neighbors = kind(n_neighbors=3, n_jobs=_threads(points))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)  # classes of few rows
            return -cross_val_score(neighbors, points, color, cv=3).mean()
