"""The silhouette of each row, as a new column (Cloud Silhouette Plot).

:class:`SilhouetteColumn` computes what Orange's Silhouette Plot adds to its outputs, from
all rows of the table, with :mod:`~orangecontrib.cloud.protocol.silhouettes`. It leaves
out the rows that Orange leaves out, those without a cluster and those whose distances
aren't defined: they get a missing value, and :attr:`~SilhouetteColumn.messages` says how
many they are. Without two clusters, or with a cluster for each row, there are no
silhouettes, and as in Orange the column is empty.

The distances are computed from the features, or come from a matrix that Cloud Distances
left on the machine. The recipe then names it by its ID, and the machine puts the matrix
in its place (:meth:`~SilhouetteColumn.with_objects`).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from Orange.data import ContinuousVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.distance import remove_discrete_features
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.recipes.selection import filled
from orangecontrib.cloud.protocol.silhouettes import (
    EXACT,
    EXACT_ROWS,
    NUMBERS_AT_ONCE,
    SILHOUETTE_NAMES,
    SIMPLIFIED,
    EuclideanDistances,
    MatrixDistances,
    bytes_at_once,
    cosine_silhouettes,
    directions,
    exact_silhouettes,
    manhattan_silhouettes,
    simplified_silhouette,
)

__all__ = ["DISTANCES", "NEED_TWO_CLUSTERS", "SINGLETONS", "SilhouetteColumn", "kind_of"]

#: The distances of Orange's Silhouette Plot, in its order.
DISTANCES = ("euclidean", "manhattan", "cosine")
#: Larger numbers have no usable squares.
LARGEST = 1e150

# The messages of Orange's widget.
NEED_TWO_CLUSTERS = "Need at least two non-empty clusters"
SINGLETONS = "All clusters are singletons"
IGNORING_CATEGORICAL = "Ignoring categorical features"
NO_CLUSTER = "{:,} instance{} omitted (missing cluster assignment)"
NO_DISTANCES = "{:,} instance{} omitted (undefined distances)"

NO_FEATURES = "The data has no features with values to compute the distances from."
TOO_LARGE = (
    "Distances can't be computed, because these features have infinite or very large values: "
    "{}. Leave out the features with Select Columns, or their rows with Select Rows."
)
MISSING_IN_SPARSE = (
    "Distances can't be computed from sparse data with missing values. Fill them in with "
    "Cloud Impute first."
)
NO_MATRIX = (
    "The distances are no longer on the cloud machine. Compute them again with Cloud Distances."
)
OTHER_ROWS = "The distances are between {:,} rows, but the table has {:,}."
MISSING_IN_MATRIX = "Some of the distances between the rows are missing."


def kind_of(var: ContinuousVariable) -> str:
    """Which silhouettes a column that :class:`SilhouetteColumn` added has."""
    simplified = var.name.startswith(f"{SILHOUETTE_NAMES[SIMPLIFIED]} (")
    return SIMPLIFIED if simplified else EXACT


class SilhouetteColumn(Preprocess):
    """The table with the silhouettes of its rows, clustered by the categorical column
    ``cluster`` (its name), as a new meta column. ``distance`` is one of :data:`DISTANCES`.
    With the Euclidean one and more than ``exact_rows`` rows, the column has the simplified
    silhouette, and its name says so; all other silhouettes are exact. ``matrix``: the ID of
    a matrix with the distances between the rows."""

    progress_text = "Computing silhouettes: {column:,} of {columns:,} rows"

    def __init__(
        self,
        cluster: str,
        distance: str = DISTANCES[0],
        exact_rows: int = EXACT_ROWS,
        matrix: Any = None,
    ):
        self.cluster = cluster
        self.matrix = matrix
        self.distance = distance if matrix is None else "matrix"
        # Not kept where it changes nothing, so that the machine knows the step again.
        self.exact_rows = exact_rows if self.distance == "euclidean" else None
        #: The matrix may go, and the table can't be made again then.
        self.repeatable = matrix is None
        self.messages: list[str] = []

    def with_objects(self, objects: Mapping[str, Any]) -> SilhouetteColumn:
        """The same recipe with the matrix in the place of its ID, if it's still there:
        the table with the silhouettes may be, and then nothing needs the matrix."""
        if self.matrix not in objects:
            return self
        recipe = copy.copy(self)
        recipe.matrix = objects[self.matrix]
        return recipe

    def kind(self, n_rows: int) -> str:
        """The kind of the silhouettes of ``n_rows`` rows that have one."""
        simplified = self.exact_rows is not None and n_rows > self.exact_rows
        return SIMPLIFIED if simplified else EXACT

    def domain(self, domain: Domain, kind: str) -> Domain:
        """The columns of the result for a table with ``domain``."""
        name = f"{SILHOUETTE_NAMES[kind]} ({escape(self.cluster)})"  # escaped as in Orange
        var = ContinuousVariable(get_unique_names(domain, name))
        return Domain(domain.attributes, domain.class_vars, (*domain.metas, var))

    def result_bytes(self, data: Table) -> int:
        """The memory for the new metas, a copy of the features, and what is computed at
        once: the distances themselves are never all in memory."""
        n, domain = len(data), data.domain
        n_metas = len(domain.metas) + 1
        numbers = sum(var.is_primitive() for var in domain.metas) + 1
        # Next to text, numbers become Python's.
        metas = 8 * n_metas + (24 * numbers if numbers < n_metas else 0)
        n_columns, sparse = len(domain.attributes), hasattr(data.X, "tocsr")
        features = 0 if self.matrix is not None else 8 * n_columns
        if sparse and all(var.sparse for var in domain.attributes):
            features = 16 * data.X.nnz // max(1, n)  # else Orange makes the result dense
        n_clusters = len(domain[self.cluster].values)
        at_once = 24 * min(NUMBERS_AT_ONCE, n * (n_clusters + n_columns + 8))
        if self.distance == "matrix" or self.kind(n) == EXACT and self.distance == "euclidean":
            at_once = max(at_once, bytes_at_once(n, n_columns, sparse))
        n_values = sum(len(var.values) for var in domain.attributes if var.is_discrete)
        return n * (metas + features + 48) + at_once + 32 * n_values * n_clusters

    def __call__(self, data: Table, progress: Callable[[int, int], None] | None = None) -> Table:
        self.messages = []
        if not len(data):
            return filled(data, self.domain(data.domain, EXACT), [np.empty(0)])
        labels = data.get_column(self.cluster).astype(float)
        distances, defined = self._distances(data)
        clustered = ~np.isnan(labels)
        rows = np.flatnonzero(clustered & defined)
        kind = self.kind(len(rows))
        silhouettes = np.full(len(data), np.nan)
        clusters, codes = np.unique(labels[rows], return_inverse=True)
        if len(clusters) < 2:
            self.messages = [NEED_TWO_CLUSTERS]
        elif len(clusters) == len(rows):
            self.messages = [SINGLETONS]
        else:
            self._say(NO_CLUSTER, len(data) - np.count_nonzero(clustered))
            self._say(NO_DISTANCES, len(data) - np.count_nonzero(defined))

            def on_rows(done: int) -> None:
                if progress is not None:
                    progress(done - 1, len(rows))

            on_rows(1)
            silhouettes[rows] = self._silhouettes(distances, rows, codes, kind, on_rows)
        return filled(data, self.domain(data.domain, kind), [silhouettes])

    def _say(self, message: str, count: int) -> None:
        if count:
            self.messages.append(message.format(count, "s" if count > 1 else ""))

    def _distances(self, data: Table) -> tuple[Any, np.ndarray]:
        """What gives the distances between the rows of ``data``, and for which rows they
        are defined."""
        everywhere = np.ones(len(data), dtype=bool)
        if isinstance(self.matrix, str):
            raise RecipeError(NO_MATRIX)
        if self.matrix is not None:
            if len(self.matrix) != len(data):
                raise RecipeError(OTHER_ROWS.format(len(self.matrix), len(data)))
            matrix = np.asarray(self.matrix)
            for row in np.flatnonzero(np.isnan(matrix[0])):  # as in every undefined row
                everywhere[row] = not np.isnan(matrix[row]).all()
            return matrix, everywhere
        if self.distance == "cosine" and any(var.is_discrete for var in data.domain.attributes):
            self.messages.append(IGNORING_CATEGORICAL)
            data = remove_discrete_features(data)
        _check_values(data)
        if self.distance == "manhattan":
            return data, everywhere
        if self.distance == "cosine":
            return directions(data)
        return EuclideanDistances.of(data), everywhere

    def _silhouettes(
        self, distances: Any, rows: np.ndarray, codes: np.ndarray, kind: str, on_rows: Callable
    ) -> np.ndarray:
        """The silhouettes of ``rows``, which are in the clusters ``codes``."""
        if self.distance == "manhattan":
            return manhattan_silhouettes(distances, rows, codes, on_rows)
        if self.matrix is not None:
            distances = MatrixDistances(distances, rows)
        elif len(rows) < len(distances):
            distances = distances.of_rows(rows)
        if self.distance == "cosine":
            return cosine_silhouettes(distances, codes, on_rows)
        if kind == SIMPLIFIED:
            return simplified_silhouette(distances, codes, on_rows=on_rows)
        try:
            return exact_silhouettes(distances, [codes], on_rows)[0]
        except ValueError as exc:
            raise RecipeError(MISSING_IN_MATRIX) from exc


def _check_values(data: Table) -> None:
    """Refuse a table whose values give no distances."""
    X, sparse = data.X, hasattr(data.X, "tocsc")
    values = X.tocsc().data if sparse else X
    if not X.shape[1] or (not sparse and np.isnan(X).all()):
        raise RecipeError(NO_FEATURES)
    if sparse and np.isnan(values).any():
        raise RecipeError(MISSING_IN_SPARSE)
    with np.errstate(invalid="ignore"):
        if not (np.abs(values) > LARGEST).any():
            return
    names = [
        var.name for i, var in enumerate(data.domain.attributes) if (abs(X[:, [i]]) > LARGEST).sum()
    ]
    raise RecipeError(TOO_LARGE.format(", ".join(names)))
