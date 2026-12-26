"""Memory estimates that both sides make: of a table, and before a job that may
not fit (the ``distances`` and ``mds`` jobs and the clustering of distances, whose
matrices grow with the square of the number of items, and so do some of the ``manifold``
job's)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

from orangecontrib.cloud.protocol.jobs import ManifoldParams

__all__ = [
    "DISTANCE_DATA_COPIES",
    "DISTANCE_METRICS",
    "FEW_ROWS",
    "MDS_MATRICES",
    "array_bytes",
    "distances_memory_bytes",
    "distances_too_large_message",
    "embedding_memory_bytes",
    "embedding_too_large_message",
    "feature_bytes",
    "linkage_memory_bytes",
    "linkage_too_large_message",
    "mds_memory_bytes",
    "mds_too_large_message",
    "prepared_columns",
    "sparse_bytes",
    "table_arrays",
    "table_memory",
    "transform_bytes",
]

#: Cells looked at in each part of a table to estimate its text's memory, and
#: the least rows of them.
SAMPLED_CELLS, SAMPLED_ROWS = 10_000, 100


def _objects_memory(array: Any) -> int:
    """Estimated memory of the Python objects (text, and numbers in meta
    columns) in an object array, from evenly spaced rows, column by column:
    one column may hold long texts and the next none. An object that several
    of these cells share (a text that repeats, a missing value) counts once, so
    a column of few different texts counts little."""
    if not array.size:
        return 0
    matrix = array.reshape(len(array), -1)
    n_rows, n_columns = matrix.shape
    sample = matrix[:: max(1, n_rows // max(SAMPLED_ROWS, SAMPLED_CELLS // n_columns))]
    total = 0.0
    for column in sample.T:
        sizes = {id(value): sys.getsizeof(value) for value in column}
        total += sum(sizes.values()) / len(column) * n_rows
    return int(total)


def table_arrays(table: Any) -> Iterator[Any]:
    """The table's NumPy arrays (three for each sparse one)."""
    for array in (table.X, table.Y, table.metas, table.W):
        if hasattr(array, "indices"):  # scipy.sparse
            yield from (array.data, array.indices, array.indptr)
        else:
            yield array


def array_bytes(table: Any) -> int:
    """Memory of a table's arrays, without the text that meta columns hold."""
    return sum(array.nbytes for array in table_arrays(table))


def table_memory(table: Any) -> int:
    """Memory of a table's arrays, including the text in object arrays."""
    total = 0
    for name in ("X", "Y", "metas", "W"):
        array = getattr(table, name, None)
        if array is None:
            continue
        if hasattr(array, "data") and hasattr(array, "indices"):  # scipy.sparse
            total += array.data.nbytes + array.indices.nbytes + array.indptr.nbytes
        else:
            total += getattr(array, "nbytes", 0)
            if getattr(getattr(array, "dtype", None), "kind", "") == "O":
                total += _objects_memory(array)
    return total


def _stay_sparse(variables: Any) -> bool:
    """Whether Orange gives a table with these features sparse ones, whatever those are that
    they come from: if more than two thirds are marked as sparse."""
    return 3 * sum(var.sparse for var in variables) > 2 * len(variables)


def sparse_bytes(matrix: Any) -> int:
    """The memory of a sparse matrix; 0 for an array."""
    if not hasattr(matrix, "indices"):
        return 0
    return sum(array.nbytes for array in (matrix.data, matrix.indices, matrix.indptr))


def feature_bytes(table: Any) -> int:
    """The memory for the features of a ``table`` that gets other columns next to them. None, as
    both tables share them, unless they are sparse: Orange copies those, and makes them dense if
    they aren't marked as sparse, as in the table of a ``.basket`` file."""
    X, features = table.X, table.domain.attributes
    if not hasattr(X, "tocsr"):
        return 0
    copy = sparse_bytes(X)
    if not _stay_sparse(features):
        return copy + 8 * len(table) * len(features)
    # The parts that it is put together from have places with 64 bits in SciPy 1.15.
    return copy + copy * 4 // 3


def transform_bytes(table: Any, domain: Any) -> int:
    """The memory of ``table`` transformed to ``domain``, about, and at most:
    columns in the same places share their arrays."""
    columns, before = (len(d.variables) + len(d.metas) for d in (domain, table.domain))
    needed = array_bytes(table) * columns // max(1, before)
    if hasattr(table.X, "tocsr") and not _stay_sparse(domain.attributes):
        needed += 8 * len(table) * len(domain.attributes)
    numbers = sum(var.is_primitive() for var in domain.metas)
    if numbers < len(domain.metas):  # next to text they become Python's, of 24 bytes each
        needed += 24 * numbers * len(table)
    return needed


#: The metrics of the ``distances`` job (Orange's ``Orange.distance``
#: classes), with the memory each needs while computing, in matrices of
#: n x n x 8 bytes (measured peaks of Orange's code, rounded up).
DISTANCE_METRICS: dict[str, float] = {
    "euclidean": 2.1,
    "manhattan": 1.2,
    "cosine": 2.1,
    "mahalanobis": 1.6,
    "hamming": 1.6,
    "pearson": 3.1,
    "pearson_absolute": 3.1,
    "spearman": 5.1,
    "spearman_absolute": 5.1,
    "jaccard": 2.1,
}
#: Copies of the data (imputed, normalized, ...) while computing.
DISTANCE_DATA_COPIES = 4


def distances_memory_bytes(n_items: int, metric: str, data_bytes: int = 0) -> int:
    """Memory the ``distances`` job needs for ``n_items`` rows or columns:
    the metric's working matrices and copies of the data (``data_bytes``)."""
    factor = DISTANCE_METRICS.get(metric, max(DISTANCE_METRICS.values()))
    return int(factor * n_items * n_items * 8 + DISTANCE_DATA_COPIES * data_bytes)


def distances_too_large_message(n_items: int, axis: str, needed: int, free: int) -> str:
    """Why the machine won't compute distances between ``n_items`` rows or
    columns (``axis``): they need ``needed`` bytes, it can give them ``free``."""
    gb = 1024**3
    return (
        f"Distances between {n_items:,} {axis} need about {needed / gb:.1f} GB of memory "
        f"(the matrix itself is {n_items * n_items * 8 / gb:.1f} GB), but the cloud machine "
        f"can give it {free / gb:.1f} GB. Use a machine with more memory (Cloud settings…) "
        f"or fewer {axis}."
    )


#: Copies of the matrix's upper triangle that a hierarchical clustering makes (measured
#: peak memory: single linkage reads it, the others work on a copy), plus a margin.
LINKAGE_COPIES = {"single": 1.2}
LINKAGE_COPIES_DEFAULT = 2.2


def linkage_memory_bytes(n_items: int, linkage: str) -> int:
    """Memory that the ``linkage`` of ``n_items`` items needs besides the distances: the
    upper triangle of the matrix and SciPy's working copy."""
    triangle = n_items * (n_items - 1) // 2 * 8
    return int(LINKAGE_COPIES.get(linkage, LINKAGE_COPIES_DEFAULT) * triangle)


def linkage_too_large_message(n_items: int, linkage: str, axis: str, needed: int, free: int) -> str:
    """Why the machine won't cluster ``n_items`` rows or columns (``axis``)."""
    gb = 1024**3
    return (
        f"Hierarchical clustering ({linkage} linkage) of {n_items:,} {axis} needs about "
        f"{needed / gb:.1f} GB of memory besides the distances, but the cloud machine can "
        f"give it {free / gb:.1f} GB. Use a machine with more memory (Cloud settings…) "
        f"or fewer {axis}."
    )


#: Working memory of the ``mds`` job (scikit-learn's SMACOF), in matrices of
#: n x n x 8 bytes besides the distances (measured peak 5.5, rounded up).
MDS_MATRICES = 6.0


def mds_memory_bytes(n_items: int, data_bytes: int | None = None) -> int:
    """Memory the ``mds`` job needs for ``n_items`` items: SMACOF's working
    matrices and, when it computes the distances from data of ``data_bytes``,
    the distances and copies of the data."""
    if data_bytes is None:
        return int(MDS_MATRICES * n_items * n_items * 8)
    return int((MDS_MATRICES + 1) * n_items * n_items * 8 + DISTANCE_DATA_COPIES * data_bytes)


def mds_too_large_message(n_items: int, axis: str, needed: int, free: int) -> str:
    """Why the machine won't run MDS on ``n_items`` rows or columns (``axis``)."""
    gb = 1024**3
    return (
        f"MDS of {n_items:,} {axis} needs about {needed / gb:.1f} GB of memory, but the cloud "
        f"machine can give it {free / gb:.1f} GB. Use a machine with more memory "
        f"(Cloud settings…) or fewer {axis}."
    )


#: Up to so many rows, the ``manifold`` job compares them with the calls of Orange's code, and
#: keeps the lengths of their paths with 64 bits.
FEW_ROWS = 10_000
#: Copies of the prepared data that a ``manifold`` job makes, with room for its small arrays.
EMBEDDING_DATA_COPIES = 4
#: Its memory for comparing the rows, also for finding the nearest ones of a large table.
COMPARING_BYTES, SEARCH_BYTES = 0.2e9, 0.8e9
#: For a row: t-SNE's, and for each unit of the perplexity; for a neighbor of Isomap and
#: Locally Linear Embedding; and to divide a matrix into triangles.
TSNE_ROW_BYTES, TSNE_NEAR_BYTES, NEIGHBOR_BYTES, TRIANGLE_BYTES = 1500, 210, 80, 16_384


def prepared_columns(domain: Any) -> int:
    """How many columns of numbers Orange makes of the features at most: one for each value of
    a categorical one."""
    return sum(len(var.values) if var.is_discrete else 1 for var in domain.attributes)


def _embedding_bytes(params: ManifoldParams, n_rows: int) -> tuple[float, float, float]:
    """The memory that the method needs for each two rows, for each row, and once."""
    search = SEARCH_BYTES if n_rows > FEW_ROWS else COMPARING_BYTES
    neighbors = NEIGHBOR_BYTES * params.n_neighbors
    if params.method == "tsne":
        for_row = TSNE_ROW_BYTES + TSNE_NEAR_BYTES * params.perplexity
        # With the other metrics, all pairs are compared, also of a small table.
        return 0, for_row, 0 if params.metric in ("euclidean", "manhattan") else SEARCH_BYTES
    if params.method == "mds":
        return 0, 0, COMPARING_BYTES
    if params.method == "lle":
        return 8, neighbors + TRIANGLE_BYTES, search
    if params.method == "isomap":
        return (8 if n_rows <= FEW_ROWS else 4), neighbors, search
    if params.affinity == "rbf":
        return 8, TRIANGLE_BYTES, COMPARING_BYTES
    if n_rows <= FEW_ROWS:  # Orange's code also has their distances, all with 64 bits
        return 4, 0, search
    # Which rows are the nearest tenth, in both directions: from 2**31 of them on with 64 bits.
    return (1.1 if n_rows**2 < 10 * 2**31 else 2.2), 0, search


def embedding_memory_bytes(params: ManifoldParams, n_rows: int, n_columns: int) -> int:
    """Memory the ``manifold`` job needs to embed ``n_rows`` with ``n_columns`` numbers each (one
    for each value of a categorical column)."""
    for_pair, for_row, once = _embedding_bytes(params, n_rows)
    for_row += EMBEDDING_DATA_COPIES * 8 * n_columns
    return int(for_pair * n_rows**2 + for_row * n_rows + once)


def embedding_too_large_message(name: str, n_rows: int, needed: int, free: int) -> str:
    """Why the machine won't embed ``n_rows`` with the method ``name``."""
    gb = 1024**3
    return (
        f"{name} of {n_rows:,} rows needs about {needed / gb:.1f} GB of memory, but the cloud "
        f"machine can give it {free / gb:.1f} GB. Use a machine with more memory (Cloud "
        f"settings…), another method or fewer rows."
    )
