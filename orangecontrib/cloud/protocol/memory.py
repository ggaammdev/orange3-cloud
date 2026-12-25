"""Memory estimates that both sides make: of a table, and before a job that may
not fit (the ``distances`` and ``mds`` jobs and the clustering of distances, whose
matrices grow with the square of the number of items)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

__all__ = [
    "DISTANCE_DATA_COPIES",
    "DISTANCE_METRICS",
    "MDS_MATRICES",
    "array_bytes",
    "distances_memory_bytes",
    "distances_too_large_message",
    "linkage_memory_bytes",
    "linkage_too_large_message",
    "mds_memory_bytes",
    "mds_too_large_message",
    "table_arrays",
    "table_memory",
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
