"""Eigenvectors of large matrices, for Cloud Manifold Learning: some of the largest ones of a
matrix that is only multiplied with vectors, and some of the smallest ones of a dense,
symmetric matrix without negative eigenvalues.

ARPACK finds them, as it does for scikit-learn. For the smallest ones it needs the matrix
divided into two triangles. scikit-learn's way takes several copies of the matrix, or makes a
sparse one nearly as large, on one core. :class:`Triangle` puts the one triangle that a
symmetric matrix needs in the place of the matrix, block by block with NumPy's matrix products,
which use all cores. So a job needs the memory for one matrix, shows how far it is, and can be
cancelled.
"""

from __future__ import annotations

import mmap
from collections.abc import Callable

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

from orangecontrib.cloud.server.ops.parallel import Report

__all__ = ["NotFound", "Triangle", "largest", "shared_matrix", "signed", "smallest"]

#: Rows of a block of the triangle.
BLOCK = 1024
#: The seed of the vector that the search begins with.
RANDOM_STATE = 0
#: At least this many vectors for ARPACK to combine. With fewer, a matrix with many equal
#: eigenvalues takes hundreds of times as long.
LEAST_VECTORS = 60
#: How often ARPACK starts again at most, if the user doesn't say it.
MOST_STARTS = 100
#: How exact the search is with a :class:`Triangle`, which can't be exact for a matrix with
#: eigenvalues near 0. The error of the vectors is far smaller, if they are determined at all.
SOLVED = 1e-7


class NotFound(ArithmeticError):
    """The search for the eigenvectors didn't come to an end."""


def shared_matrix(n_rows: int, dtype: type) -> np.ndarray:
    """A new matrix of ``n_rows`` x ``n_rows`` numbers that forked processes can fill. Its
    memory is free again as soon as nothing uses it."""
    size = n_rows * n_rows * np.dtype(dtype).itemsize
    return np.frombuffer(mmap.mmap(-1, size), dtype=dtype).reshape(n_rows, n_rows)


class Triangle:
    """The lower triangle whose product with itself, turned, is the symmetric ``matrix``. It
    takes the place of the matrix's lower triangle. Raises NumPy's ``LinAlgError`` if the matrix
    has eigenvalues that aren't positive."""

    def __init__(self, matrix: np.ndarray, report: Report):
        self.matrix, n = matrix, len(matrix)
        self.blocks = [slice(i, min(i + BLOCK, n)) for i in range(0, n, BLOCK)]
        for i, block in enumerate(self.blocks):
            report(n**3 - (n - block.start) ** 3, n**3)
            corner = cholesky(matrix[block, block], lower=True, check_finite=False)
            matrix[block, block] = corner
            below = matrix[block.stop :, block]
            below[:] = solve_triangular(corner, below.T, lower=True, check_finite=False).T
            for other in self.blocks[i + 1 :]:
                left = matrix[other.start :, block]
                matrix[other.start :, other] -= left @ matrix[other, block].T

    def solve(self, vector: np.ndarray) -> np.ndarray:
        """The vector whose product with the matrix is ``vector``."""
        found = vector.copy()
        for block in self.blocks:
            corner, part = self.matrix[block, block], found[block]
            part[:] = solve_triangular(corner, part, lower=True, check_finite=False)
            found[block.stop :] -= self.matrix[block.stop :, block] @ part
        for block in reversed(self.blocks):
            corner, part = self.matrix[block, block], found[block]
            part -= self.matrix[block.stop :, block].T @ found[block.stop :]
            part[:] = solve_triangular(corner, part, lower=True, trans="T", check_finite=False)
        return found


def largest(
    product: Callable[[np.ndarray], np.ndarray],
    n_rows: int,
    n_vectors: int,
    report: Report,
    tolerance: float = 0.0,
    max_iter: int = MOST_STARTS,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``n_vectors`` largest eigenvalues of a symmetric matrix, the largest first, and
    their eigenvectors as columns. ``product`` multiplies the matrix with a vector, up to a
    relative error of about ``tolerance``."""
    n_used = min(n_rows, max(2 * n_vectors + 1, LEAST_VECTORS))
    n_products = 0

    def multiplied(vector: np.ndarray) -> np.ndarray:
        nonlocal n_products
        report(min(n_products, 3 * n_used), 3 * n_used + 1)
        n_products += 1
        return product(vector.ravel())

    operator = LinearOperator((n_rows, n_rows), matvec=multiplied, dtype=np.float64)
    start = np.random.RandomState(RANDOM_STATE).uniform(-1, 1, n_rows)
    try:
        values, vectors = eigsh(
            operator,
            n_vectors,
            which="LA",
            v0=start,
            ncv=n_used,
            maxiter=max_iter,
            tol=tolerance,
        )
    except ArpackNoConvergence as exc:
        raise NotFound(str(exc)) from exc
    return values[::-1], vectors[:, ::-1]


def smallest(
    matrix: np.ndarray,
    known: np.ndarray,
    n_vectors: int,
    shift: float,
    report: Report,
    max_iter: int = MOST_STARTS,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``n_vectors`` smallest eigenvalues of a ``matrix`` without negative ones, the smallest
    first, and their eigenvectors as columns, but for the ``known`` one whose eigenvalue is 0.
    ``shift`` makes all eigenvalues positive. The matrix isn't there any more then."""
    matrix.flat[:: len(matrix) + 1] += shift
    known = known / np.linalg.norm(known)
    triangle = Triangle(matrix, lambda done, total: report(2 * done // 3, total))

    def without_known(vector: np.ndarray) -> np.ndarray:
        return vector - known * (known @ vector)

    values, vectors = largest(
        lambda vector: without_known(triangle.solve(without_known(vector))),
        len(matrix),
        n_vectors,
        lambda done, total: report(2 * total + done, 3 * total),
        SOLVED,
        max_iter,
    )
    return 1 / values - shift, vectors


def signed(vectors: np.ndarray) -> np.ndarray:
    """The ``vectors``, turned so that the largest number of each is positive, as
    scikit-learn does it."""
    largest_ones = np.nanargmax(np.abs(vectors), axis=0)
    signs = np.sign(vectors[largest_ones, np.arange(vectors.shape[1])])
    return vectors * np.where(signs == 0, 1, signs)
