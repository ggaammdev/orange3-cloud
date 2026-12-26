"""How the nearest rows of each row describe it, for Cloud Manifold Learning's Locally Linear
Embedding.

The embedding is the smallest eigenvectors of a matrix with a row and a column for each row of
the table. That matrix is a sum of small ones, one for each row, between the row and its nearest
rows. The classes of :data:`METHODS` compute the small ones as scikit-learn does it, but for many
rows at a time.

**Hessian eigenmap** has the same small matrices as "Local" (LTSA): scikit-learn uses all
directions that the tangent plane leaves, and not only those of the second derivatives, so with
the same nearest rows it finds the same embedding. Orange has it from there.
"""

from __future__ import annotations

import numpy as np

__all__ = ["METHODS", "LocalMatrices", "Modified", "Standard", "Tangent"]

#: scikit-learn's defaults, which Orange uses: how much is added to a problem with many
#: solutions, and below which length a vector is 0.
REGULARIZATION, SMALLEST_LENGTH = 1e-3, 1e-12


class LocalMatrices:
    """The small matrices of a method for an embedding with ``n_components``. It gets the
    differences ``near`` between some rows and their nearest ones: an array of rows, nearest
    rows and columns."""

    #: Whether :meth:`prepare` has to see all rows first.
    needs_all_rows = False
    #: Whether a row has a place because of its nearest rows. If not, it needs to be one of the
    #: nearest rows of another.
    places_row = True

    def __init__(self, n_components: int):
        self.n_components = n_components

    def prepare(self, near: np.ndarray) -> None:
        """Learn from some rows, before :meth:`of`."""

    def of(self, near: np.ndarray) -> np.ndarray:
        """The small matrices for some rows. The first row and column of each belong to the
        row itself, the others to its nearest ones."""
        raise NotImplementedError


def _directions(near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each row, the directions between its nearest ones as columns, the longest first,
    and the squares of the lengths, without those that are 0 for lack of columns."""
    if near.shape[1] > near.shape[2]:
        vectors, lengths, _ = np.linalg.svd(near, full_matrices=True)
        return vectors, lengths**2
    values, vectors = np.linalg.eigh(near @ near.transpose(0, 2, 1))
    return vectors[:, :, ::-1], np.maximum(values[:, ::-1], 0)


def _products(own: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The small matrices whose factors have the row ``own`` for the row itself, and the
    rows ``near`` for its nearest ones."""
    factors = np.concatenate([own[:, None], near], axis=1)
    return factors @ factors.transpose(0, 2, 1)


class Standard(LocalMatrices):
    """The shares of the nearest rows that add up to each row the best."""

    def of(self, near: np.ndarray) -> np.ndarray:
        products = near @ near.transpose(0, 2, 1)
        traces = np.trace(products, axis1=1, axis2=2)
        added = REGULARIZATION * np.where(traces > 0, traces, 1)
        places = np.arange(near.shape[1])
        products[:, places, places] += added[:, None]
        shares = np.linalg.solve(products, np.ones((*near.shape[:2], 1)))
        shares /= shares.sum(axis=1, keepdims=True)
        return _products(np.full((len(near), 1), -1.0), shares)


class Modified(LocalMatrices):
    """Several such shares for each row: as many as there are directions with nearly no
    length. What counts as that comes from all rows."""

    needs_all_rows = True

    def __init__(self, n_components: int):
        super().__init__(n_components)
        self._ratios: list[np.ndarray] = []

    def prepare(self, near: np.ndarray) -> None:
        squares = _directions(near)[1]
        long = squares[:, : self.n_components].sum(axis=1)
        self._ratios.append(squares[:, self.n_components :].sum(axis=1) / np.where(long, long, 1))

    def of(self, near: np.ndarray) -> np.ndarray:
        n_near = near.shape[1]
        directions, squares = _directions(near)
        added = REGULARIZATION * squares.sum(axis=1)[:, None]
        added = np.where(added > 0, added, 1)
        ones = directions.sum(axis=1)
        ones[:, : squares.shape[1]] /= squares + added
        ones[:, squares.shape[1] :] /= added
        shares = (directions @ ones[:, :, None])[:, :, 0]
        shares /= shares.sum(axis=1)[:, None]

        usual = np.median(np.concatenate(self._ratios))
        sums = np.cumsum(squares, axis=1)
        left = sums[:, -1:] / np.where(sums[:, :-1] > 0, sums[:, :-1], np.inf) - 1
        n_short = (left < usual).sum(axis=1) + n_near - squares.shape[1]
        is_short = np.arange(n_near) >= n_near - n_short[:, None]

        short = directions * is_short[:, None]
        ones = short.sum(axis=1)
        alphas = np.linalg.norm(ones, axis=1) / np.sqrt(np.maximum(n_short, 1))
        turned = alphas[:, None] * is_short - ones
        lengths = np.linalg.norm(turned, axis=1)[:, None]
        turned = np.where(lengths < SMALLEST_LENGTH, 0, turned / np.where(lengths > 0, lengths, 1))
        weights = short - 2 * (short @ turned[:, :, None]) * turned[:, None]
        weights += (1 - alphas)[:, None, None] * shares[:, :, None] * is_short[:, None]
        return _products(-is_short.astype(float), weights)


class Tangent(LocalMatrices):
    """What the plane that is nearest to the nearest rows leaves of them."""

    places_row = False

    def of(self, near: np.ndarray) -> np.ndarray:
        n_rows, n_near, _ = near.shape
        plane = np.empty((n_rows, n_near, self.n_components + 1))
        plane[:, :, 0] = 1 / np.sqrt(n_near)
        directions = _directions(near - near.mean(axis=1, keepdims=True))[0]
        plane[:, :, 1:] = directions[:, :, : self.n_components]
        # scikit-learn's LTSA leaves out this step, which only matters if rows are equal, and
        # there finds nothing of use. Its Hessian eigenmap has it.
        plane = np.linalg.qr(plane)[0]
        found = np.zeros((n_rows, n_near + 1, n_near + 1))
        found[:, 1:, 1:] = np.eye(n_near) - plane @ plane.transpose(0, 2, 1)
        return found


#: The methods by scikit-learn's names.
METHODS: dict[str, type[LocalMatrices]] = {
    "standard": Standard,
    "modified": Modified,
    "hessian": Tangent,
    "ltsa": Tangent,
}
