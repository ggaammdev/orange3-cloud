"""The output of Cloud Manifold Learning, as Orange's Manifold Learning gives it: the table with
new meta columns C0, C1, ... that place each row.

As with the outliers (:mod:`.outliers`), the recipe doesn't find the places. A ``manifold`` job
has found them, and left them on the machine: an array with a row for each row of the table. The
recipe names it by its ID. The new columns have no formula, as in Orange: other data has missing
values there.
"""

from __future__ import annotations

from typing import Any

from Orange.data import ContinuousVariable, Domain, Table
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import feature_bytes
from orangecontrib.cloud.protocol.recipes.found import UsesFound
from orangecontrib.cloud.protocol.recipes.selection import filled, meta_bytes

__all__ = ["EmbeddingColumns"]


class EmbeddingColumns(UsesFound, Preprocess):
    """The table with a new meta column for each of the ``n_components`` that a job
    ``found``."""

    GONE = (
        "The embedding is no longer known on the cloud machine. Compute it again with Cloud "
        "Manifold Learning."
    )
    OTHER_ROWS = "The embedding was computed for {:,} rows, but the table has {:,}."

    def __init__(self, found: Any, n_components: int):
        self.found, self.n_components = found, n_components

    def domain(self, domain: Domain) -> Domain:
        """The columns of the result for a table with ``domain``."""
        names = get_unique_names(domain, [f"C{i}" for i in range(self.n_components)])
        new = (ContinuousVariable(name) for name in names)
        return Domain(domain.attributes, domain.class_vars, (*domain.metas, *new))

    def result_bytes(self, data: Table) -> int:
        """The memory for a new array of the metas, and for sparse features."""
        for_row = meta_bytes(data.domain, self.n_components) + 8 * self.n_components
        return for_row * len(data) + feature_bytes(data)

    def __call__(self, data: Table) -> Table:
        return filled(data, self.domain(data.domain), list(self.found_for(data).T))
