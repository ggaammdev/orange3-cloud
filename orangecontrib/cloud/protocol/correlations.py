"""Correlations between the numeric columns of a table: what the ``correlations`` job of
Cloud Correlations answers with, and which columns it compares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from Orange.data import Domain, Variable

__all__ = ["Correlations", "numeric_columns"]


def numeric_columns(domain: Domain) -> tuple[Variable, ...]:
    """The columns that Orange's Correlations compares, in its order."""
    columns = (*domain.class_vars, *domain.metas, *domain.attributes)
    return tuple(var for var in columns if var.is_continuous)


@dataclass(frozen=True, eq=False)
class Correlations:
    """The correlations of pairs of columns, the strongest first, and those that can't be
    computed (NaN) last."""

    #: Each pair's columns, as indices into the table's domain: the one whose name comes
    #: first in the alphabet, and the other one.
    first: np.ndarray
    second: np.ndarray
    correlation: np.ndarray
    #: The probability of a correlation at least as strong in rows without any.
    p_value: np.ndarray
    #: The same, corrected for the number of all pairs (the false discovery rate).
    fdr: np.ndarray
    #: How many pairs were compared. There can be more than these.
    n_pairs: int
    #: How many of all pairs have no correlation: fewer than two rows have values in both
    #: columns, or one of them is constant there or has infinite values.
    n_undefined: int
    #: The columns left out because they have the same number in each row, or none.
    constant: tuple[int, ...]

    def __len__(self) -> int:
        return len(self.correlation)
