"""The χ² numbers of two columns, from how many rows have each pair of their values:
the Sieve Diagram draws them, and the machine scores pairs of columns by them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

__all__ = ["ChiSquare"]


@dataclass(frozen=True, eq=False)
class ChiSquare:
    """The numbers of Orange's Sieve Diagram (its ``ChiSqStats``)."""

    observed: np.ndarray  #: the rows with each pair of values
    expected: np.ndarray  #: the same if the two columns were independent
    residuals: np.ndarray  #: standardized (Pearson) residuals of ``observed``
    row_shares: np.ndarray  #: the share of the rows with each value of the first column
    column_shares: np.ndarray  #: the same for the second one
    n: float  #: the rows that have both values
    chisq: float
    dof: int  #: degrees of freedom, with the values that no row has, as in Orange
    p: float  #: NaN if there is nothing to test, as with a constant column

    @classmethod
    def of(cls, observed: np.ndarray) -> ChiSquare:
        """The numbers of a table of counts."""
        observed = np.asarray(observed, dtype=float)
        dof = (observed.shape[0] - 1) * (observed.shape[1] - 1)
        n = float(observed.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            row_shares, column_shares = observed.sum(axis=1) / n, observed.sum(axis=0) / n
            expected = np.outer(row_shares, column_shares) * n
            residuals = np.nan_to_num((observed - expected) / np.sqrt(expected))
        chisq = float(np.sum(residuals**2))
        p = float(chi2.sf(chisq, dof)) if observed.size else np.nan
        return cls(observed, expected, residuals, row_shares, column_shares, n, chisq, dof, p)
