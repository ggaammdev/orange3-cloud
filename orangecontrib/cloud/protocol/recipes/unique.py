"""Cloud Unique's recipe: one row of each group of rows with the same values.

:class:`UniqueRows` gives the rows that Orange's Unique gives (adapted from Orange
3.41, GPL-3.0-or-later: ``Orange/widgets/data/owunique.py``, whose module needs
Qt). Orange collects the rows of each group in Python lists. This numbers the
groups with NumPy and pandas instead, which takes a fraction of the time and
memory when there are about as many groups as rows.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import IntEnum

import numpy as np
import pandas as pd
from Orange.data import Table
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import array_bytes

__all__ = ["Keep", "UniqueRows", "chosen_rows", "row_groups"]

#: Memory in bytes per row of the table: while the groups are found (up to 92 on
#: 1M rows; hash tables grow in steps), and what of it stays while the result is made.
GROUPING_BYTES, CHOSEN_BYTES = 130, 16


class Keep(IntEnum):
    """Which row of each group stays, in the order of Orange's options."""

    LAST = 0
    FIRST = 1
    MIDDLE = 2
    RANDOM = 3
    ONLY = 4  #: the row of a group of one; larger groups are left out


def _codes(column: np.ndarray) -> np.ndarray:
    """A number for each value of a text column, the same for equal ones."""
    seen: dict = {}
    codes = (seen.setdefault(value, len(seen)) for value in column)
    return np.fromiter(codes, dtype=np.int64, count=len(column))


def row_groups(columns: Iterable[np.ndarray], n_rows: int) -> np.ndarray:
    """The group of each row, numbered in the order in which they appear. Rows
    are in one group if they have equal values in all ``columns``. As in Orange,
    missing text is a value like any other, but a missing number, category or time
    equals no other one, so its row is alone in its group."""
    groups = np.zeros(n_rows, dtype=np.int64)
    alone = np.zeros(n_rows, dtype=bool)
    for column in columns:
        if column.dtype == object:
            codes = _codes(column)
        else:
            codes = pd.factorize(column)[0]  # -1: missing
            alone |= codes < 0
        # Fewer than n_rows**2 pairs, and numbered anew after each column.
        groups = pd.factorize(groups * (codes.max(initial=0) + 1) + codes)[0]
    groups[alone] = n_rows + np.arange(np.count_nonzero(alone))
    return pd.factorize(groups)[0]


def chosen_rows(groups: np.ndarray, keep: Keep, seed: int | None = None) -> np.ndarray:
    """The rows that stay of the ``groups`` (see :func:`row_groups`), in their
    order. ``seed``: for :attr:`Keep.RANDOM`, which then draws the rows that
    Orange's widget draws after ``numpy.random.seed(seed)``."""
    sizes = np.bincount(groups)
    by_group = np.argsort(groups, kind="stable")
    first = np.cumsum(sizes) - sizes  # in by_group
    if keep == Keep.ONLY:
        return np.sort(by_group[first[sizes == 1]])
    if keep == Keep.RANDOM:
        place = np.random.RandomState(seed).randint(0, sizes)
    else:
        place = {Keep.LAST: sizes - 1, Keep.FIRST: 0, Keep.MIDDLE: sizes // 2}[keep]
    return np.sort(by_group[first + place])


class UniqueRows(Preprocess):
    """One row of each group of rows with equal values in ``columns`` (their
    names), as Orange's Unique chooses it, or the rows that are alone in their
    group."""

    def __init__(self, columns: Sequence[str], keep: int, seed: int | None = None):
        self.columns = tuple(columns)
        self.keep = Keep(keep)
        self.seed = seed

    def result_bytes(self, data: Table) -> int:
        """The memory that finding the groups needs, or the result if it is
        more: at most all rows, with their IDs."""
        result = array_bytes(data) + (8 + CHOSEN_BYTES) * len(data)
        return max(GROUPING_BYTES * len(data), result)

    def __call__(self, data: Table) -> Table:
        """The rows of ``data`` that stay."""
        groups = row_groups((data.get_column(name) for name in self.columns), len(data))
        return data[chosen_rows(groups, self.keep, self.seed)]
