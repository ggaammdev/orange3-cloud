"""A column's values and how many rows have each, counted on all rows.

The recipes that need them count when the machine fits them
(:func:`value_counts`), and the add-on shows the same counts, which it gets
from the ``values`` statistics (:meth:`ValueCounts.from_stats`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
from Orange.data import Table, Variable

__all__ = ["ValueCounts", "value_counts"]


class ValueCounts(NamedTuple):
    """A column's values and how many rows have each, counted on all rows."""

    #: A categorical column's values; the distinct values of a numeric or
    #: text column, sorted, in the order Edit Domain's "as categorical" gives.
    values: Sequence[Any]
    counts: np.ndarray  #: the number of rows with each value
    #: Indices into ``values``, in the order the values first appear in the
    #: rows (Edit Domain counts with a ``Counter``, which keeps that order
    #: for equal counts). Values that no row has aren't in it.
    first_seen: np.ndarray
    missing: int  #: the number of rows where the column is missing

    @classmethod
    def from_stats(cls, column: Mapping[str, Any]) -> ValueCounts | None:
        """The counts in a column of the ``values`` statistics; ``None`` when
        the column has too many values to list."""
        if column.get("values") is None:
            return None
        return cls(*(column[name] for name in cls._fields))


def value_counts(table: Table, var: Variable) -> ValueCounts:
    """The values of ``var`` and their counts on all rows of ``table``."""
    column = table.get_column(var)
    if var.is_string:
        column = np.asarray(column, dtype=object)
        defined = column != var.Unknown
    else:
        column = np.asarray(column, dtype=float)
        defined = ~np.isnan(column)
    found = column[defined]
    if var.is_discrete:
        codes = found.astype(int)
        values: Sequence[Any] = tuple(var.values)
        counts = np.bincount(codes, minlength=len(values))
        seen, first = np.unique(codes, return_index=True)
    else:
        values, first, counts = np.unique(found, return_index=True, return_counts=True)
        seen = np.arange(len(values))
    order = np.argsort(first, kind="stable")
    return ValueCounts(values, counts, seen[order], int(len(column) - np.sum(defined)))
