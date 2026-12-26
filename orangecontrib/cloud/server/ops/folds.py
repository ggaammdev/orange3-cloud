"""Which rows learners are trained on and tested with: those that have a target value, and the
folds of a cross-validation (the jobs ``evaluate``, ``validate`` and ``permute``).

Orange's Test & Score removes the rows without a target value before it makes the folds. The
machine doesn't copy the table for that: these functions give row numbers of the whole table.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orangecontrib.cloud.server.ops.prepared_rows import refuse

__all__ = [
    "SAME_TARGET",
    "Folds",
    "Rows",
    "count",
    "make_folds",
    "rows_with_target",
    "target_of",
    "these",
]

SAME_TARGET = "All rows have the same target value, so there is nothing to predict."

#: Row numbers of a table; ``None`` for all rows.
Rows = np.ndarray | None

#: The rows to train on and those to predict, for each fold.
Folds = list[tuple[Any, Any]]


def rows_with_target(table: Any) -> Rows:
    """The rows of ``table`` that have a target value."""
    known = np.isfinite(table.Y)
    return None if known.all() else np.flatnonzero(known)


def count(table: Any, rows: Rows) -> int:
    """How many rows these are."""
    return len(table) if rows is None else len(rows)


def these(table: Any, rows: Rows) -> Any:
    """The table with only these rows: itself if they are all of them, and else a copy."""
    return table if rows is None else table[rows]


def target_of(table: Any, rows: Rows, name: str = "data") -> np.ndarray:
    """The target values of these rows (:func:`rows_with_target`) of a table that learners are
    trained on, which the error calls ``name``. Refuses it if there is nothing to learn."""
    target = table.Y if rows is None else table.Y[rows]
    if not len(target):
        raise refuse(f"No row of the {name} has a target value.")
    if table.domain.has_discrete_class and target.min() == target.max():
        raise refuse(SAME_TARGET)
    return target


def make_folds(validation: Any, target: np.ndarray, class_var: Any, rows: Rows = None) -> Folds:
    """The folds that Orange's ``validation`` makes for rows with these values of the
    ``target``, as numbers of the ``rows``. It needs nothing else of the table."""
    from Orange.data import Domain, Table

    only_target = Table.from_numpy(Domain([], class_var), np.empty((len(target), 0)), target)
    folds = validation.get_indices(only_target)
    return folds if rows is None else [(rows[train], rows[test]) for train, test in folds]
