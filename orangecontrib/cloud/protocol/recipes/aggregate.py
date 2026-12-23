"""Cloud Aggregate Columns' recipe: a column computed from other ones row by row.

:class:`AggregatedColumn` adds the column that Orange's Aggregate Columns adds
(adapted from Orange 3.41, GPL-3.0-or-later:
``Orange/widgets/data/owaggregatecolumns.py``, whose module needs Qt). As there,
it is a plain column without a formula: a model trained on it can use other data
that has a column with the same name, for example from the same widget. In a
table with sparse features, Orange's widget gives a column of missing values, and
this one the right ones.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from Orange.data import ContinuousVariable, Domain, Table, TimeVariable, Variable
from Orange.data.util import get_unique_names
from Orange.preprocess.preprocess import Preprocess

from orangecontrib.cloud.protocol.memory import array_bytes

__all__ = ["OPERATIONS", "AggregatedColumn", "Operation", "new_variable"]

#: Values aggregated at a time, so that the copies of them stay small, and how
#: many copies there are at most, with those that NumPy makes (measured for the
#: median, rounded up).
VALUES_AT_ONCE = 2_000_000
WORKING_COPIES = 5


def _count_nonzero(values: np.ndarray, axis: int) -> np.ndarray:
    return np.count_nonzero(np.nan_to_num(values), axis=axis)


class Operation(NamedTuple):
    """One of Aggregate Columns' operations."""

    name: str
    function: Callable[..., np.ndarray]
    keeps_time: bool = False  #: of time columns only, the result is a time too


#: The operations by the values of the widget's setting. Missing values are left out.
OPERATIONS = {
    "Sum": Operation("Sum", np.nansum),
    "Product": Operation("Product", np.nanprod),
    "Min": Operation("Minimal value", np.nanmin, True),
    "Max": Operation("Maximal value", np.nanmax, True),
    "Mean": Operation("Mean value", np.nanmean, True),
    "Variance": Operation("Variance", np.nanvar),
    "Median": Operation("Median", np.nanmedian, True),
    "Count non-zero": Operation("Count non-zero", _count_nonzero),
}


def new_variable(
    domain: Domain, variables: Sequence[Variable], operation: str, name: str
) -> ContinuousVariable:
    """The new column of a table with ``domain``. If the table has a column
    called ``name``, the new one gets a number, as in Orange."""
    times = all(isinstance(var, TimeVariable) for var in variables)
    kind = TimeVariable if times and OPERATIONS[operation].keeps_time else ContinuousVariable
    return kind(get_unique_names(domain, name))


class AggregatedColumn(Preprocess):
    """The table with a new feature: the ``operation`` (a key of
    :data:`OPERATIONS`) of the values in ``columns`` (their names) of each row."""

    def __init__(self, columns: Sequence[str], operation: str, name: str):
        self.columns = tuple(columns)
        self.operation = operation
        self.name = name

    def result_bytes(self, data: Table) -> int:
        """The memory of the new features and the new column, or that of
        computing it if it is more: the values of sparse features and numbers in
        meta columns are copied first."""
        n_rows, n_columns = len(data), len(self.columns)
        copied = sum(sp.issparse(data.X) or data.domain.index(c) < 0 for c in self.columns)
        working = WORKING_COPIES * min(VALUES_AT_ONCE, n_rows * n_columns)
        return max(array_bytes(data) + 16 * n_rows, 8 * ((1 + copied) * n_rows + working))

    def _aggregated(self, data: Table) -> np.ndarray:
        columns = [data.get_column(name) for name in self.columns]
        function = OPERATIONS[self.operation].function
        n_rows = max(1, VALUES_AT_ONCE // len(columns))
        result = np.empty(len(data))
        for start in range(0, len(data), n_rows):
            rows = slice(start, start + n_rows)
            # Row by row in memory, as in Orange: the order in which NumPy adds
            # numbers, and so the last digits, depend on it.
            values = np.empty((len(result[rows]), len(columns)))
            for i, column in enumerate(columns):
                values[:, i] = column[rows]
            result[rows] = function(values, axis=1)
        return result

    def __call__(self, data: Table) -> Table:
        """``data`` with the new column; without rows, as it is, as in Orange."""
        if not len(data):
            return data[:]
        variables = [data.domain[name] for name in self.columns]
        var = new_variable(data.domain, variables, self.operation, self.name)
        column = self._aggregated(data)
        result = data.add_column(var, column)
        if sp.issparse(result.X):
            # Orange's add_column writes the values into a copy of a sparse
            # column, so they would all be missing.
            with result.unlocked_reference():
                result.X = sp.hstack([data.X, sp.csr_matrix(column[:, None])], format="csr")
        return result
