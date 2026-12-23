"""Values by group: the rows of a table, sorted by the group that they are in.

Orange computes many statistics of groups by calling a function once for each
group, which takes minutes when there are about as many groups as rows.
:meth:`Groups.compute` puts the groups that have the same number of rows into one
matrix instead and calls the function once for it. 1,000,000 rows can have at most
1,413 groups of different sizes, and the function gives what it gives for a single
group, to the last digit.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import numpy as np

__all__ = ["Groups"]

#: Values given to a function at a time, so that their copies stay small.
VALUES_AT_ONCE = 2_000_000


class Groups:
    """The rows of each group: ``rows``, first those of group 0, in their order, then
    those of group 1 and so on, and ``numbers``, the group of each of them. See
    :meth:`of`."""

    def __init__(self, rows: np.ndarray, numbers: np.ndarray, n_groups: int):
        self.rows = rows
        self.numbers = numbers
        #: How many rows each group has.
        self.sizes = np.bincount(numbers, minlength=n_groups)

    @classmethod
    def of(cls, numbers: np.ndarray, n_groups: int) -> Groups:
        """The groups of a table's rows: ``numbers`` has the group of each row, from
        0, and -1 for a row that is in none."""
        rows = np.argsort(numbers, kind="stable")[np.count_nonzero(numbers < 0) :]
        return cls(rows, numbers[rows], n_groups)

    def __len__(self) -> int:
        return len(self.sizes)

    @cached_property
    def starts(self) -> np.ndarray:
        """Where each group starts in :attr:`rows`."""
        return np.cumsum(self.sizes) - self.sizes

    def where(self, keep: np.ndarray) -> Groups:
        """The same groups with only the rows for which ``keep`` is true. Some may
        then have none."""
        kept = keep[self.rows]
        return Groups(self.rows[kept], self.numbers[kept], len(self))

    def rows_at(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One row of each group that has any, by its place in the group (``places``
        has one for every group): the groups' numbers, and the rows."""
        found = np.flatnonzero(self.sizes)
        return found, self.rows[self.starts[found] + places[found]]

    def most_frequent(self, values: np.ndarray) -> np.ndarray:
        """Where each group has its most frequent value, the smallest one of several:
        the place of the first row with it, for :meth:`rows_at`. Missing numbers
        count as a value, the largest one."""
        values = values[self.rows]
        by_value = np.lexsort((values, self.numbers))
        values, numbers = values[by_value], self.numbers[by_value]
        # Runs of rows of a group with the same value, the longest of each group first.
        same = (values[1:] == values[:-1]) | (
            (values[1:] != values[1:]) & (values[:-1] != values[:-1])
        )
        first = np.ones(len(values), dtype=bool)
        first[1:] = ~same | (numbers[1:] != numbers[:-1])
        runs = np.flatnonzero(first)
        lengths = np.diff(np.append(runs, len(values)))
        by_length = np.lexsort((-lengths, numbers[runs]))
        _, longest = np.unique(numbers[runs][by_length], return_index=True)
        places = np.zeros(len(self), dtype=np.int64)
        found = np.flatnonzero(self.sizes)
        places[found] = by_value[runs[by_length[longest]]] - self.starts[found]
        return places

    def compute(
        self, values: np.ndarray, function: Callable[[np.ndarray], np.ndarray], empty: np.ndarray
    ) -> np.ndarray:
        """What ``function`` gives for the ``values`` (one per row of the table) of
        each group. It gets a matrix with the values of a group in each row, and
        returns one result for each. A group without rows has the value in
        ``empty``, an array of one, which also has the results' type."""
        results = np.repeat(empty, len(self))
        by_size = np.argsort(self.sizes, kind="stable")
        sizes, first = np.unique(self.sizes[by_size], return_index=True)
        # Without groups, np.split still gives a part.
        for size, same in zip(sizes, np.split(by_size, first[1:]), strict=False):
            step = max(1, VALUES_AT_ONCE // max(1, size))
            for start in range(0, len(same) if size else 0, step):
                part = same[start : start + step]
                places = self.starts[part][:, np.newaxis] + np.arange(size)
                results[part] = function(values[self.rows[places]])
        return results
