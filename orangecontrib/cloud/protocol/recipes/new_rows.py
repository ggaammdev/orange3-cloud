"""IDs for the rows that a recipe makes (a row for each group, a turned table, ...).

Orange gives every new row an ID (``Table.ids``), counted up from 0 in each process,
and widgets such as Select by Data Index find a row in another table by it. A recipe
can't take the next numbers, because the machine may make its result again, and a
table then has to have the same rows. Nor can it take IDs of the rows that it read:
the new rows would match these. :func:`new_row_ids` gives IDs that depend only on the
recipe and its table.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from Orange.data import Table

from orangecontrib.cloud.protocol.pickles import stable_digest
from orangecontrib.cloud.protocol.table_file import content_key

__all__ = ["FIRST_ID", "new_row_ids"]

#: Orange's own IDs never get this high, and there is room for as many above it.
FIRST_ID = 2**62
#: The new rows of a table: more than any machine can hold.
MOST_ROWS = 2**40
#: The rows, evenly spread, whose values tell tables with the same row IDs apart: reading
#: all of a table with 50 million rows would take longer than some recipes.
ROWS_READ = 50_000
#: What a recipe notes about one table while it runs, besides the attributes whose
#: names begin with "_", and the other tables that it uses. The rest are its settings.
NOTES = frozenset({"messages", "size_reason", "others"})


def new_row_ids(recipe: Any, data: Table, n_rows: int) -> np.ndarray:
    """IDs for the ``n_rows`` new rows that ``recipe`` makes from ``data``: the same
    ones each time, and other ones than those of any loaded table's rows. They follow
    a number made from the recipe's class and settings, the IDs of the rows of ``data``
    and the values of :data:`ROWS_READ` of them, so the new rows of another recipe or
    table have other ones too, also of one with the same rows and shuffled values (two
    tables of a million rows share some with a chance of 1 to 2,000,000,000,000). The
    other tables of a ``TablesRecipe`` count as ``data`` does."""
    settings = {
        name: value
        for name, value in sorted(vars(recipe).items())
        if not name.startswith("_") and name not in NOTES
    }
    hashed = hashlib.sha256(stable_digest((type(recipe).__qualname__, settings)).encode())
    for table in (data, *getattr(recipe, "tables", ())):
        hashed.update(np.ascontiguousarray(table.ids))
        hashed.update(content_key(table[:: max(1, len(table) // ROWS_READ)]).encode())
    start = int.from_bytes(hashed.digest()[:8], "big") % (FIRST_ID - MOST_ROWS)
    return np.arange(FIRST_ID + start, FIRST_ID + start + n_rows, dtype=np.int64)
