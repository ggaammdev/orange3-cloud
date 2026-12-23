"""Making room: derived tables are dropped when work needs their memory.

The worker keeps every table that a ``derive`` job made, so that the same
steps aren't replayed twice. They would fill its memory: each selection in a
Cloud viewer that a widget uses is one. So work that needs more memory than
is free calls :func:`make_room` first, which drops derived tables until it
fits. While there is enough memory, nothing is dropped.

* Only tables in ``WorkerStore.rebuildable`` may go: those that the add-on can
  have made again, with the same rows, from their parent and steps. Loaded
  tables and the results of other jobs always stay.
* Tables that a job (queued ones too) or a request is using stay
  (``WorkerStore.in_use``).
* The tables unused longest go first, and a table made from another one goes
  before it. A table that was used in the last :data:`RECENT_SECONDS` is
  waited for: a widget that just got its ID is about to use it.
* A table that shares its arrays with one that stays (a slice of it, or its
  annotated rows) frees only its own arrays, and stays if it has none.

A widget whose table is gone gets ``not_found``. Its handle has the recorded
steps, so it resolves them again and gets the same table under a new ID.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator
from typing import Any

import numpy as np

from orangecontrib.cloud.server.resources import memory_budget
from orangecontrib.cloud.server.worker import JobContext, WorkerStore

__all__ = ["RECENT_SECONDS", "array_bytes", "make_room"]

#: Tables used this recently stay for the widget that got their ID: more than
#: the time between its polls of a finished job, and between its requests.
RECENT_SECONDS = 5.0
#: How long to wait at most until no table was used recently.
MAX_WAIT_SECONDS = 60.0


def _arrays(table: Any) -> Iterator[np.ndarray]:
    """The table's arrays (three for each sparse one)."""
    for array in (table.X, table.Y, table.metas, table.W):
        if hasattr(array, "indices"):  # scipy.sparse
            yield from (array.data, array.indices, array.indptr)
        else:
            yield array


def array_bytes(table: Any) -> int:
    """Memory of a table's arrays, without the text that meta columns hold."""
    return sum(array.nbytes for array in _arrays(table))


def _blocks(table: Any) -> dict[int, int]:
    """The blocks of memory that hold the table's arrays (its ID -> bytes).
    A slice's arrays keep the whole block of the table it was cut from."""
    blocks = {}
    for array in _arrays(table):
        while isinstance(array.base, np.ndarray):
            array = array.base
        if array.nbytes:
            blocks[id(array if array.base is None else array.base)] = array.nbytes
    return blocks


def _may_go(store: WorkerStore) -> dict[str, dict[int, int]]:
    """The derived tables that nothing is using, in the order in which they
    go, each with the blocks (:func:`_blocks`) that no table that stays holds.
    Tables without such blocks are left out."""
    in_use = set().union(*store.in_use.values())
    # Copies: jobs add tables and objects meanwhile.
    ids = [i for i in list(store.rebuildable) if i in store.tables and i not in in_use]
    going = set(ids)
    stay = [table for i, table in list(store.tables.items()) if i not in going]
    # Distances hold the table they were computed from.
    stay += [obj.row_items for obj in list(store.objects.values()) if hasattr(obj, "row_items")]
    held = {block for table in stay if hasattr(table, "X") for block in _blocks(table)}
    may_go = {}
    # Stable: of tables used together, the one made last goes first.
    for table_id in sorted(reversed(ids), key=store.last_used.__getitem__):
        own = {b: n for b, n in _blocks(store.tables[table_id]).items() if b not in held}
        if own:
            may_go[table_id] = own
    return may_go


def _drop(ctx: JobContext, shortage: int, used_before: float) -> tuple[bool, bool]:
    """Drop tables last used before ``used_before`` until ``shortage`` bytes
    are free. Returns whether any was dropped, and whether any is left."""
    with ctx.store.lock:
        may_go = _may_go(ctx.store)
        idle = [i for i in may_go if ctx.store.last_used[i] <= used_before]
        holders = Counter(block for blocks in may_go.values() for block in blocks)
        dropped = 0
        for table_id in idle:
            if shortage <= 0:
                break
            ctx.release_table(table_id)
            dropped += 1
            for block, size in may_go[table_id].items():
                holders[block] -= 1
                if not holders[block]:
                    shortage -= size
        return dropped > 0, dropped < len(may_go)


def make_room(ctx: JobContext | None, needed: int) -> int:
    """The memory that ``ctx``'s job may use (:func:`~.resources.memory_budget`),
    after dropping derived tables if it is less than ``needed`` bytes. It can
    still be less: a job that can't do with less refuses then."""
    budget = memory_budget()
    if ctx is None:  # an operation's function called without a job
        return budget
    started = time.monotonic()
    while needed > budget:
        now = time.monotonic()
        waited = now - started >= MAX_WAIT_SECONDS
        dropped, left = _drop(ctx, needed - budget, now if waited else now - RECENT_SECONDS)
        if not dropped:
            if not left:
                break
            ctx.check_cancelled()
            time.sleep(0.2)
        budget = memory_budget()
    return budget
