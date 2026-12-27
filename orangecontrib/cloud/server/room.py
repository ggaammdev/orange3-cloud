"""Making room: derived tables are dropped when work needs their memory.

The worker keeps every table that a ``derive`` job made, so that the same
steps aren't replayed twice. They would fill its memory: each selection in a
Cloud viewer that a widget uses is one. So work that needs more memory than
is free calls :func:`make_room` first, which drops derived tables until it
fits. While there is enough memory, nothing is dropped.

* Only derived tables that the add-on can have made again, with the same rows,
  may go (``WorkerStore.droppable``). Loaded tables and the results of other
  jobs always stay, and so does a table with random values, with the derived
  tables that lead to it.
* Tables that a job (queued ones too) or a request is using stay
  (``WorkerStore.in_use``).
* The tables unused longest go first, and a table made from another one goes
  before it. A table that was used in the last :data:`RECENT_SECONDS` is
  waited for: a widget that just got its ID is about to use it.
* A table that shares its arrays with one that stays (a slice of it, or its
  annotated rows) frees only its own arrays, and stays if it has none.
* Work that can do with less, but is faster with more, calls :func:`drop_idle`:
  tables go only if that frees all it asks for.

The processes that the worker forks (:mod:`.forked`) have its tables too, and a
table's memory is free only when they let go of it as well. So they forget at
their start what :func:`idle_tables` gives, and :func:`drop_idle` leaves alone
the others that they have (``ForkedParts.holds``).

A widget whose table is gone gets ``not_found``. Its handle has the recorded
steps, so it resolves them again and gets the same table under a new ID.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Collection
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.memory import table_arrays
from orangecontrib.cloud.server.resources import memory_budget
from orangecontrib.cloud.server.worker import JobContext, WorkerStore

__all__ = ["RECENT_SECONDS", "drop_idle", "idle_tables", "make_room"]

#: Tables used this recently stay for the widget that got their ID: more than
#: the time between its polls of a finished job, and between its requests.
RECENT_SECONDS = 5.0
#: How long to wait at most until no table was used recently.
MAX_WAIT_SECONDS = 60.0


def _blocks(table: Any) -> dict[int, int]:
    """The blocks of memory that hold the table's arrays (its ID -> bytes).
    A slice's arrays keep the whole block of the table it was cut from."""
    blocks = {}
    for array in table_arrays(table):
        while isinstance(array.base, np.ndarray):
            array = array.base
        if array.nbytes:
            blocks[id(array if array.base is None else array.base)] = array.nbytes
    return blocks


def _has_texts(table: Any) -> bool:
    return any(array.size and array.dtype == object for array in table_arrays(table))


def idle_tables(store: WorkerStore) -> list[str]:
    """The derived tables that a forked process can let go of: nothing is using them,
    and none has a column of texts. Letting go of texts writes to each of them, and so
    copies their memory first, which the processes share with the worker."""
    with store.lock:
        return [i for i in store.droppable() if not _has_texts(store.tables[i])]


def _may_go(store: WorkerStore, held: Collection[str] = ()) -> dict[str, dict[int, int]]:
    """The derived tables that nothing is using, but for those ``held``, in the order in
    which they go, each with the blocks (:func:`_blocks`) that no table that stays holds.
    Tables without such blocks are left out."""
    ids = [i for i in store.droppable() if i not in held]
    going = set(ids)
    # Copies: jobs add tables and objects meanwhile.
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


def _going(
    may_go: dict[str, dict[int, int]], idle: list[str], shortage: int
) -> tuple[list[str], int]:
    """Which of the ``idle`` tables go so that ``shortage`` bytes are free, and how many
    bytes are missing then (0 or less: none)."""
    holders = Counter(block for blocks in may_go.values() for block in blocks)
    going = []
    for table_id in idle:
        if shortage <= 0:
            break
        going.append(table_id)
        for block, size in may_go[table_id].items():
            holders[block] -= 1
            if not holders[block]:
                shortage -= size
    return going, shortage


def _drop(ctx: JobContext, shortage: int, used_before: float) -> tuple[bool, bool]:
    """Drop tables last used before ``used_before`` until ``shortage`` bytes
    are free. Returns whether any was dropped, and whether any is left."""
    with ctx.store.lock:
        may_go = _may_go(ctx.store)
        idle = [i for i in may_go if ctx.store.last_used[i] <= used_before]
        going, _ = _going(may_go, idle, shortage)
        for table_id in going:
            ctx.release_table(table_id)
        return bool(going), len(going) < len(may_go)


def drop_idle(
    ctx: JobContext, needed: int, held: Collection[str] = (), partly: bool = False
) -> bool:
    """Drop derived tables that free ``needed`` more bytes, without waiting for those used
    just now. If all that may go free less, none goes, or all of them if ``partly``. Those
    ``held`` by processes stay. Returns whether any went."""
    with ctx.store.lock:
        may_go = _may_go(ctx.store, held)
        used_before = time.monotonic() - RECENT_SECONDS
        idle = [i for i in may_go if ctx.store.last_used[i] <= used_before]
        going, missing = _going(may_go, idle, needed)
        if missing > 0 and not partly:
            return False
        for table_id in going:
            ctx.release_table(table_id)
        return bool(going)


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
