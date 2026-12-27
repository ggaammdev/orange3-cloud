"""New columns of a table: a step that Orange computes with ``Table.transform``.

Feature Constructor's expressions are Python code, which Orange evaluates row by row on one
core: about a microsecond for each row and column, so minutes on tens of millions of rows. Each
row's values depend on that row only. So with many rows, processes forked from the worker
(:func:`.parallel.in_processes`) compute the new columns side by side, a block of rows each,
with Orange's own ``transform`` (:class:`_Blocks`). The values are the same as those of all rows
at once: Orange itself works on :data:`ORANGE_ROWS` rows at a time, and the blocks begin where
one of these parts does.

The processes write numbers and categories straight into the new table's arrays, which they share
with the worker, so that these are in the memory once. Texts can't be shared that way, and
come back as the processes' results. Arrays without a new column are left to Orange, which shares
them with the old table if it can.
Orange can lock tables (``Table.LOCKING``, which only its tests switch on). Then it takes such an
array for a view of another table's, and ``Table.unlocked`` refuses it: copy the table first.

A categorical column made by Feature Constructor must give, on all rows, only values in its list.
That is checked on the values that were computed for the table, so nothing is computed twice.
Only a list that comes from the values themselves (:func:`_guessed`) is checked before.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.formulas import FEATURE_FUNC, sources
from orangecontrib.cloud.protocol.memory import table_arrays
from orangecontrib.cloud.protocol.pickles import qualified_class_name
from orangecontrib.cloud.server.ops.parallel import Report, in_processes, shared_array
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.worker import JobContext, OperationError

__all__ = ["check_categorical", "new_variables", "with_new_columns"]

_MAPPING_CAST = "Orange.widgets.data.owfeatureconstructor.MappingTransformCast"

VALUES_MESSAGE = (
    "'{name}' gives values that aren't in its list ({values}). "
    "List all values in Feature Constructor."
)

#: Fewer values of expressions than this are computed at once: starting the processes would take
#: longer than they save.
SPLIT_FROM = 1_000_000
#: Orange's ``transform`` computes the columns of so many rows at a time.
ORANGE_ROWS = 5000
#: A process computes so many rows at a time, and has no more than their Python objects in memory.
PART_ROWS = 10 * ORANGE_ROWS
#: Blocks for each core: some take longer than others, and the job's progress shows them.
BLOCKS_PER_CORE = 4
#: The memory for a row's Python objects while its values are computed, and for a text.
ROW_BYTES, TEXT_BYTES = 400, 100


def new_variables(domain: Any, source: Any) -> Iterator[Any]:
    """Variables of ``domain`` that ``source`` (a Domain) doesn't have."""
    for var in domain.variables + domain.metas:
        if var not in source:
            yield var


# --------------------------------------------------------------------------
# The values of categorical columns


def _made_categorical(domain: Any, source: Any) -> list[Any]:
    """The new categorical columns that Feature Constructor made."""
    return [
        var
        for var in new_variables(domain, source)
        if var.is_discrete and qualified_class_name(var.compute_value) == FEATURE_FUNC
    ]


def _guessed(var: Any) -> bool:
    """Whether Feature Constructor got no list of values for ``var``, and took those that the
    expression gave on the placeholder row."""
    return qualified_class_name(var.compute_value.cast) == _MAPPING_CAST


def _refuse(var: Any) -> OperationError:
    message = VALUES_MESSAGE.format(name=var.name, values=", ".join(var.values))
    return OperationError(ErrorCode.UNSUPPORTED_STEP, message)


def _with_list(domain: Any, table: Any) -> list[Any]:
    """The new categorical columns whose values are still to be checked. Refuses the transform of
    ``table`` to ``domain`` if a guessed list hasn't all the values that the expression gives."""
    made = _made_categorical(domain, table.domain)
    for var in filter(_guessed, made):
        # Orange alone takes the values from all rows: as text, the same way.
        func = var.compute_value
        as_text = type(func)(func.expression, func.args, use_values=func.use_values)
        if not {str(value) for value in as_text(table)} <= set(var.values):
            raise _refuse(var)
    return [var for var in made if not _guessed(var)]


def _outside_list(var: Any, table: Any) -> bool:
    """Whether the column ``var`` of ``table`` has other values than those in its list."""
    codes = np.asarray(table.get_column(var), dtype=float)
    codes = codes[np.isfinite(codes)]
    return not ((codes >= 0) & (codes < len(var.values)) & (codes == np.round(codes))).all()


def check_categorical(domain: Any, table: Any) -> None:
    """Refuse a transform of ``table`` to ``domain`` if a categorical column made by Feature
    Constructor gives values that aren't in its list. It computes these columns."""
    from Orange.data import Domain

    for var in _with_list(domain, table):
        for start in range(0, len(table), PART_ROWS):
            if _outside_list(var, table[start : start + PART_ROWS].transform(Domain([var]))):
                raise _refuse(var)


# --------------------------------------------------------------------------
# The columns


def with_new_columns(
    table: Any, domain: Any, ctx: JobContext | None = None, report: Report | None = None
) -> Any:
    """``table.transform(domain)``, on all cores if that is faster and there is a job, whose
    ``report`` then says how far it is and ends it when it is cancelled. Refuses a categorical
    column that gives values that aren't in its list."""
    checked = _with_list(domain, table)
    if ctx is not None and report is not None and _worth_splitting(table, domain):
        return _Blocks(table, domain, checked).compute(ctx, report)
    result = table.transform(domain)
    for var in checked:
        if _outside_list(var, result):
            raise _refuse(var)
    return result


def _evaluated(var: Any, source: Any) -> bool:
    """Whether computing the new column ``var`` evaluates an expression for each row."""
    formula = var.compute_value
    if formula is None or var in source:
        return False
    if qualified_class_name(formula) == FEATURE_FUNC:
        return True
    return any(_evaluated(each, source) for each in sources(formula))


def _worth_splitting(table: Any, domain: Any) -> bool:
    """Whether processes are faster. Sparse tables are left to Orange."""
    expressions = sum(_evaluated(var, table.domain) for var in new_variables(domain, table.domain))
    if expressions * len(table) < SPLIT_FROM:
        return False
    sparse = any(hasattr(array, "tocsr") for array in (table.X, table.Y, table.metas))
    return not sparse and not any(var.sparse for var in domain.variables + domain.metas)


class _Blocks:
    """The new table, computed in blocks of rows."""

    def __init__(self, table: Any, domain: Any, checked: Sequence[Any]):
        from Orange.data import Domain

        self.table, self.domain, self.checked = table, domain, checked
        parts = {"X": domain.attributes, "Y": domain.class_vars, "metas": domain.metas}
        new = {
            name: [var for var in variables if var not in table.domain]
            for name, variables in parts.items()
        }
        #: The new metas next to texts: Orange keeps all of them as Python's objects.
        self.texts = [] if all(var.is_primitive() for var in domain.metas) else new["metas"]
        #: The arrays of numbers that have new columns, which the processes fill.
        self.arrays: dict[str, np.ndarray] = {}
        for name, variables in parts.items():
            if new[name] and not (name == "metas" and self.texts):
                # A column's values are next to each other, as in the tables that Orange makes.
                self.arrays[name] = shared_array((len(variables), len(table)), float).T
        filled = [parts[name] if name in self.arrays else () for name in parts]
        #: What the processes compute, and what Orange takes from the old table.
        self.computed = Domain(*filled[:2], self.texts or filled[2])
        rest = [() if name in self.arrays else parts[name] for name in parts]
        self.rest = Domain(*rest[:2], [var for var in rest[2] if var not in self.texts])
        blocks = BLOCKS_PER_CORE * worker_threads()
        self.step = PART_ROWS * -(-len(table) // (PART_ROWS * blocks))
        self.starts = range(0, len(table), self.step)

    def part_bytes(self) -> int:
        """The memory of a process besides the arrays that it fills."""
        columns = len(self.computed.variables) + len(self.computed.metas)
        # Python counts who uses a text next to it, so a process gets its own copy of those it
        # reads.
        texts = len(self.texts)
        if any(array.dtype == object for array in table_arrays(self.table)):
            texts += len(self.table.domain.metas)
        return PART_ROWS * (16 * columns + ROW_BYTES) + self.step * TEXT_BYTES * texts

    def fill(self, i: int) -> tuple[list[int], Any]:
        """Compute the rows of block ``i``, in a process. Returns which of the columns
        ``checked`` have values that aren't in their lists, and the new texts."""
        outside, texts = set(), []
        stop = min(len(self.table), self.starts[i] + self.step)
        for start in range(self.starts[i], stop, PART_ROWS):
            rows = slice(start, min(stop, start + PART_ROWS))
            part = self.table[rows].transform(self.computed)
            for name, array in self.arrays.items():
                values = getattr(part, name)
                array[rows] = values.reshape(len(values), -1)
            outside |= {k for k, var in enumerate(self.checked) if _outside_list(var, part)}
            if self.texts:
                texts.append(part.metas)
        return sorted(outside), np.concatenate(texts) if texts else None

    def compute(self, ctx: JobContext, report: Report) -> Any:
        """The new table."""
        done = in_processes(ctx, self.fill, len(self.starts), report, self.part_bytes())
        outside = {k for found, _ in done for k in found}
        if outside:
            raise _refuse(self.checked[min(outside)])
        result = self.table.transform(self.rest)
        arrays = dict(self.arrays)
        if self.texts:
            arrays["metas"] = self._with_texts(result, [texts for _, texts in done])
        result.domain = self.domain
        with result.unlocked_reference():
            for name, array in arrays.items():
                setattr(result, name, array)
        return result

    def _with_texts(self, rest: Any, blocks: list[Any]) -> np.ndarray:
        """All metas: the ``blocks`` of the new ones, and the others from the table ``rest``."""
        metas = np.empty((len(rest), len(self.domain.metas)), dtype=object, order="F")
        for column, var in enumerate(self.domain.metas):
            if var not in self.texts:
                metas[:, column] = rest.get_column(var)
                continue
            for start, block in zip(self.starts, blocks, strict=True):
                metas[start : start + len(block), column] = block[:, self.texts.index(var)]
        return metas
