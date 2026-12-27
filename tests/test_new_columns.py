"""New columns computed in blocks of rows (``server/ops/new_columns.py``), against Orange's own
``transform`` of all rows at once. On Linux the blocks run in forked processes, as on the
machine, and elsewhere in threads. The formulas are the machine's stand-ins for those of Feature
Constructor (``test_derive.py`` compares them), so the tests need no Qt.
"""

import re
import time

import numpy as np
import pytest
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.data.table import _FromTableConversion
from Orange.preprocess.transformation import Lookup

from orangecontrib.cloud.server import forked
from orangecontrib.cloud.server.expressions import FeatureFunc
from orangecontrib.cloud.server.ops import new_columns
from orangecontrib.cloud.server.ops.derive import replay
from orangecontrib.cloud.server.ops.parts import RecipeParts
from orangecontrib.cloud.server.room import _blocks
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)

ROWS = 23_001


@pytest.fixture
def ctx(monkeypatch):
    """A job whose new columns are split, however few they are."""
    monkeypatch.setattr(RecipeParts, "available", staticmethod(forked.available))
    monkeypatch.setattr(new_columns, "SPLIT_FROM", 1)
    monkeypatch.setattr(new_columns, "PART_ROWS", new_columns.ORANGE_ROWS)
    return JobContext("j-new", "derive", {}, {}, {}, WorkerStore())


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    color = DiscreteVariable("color", values=("red", "green", "blue"))
    domain = Domain(
        [ContinuousVariable("a"), ContinuousVariable("b"), color],
        DiscreteVariable("y", values=("no", "yes")),
        [StringVariable("name"), ContinuousVariable("m")],
    )
    X = np.column_stack([rng.normal(size=(ROWS, 2)), rng.integers(0, 3, ROWS)])
    X[::7, 0] = X[::11, 2] = np.nan
    metas = np.array([[f"n{i % 50}", float(i)] for i in range(ROWS)], dtype=object)
    table = Table.from_numpy(domain, X, rng.integers(0, 2, ROWS), metas, W=rng.random(ROWS))
    table.name, table.attributes = "trips", {"source": "made up"}
    return table


def formula(table, expression, **options):
    """What Feature Constructor computes a column with."""
    columns = [(v.name, v) for v in table.domain.variables + table.domain.metas]
    used = [(name, var) for name, var in columns if re.search(rf"\b{name}\b", expression)]
    return FeatureFunc(expression, used, **options)


def number(table, name, expression):
    return ContinuousVariable(name, compute_value=formula(table, expression))


def category(table, name, expression, values):
    return DiscreteVariable(name, values, compute_value=formula(table, expression))


def assert_same(result, expected):
    assert result.domain is expected.domain
    for name in ("X", "Y", "metas", "W", "ids"):
        np.testing.assert_array_equal(getattr(result, name), getattr(expected, name), name)
        assert getattr(result, name).dtype == getattr(expected, name).dtype, name
    assert (result.name, result.attributes) == (expected.name, expected.attributes)


@pytest.mark.parametrize("locking", [None, True])
def test_blocks_give_the_columns_of_orange(ctx, table, monkeypatch, locking):
    """Numbers, categories, texts and numbers next to texts, among old columns, also as the
    target, computed from missing values, and from a new column that isn't in the table. With
    and without Orange's locks on tables, which its own tests switch on."""
    monkeypatch.setattr(Table, "LOCKING", locking)
    domain = table.domain
    ratio = number(table, "ratio", "a / b if b > 0 else nan")
    size = category(table, "size", "2 if a > 1 else int(b > 0)", ("s", "m", "l"))
    near = number(table, "near", "round(m / 7)")
    text = StringVariable("text", compute_value=formula(table, "name + str(color)", dtype=object))
    renamed = DiscreteVariable(
        "big", ("no", "yes"), compute_value=Lookup(size, np.array([0, 0, 1]))
    )
    a, b, color = domain.attributes
    name, m = domain.metas
    changed = [
        Domain([ratio, a, size, color, b], domain.class_var, domain.metas),
        Domain([b, renamed], size, [text, name, near, m]),
        Domain(domain.attributes, [domain.class_var, size], [near, m]),
        Domain([], None, [text]),
    ]
    for target in changed:
        progress = []
        ctx.progress = lambda fraction, *_, seen=progress: seen.append(fraction)
        result = replay(table, [("transform", target)], ctx)
        assert_same(result, table.transform(target))
        assert progress == sorted(progress) and progress[-1] <= 1
    result = replay(table, [("transform", changed[0])], ctx)
    assert not np.shares_memory(result.X, table.X)
    # Its memory is known to those who make room.
    assert result.X.nbytes in _blocks(result).values()


def test_blocks_begin_where_orange_begins_a_part():
    assert new_columns.PART_ROWS % _FromTableConversion.max_rows_at_once == 0


def test_values_outside_the_list_are_found_in_any_block(ctx, table):
    expression = f"5 if m == {ROWS - 1} else 0"
    last = category(table, "last", expression, ("x", "y"))
    target = Domain([*table.domain.attributes, last])
    for context in (ctx, None):  # in blocks, and at once
        with pytest.raises(OperationError, match=r"'last' gives values .* its list \(x, y\)"):
            replay(table, [("transform", target)], context)


def test_expressions_are_evaluated_once(table, monkeypatch):
    """The check of the categories uses the values of the new table."""
    evaluated = []
    call = FeatureFunc.__call__

    def counted(self, data, *args):
        evaluated.append(len(data))
        return call(self, data, *args)

    size = category(table, "size", "int(b > 0)", ("s", "l"))
    monkeypatch.setattr(FeatureFunc, "__call__", counted)
    replay(table, [("transform", Domain([*table.domain.attributes, size]))])
    assert sum(evaluated) == ROWS


def test_what_isnt_split(table):
    """Few values, columns without expressions, and sparse tables."""
    attributes = table.domain.attributes
    new = Domain([*attributes, number(table, "ratio", "a / b")])
    assert not new_columns._worth_splitting(table, new)
    rows = -(-new_columns.SPLIT_FROM // ROWS) * ROWS
    large = Table.from_numpy(Domain(attributes), np.zeros((rows, 3)))
    assert new_columns._worth_splitting(large, new)
    plain = DiscreteVariable("p", ("x",), compute_value=Lookup(attributes[2], np.zeros(3)))
    assert not new_columns._worth_splitting(large, Domain([*attributes, plain]))
    assert not new_columns._worth_splitting(large.to_sparse(), new)


@pytest.mark.skipif(not forked.available(), reason="forked processes: Linux only")
def test_random_numbers_differ_between_processes(ctx, table):
    target = Domain([number(table, "r", "uniform(0, 1)")])
    values = replay(table, [("transform", target)], ctx).X[:, 0]
    assert len(np.unique(values)) == ROWS


@pytest.mark.skipif(not forked.available(), reason="threads can't be stopped")
def test_stop_ends_the_processes(ctx, table):
    """A cancelled job doesn't wait for the rows that are being computed."""
    target = Domain([number(table, "slow", "sum(range(10 ** 9)) + a")])
    ctx.progress = lambda *_: started + 1 < time.monotonic() and ctx.store.cancelled.add("j-new")
    started = time.monotonic()
    with pytest.raises(JobCancelled):
        replay(table, [("transform", target)], ctx)
    assert time.monotonic() - started < 30
