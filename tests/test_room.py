"""Derived tables are dropped when work needs their memory (``server/room.py``):
which ones may go and in what order, and that widgets still get the right rows."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.data import filter as data_filter
from Orange.data.filter import FilterContinuous, Values
from Orange.preprocess import Impute, Normalize, PreprocessorList, Randomize, impute
from Orange.preprocess.preprocess import ProjectPCA
from Orange.widgets.data.owfeatureconstructor import ContinuousDescriptor
from test_derive import CloudTableTest, constructed

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.data.remote_table import recorded
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.recipes.concatenate import Concatenate, MergeType
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.protocol.recipes.selection import (
    AnnotatedRows,
    MarkColumn,
    RowsAt,
    SelectedRows,
)
from orangecontrib.cloud.server import room
from orangecontrib.cloud.server.ops import derive, parts
from orangecontrib.cloud.server.worker import JobContext, OperationError, WorkerStore
from orangecontrib.cloud.widgets.owclouddatatable import OWCloudDataTable

ROWS, COLUMNS = 10_000, 10
TABLE = ROWS * COLUMNS * 8  #: bytes of the loaded table


class Machine:
    """A store with the loaded table "t0", in which ``derive`` jobs run here.
    Its memory holds ``tables`` more tables as large as "t0"."""

    def __init__(self, tables):
        self.store = WorkerStore()
        domain = Domain([ContinuousVariable(f"x{i}") for i in range(COLUMNS)])
        X = np.random.RandomState(0).rand(ROWS, COLUMNS)
        self.store.tables["t0"] = Table.from_numpy(domain, X)
        self.limit = (1 + tables) * TABLE
        self.jobs = 0

    def budget(self):
        blocks = {}
        for table in self.store.tables.values():
            blocks.update(room._blocks(table))
        return self.limit - sum(blocks.values())

    def job(self, inputs, params=None, parts=None):
        self.jobs += 1
        return JobContext(f"j{self.jobs}", "derive", inputs, params or {}, parts or {}, self.store)

    def derive(self, key, *steps, parent="t0", others=()):
        """The new table's ID. ``others``: the tables that recipes use (with
        their IDs as keys)."""
        inputs = {"data": parent, "tables": list(others)}
        params = {"steps_key": key, "tables": list(others)}
        ctx = self.job(inputs, params, {"steps": list(steps)})
        assert self.store.hold(ctx.job_id, [parent, *others]) == []  # as ``submit`` does
        try:
            derive.derive_operation(ctx)
        finally:
            self.store.let_go(ctx.job_id)  # as ``run_operation`` does
        return ctx.tables["table"].id

    def select(self, seed, share=0.9, **options):
        """A selection of rows all over the table, as in Cloud Data Table."""
        rows = np.flatnonzero(np.random.RandomState(seed).rand(ROWS) < share)
        marks = [(1, RowsAt([(row, row + 1) for row in rows]))]
        return self.derive(f"rows {seed}", ("preprocess", SelectedRows(marks)), **options)

    def concatenate(self, key, *others, **options):
        """The rows of "t0" and of the ``others``."""
        recipe = Concatenate([OtherTable("Additional Data", i) for i in others], **options)
        return self.derive(key, ("preprocess", recipe), others=dict.fromkeys(others))

    def has(self, *ids):
        return [i in self.store.tables for i in ids]


@pytest.fixture
def machine(monkeypatch):
    made = Machine(tables=4)
    monkeypatch.setattr(room, "memory_budget", made.budget)
    monkeypatch.setattr(room, "RECENT_SECONDS", 0.0)
    yield made
    derive._DERIVED.clear()


def test_unused_longest_goes_first(machine):
    """Nothing goes while there is room; then the derived tables that weren't
    used for longest, never one that something uses."""
    first, second, third, fourth = (machine.select(i) for i in range(4))
    before = machine.store.tables[second].X.copy()
    assert all(machine.has(first, second, third, fourth))
    with machine.store.reading(first):  # a widget reads it again
        pass
    fifth = machine.select(5)
    assert machine.has("t0", first, second, third, fourth, fifth) == [1, 1, 0, 1, 1, 1]
    # Going back to the dropped one gives the same rows, as a new table.
    assert machine.store.hold("j-queued", [third]) == []  # a job waits to use it
    again = machine.select(1)
    assert machine.has("t0", first, third, fourth, fifth) == [1, 1, 1, 0, 1] and again != second
    assert np.array_equal(machine.store.tables[again].X, before)
    # With all of them in use, a selection that doesn't fit is refused.
    assert machine.store.hold("j-queued", [first, fifth, again]) == []
    with pytest.raises(OperationError, match="This step on 10,000 rows") as error:
        machine.select(6)
    assert error.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    assert all(machine.has("t0", first, third, fifth, again))
    assert machine.store.hold("j-late", [fourth]) == [fourth]  # refused, not started


def test_a_table_just_used_is_waited_for(machine, monkeypatch):
    """A widget has a moment to use the table whose ID it just got."""
    ids = [machine.select(i) for i in range(4)]
    monkeypatch.setattr(room, "RECENT_SECONDS", 0.5)
    for table_id in ids:
        machine.store.touch(table_id)
    with patch.object(room.time, "sleep", wraps=room.time.sleep) as sleep:
        machine.select(4)
    assert sleep.call_count >= 2 and machine.has(*ids) == [0, 1, 1, 1]


def test_only_what_can_be_made_again_goes(machine):
    """Loaded tables, other jobs' results and tables with random values stay."""
    table = machine.store.tables["t0"]
    result = machine.job({}).add_table("table", Table.from_numpy(table.domain, table.X + 1)).id
    uniform = constructed(table[:1], ContinuousDescriptor("u", "uniform(0, x0)", 3)).domain
    random = machine.derive("uniform", ("transform", uniform))
    selected = machine.select(0, parent=random)
    machine.select(1)
    assert all(machine.has("t0", result, random, selected))
    machine.select(2)
    assert machine.has("t0", result, random, selected) == [1, 1, 1, 0]
    same = {
        True: [
            ("filter", data_filter.IsDefined()),
            ("transform", constructed(table, ContinuousDescriptor("a", "x0 + 1", 3)).domain),
            ("preprocess", PreprocessorList([Impute(), Normalize()])),
            ("preprocess", Randomize(rand_seed=1)),
        ],
        False: [
            ("filter", data_filter.Random(0.5)),
            ("preprocess", PreprocessorList([Impute(impute.Random()), Normalize()])),
            ("preprocess", Randomize()),
            ("preprocess", ProjectPCA(n_components=2)),
        ],
    }
    for expected, steps in same.items():
        for step in steps:
            assert derive.repeatable([step], table.domain) is expected, step


def test_other_tables_of_a_step(machine):
    """A step that uses other tables keeps them while it runs, and needs room
    for the rows of all of them."""
    part = machine.select(0)
    both = machine.concatenate("both", part)
    assert len(machine.store.tables[both]) == ROWS + len(machine.store.tables[part])
    shared = machine.concatenate("shared", part, merge_type=MergeType.INTERSECTION)
    assert machine.has("t0", part, both, shared) == [1, 1, 0, 1]
    # Using the result uses the tables it was made from: it goes before them.
    machine.store.touch(shared)
    assert machine.store.last_used[part] == machine.store.last_used[shared]
    with pytest.raises(OperationError, match="This step on 50,000 rows") as error:
        machine.concatenate("five times", *["t0"] * 4)
    assert error.value.code == ErrorCode.PAYLOAD_TOO_LARGE
    with pytest.raises(OperationError, match="doesn't say which table 't-other' is"):
        recipe = Concatenate([OtherTable("Additional Data", "t-other")])
        machine.derive("unknown", ("preprocess", recipe))


def test_random_tables_are_found_again(machine):
    """A table with random values stays with the derived table that its steps
    start from, without which it would be computed again, with other values.
    So does a table that was made from it as a second table."""
    table = machine.store.tables["t0"]
    uniform = constructed(table[:1], ContinuousDescriptor("u", "uniform(0, x0)", 3)).domain
    parent = machine.select(100, share=0.3)
    random = machine.derive("uniform", ("transform", uniform), parent=parent)
    both = machine.concatenate("both", random, primary=True)
    selections = [machine.select(i) for i in range(4)]
    assert not all(machine.has(*selections)) and all(machine.has("t0", parent, random, both))
    assert machine.derive("uniform", ("transform", uniform), parent=parent) == random


def test_shared_arrays_free_nothing(machine):
    """A slice of a loaded table, or its annotated rows, holds the table's
    arrays: dropping it frees only its own. A slice of a derived table frees
    that table's arrays when both go."""
    marks = [(1, RowsAt([(100, 8_000)]))]
    column = MarkColumn(marks, "Selected", ("No", "Yes"), (0, 1))
    part = machine.derive("slice", ("preprocess", SelectedRows(marks)))
    annotated = machine.derive("annotated", ("preprocess", AnnotatedRows([column])))
    parent = machine.select(0)
    child = machine.derive("child", ("preprocess", SelectedRows(marks)), parent=parent)
    assert np.shares_memory(machine.store.tables[child].X, machine.store.tables[parent].X)
    others = [machine.select(i) for i in (1, 2, 3)]
    assert all(machine.has(part, annotated, parent, child, *others))
    with machine.store.reading(others[0]):
        pass
    machine.select(4)
    assert machine.has(part, annotated, parent, child, *others) == [1, 0, 0, 0, 1, 1, 1]


def test_all_or_nothing(machine):
    """What is only faster with more memory gets it only if enough can go. Forked processes
    let go of idle tables without texts; what they still hold stays."""
    ids = [machine.select(i) for i in range(4)]
    size = room._blocks(machine.store.tables[ids[0]])
    one = sum(size.values())
    ctx = machine.job({})
    assert not room.drop_idle(ctx, 5 * one) and all(machine.has(*ids))
    assert room.drop_idle(ctx, one // 2, held={ids[0]}) and machine.has(*ids) == [1, 0, 1, 1]
    assert machine.store.hold("j-queued", [ids[3]]) == []
    assert room.idle_tables(machine.store) == [ids[0], ids[2]]
    texts = Domain([], metas=[StringVariable("text")])
    machine.store.tables[ids[0]] = Table.from_list(texts, [["a"], ["b"]])
    assert room.idle_tables(machine.store) == [ids[2]]
    assert room.drop_idle(ctx, 5 * one, partly=True) and machine.has("t0", *ids) == [1, 0, 0, 0, 1]


def test_parts_make_room_for_one_more(machine, monkeypatch):
    """Cross-validation drops tables only when it knows what its parts need, and only if
    another one can run then."""
    monkeypatch.setattr(parts, "_all_processes_memory", machine.budget)
    monkeypatch.setattr(parts, "worker_threads", lambda: 8)
    ids = [machine.select(i) for i in range(4)]
    run = parts.Run(None, None, None, [], ["small", "large"])
    run.forked = SimpleNamespace(memory=lambda name=None: 0)
    runner = parts._PartRunner(machine.job({}), run, [(1, 0), (1, 1)], None)
    runner.free, runner.limit = machine.budget(), 1
    runner.schedule.part_memory = {0: int(1.5 * TABLE), 1: int(3.5 * TABLE)}

    def starts(running, known):
        runner.running, runner.known = {"future": (0, running)}, known
        return runner._after_making_room()

    assert starts(running=0, known=set()) is None  # nothing is known yet
    assert starts(running=1, known={0}) is None  # the one that runs may need more
    assert starts(running=1, known={0, 1}) is None and all(machine.has(*ids))  # it doesn't fit
    runner.most = 1
    assert starts(running=0, known={0, 1}) is None and all(machine.has(*ids))
    runner.most = 8
    assert starts(running=0, known={0, 1}) == (1, 0) and runner.limit == 2
    assert machine.has("t0", *ids) == [1, 0, 0, 0, 1]  # as many as it takes
    assert runner._shortage((1, 0), runner._budget()) <= 0


def test_parts_start_again_after_a_pause(monkeypatch):
    """After a part was stopped for memory, more run at a time again only some time later,
    longer after each stop, and only if they fit by what is known then."""
    now, stopped = [100.0], []
    monkeypatch.setattr(parts.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(parts, "worker_threads", lambda: 8)
    ctx = JobContext("j-1", "evaluate", {}, {}, {}, WorkerStore())
    run = parts.Run(None, None, None, [], ["learner"])
    run.forked = SimpleNamespace(memory=lambda name=None: 60, stop=stopped.append)
    runner = parts._PartRunner(ctx, run, [(2, 0)], None)
    runner.free = 100

    for pause in (parts.PAUSE_SECONDS, 2 * parts.PAUSE_SECONDS):
        runner.running, runner.started = {"a": (0, 0), "b": (1, 0)}, {(0, 0): 1.0, (1, 0): 2.0}
        now[0] += 10
        runner.schedule.part_memory = {0: 1}
        runner._watch_processes()  # both use 60 of 100
        assert stopped.pop() == "1-0" and runner.schedule.part_memory[0] >= 60
        del runner.running["b"]
        now[0] += pause
        assert runner._startable() is None  # it is known that a second one doesn't fit
        runner.schedule.part_memory[0] = 50
        now[0] -= 1
        assert runner._startable() is None and runner.limit == 1
        now[0] += 1
        assert runner._startable() == (2, 0) and runner.limit == 2

    # Once the system itself stopped a part, no more run at a time than were left.
    killed = SimpleNamespace(result=lambda: parts.KILLED)
    assert runner._outcome(killed) == parts.AGAIN
    now[0] += 1e6
    assert runner._startable() is None and runner.limit == 1


class TestDroppedTables(CloudTableTest):
    __test__ = True

    def test_widget_gets_the_rows_again(self):
        """A table that goes just after the widget got its ID, or while it
        derives another one from it, is made again: the same rows, no error."""
        bound = FilterContinuous(self.data.domain["x2"], FilterContinuous.Greater, 5)
        marked = recorded(self.data, SelectedRows([(1, Values([bound]))]), self.data.domain, None)
        data = self.select_columns(marked)  # a table derived from a derived one
        w = self.create_widget(OWCloudDataTable, stored_settings={"rows_per_page": 500})
        self.send_signal(w.Inputs.data, data, widget=w)
        self.wait_until_finished(w)
        for name in ("table_info", "derive"):
            w.next_page()
            self.wait_until_finished(w)
            expected, dropped = w.model.page, []
            call = getattr(CloudClient, name)

            def dropping(client, table_id, *args, call=call, dropped=dropped, **kwargs):
                if table_id != self.table_id and not dropped:
                    client.delete_table(table_id)
                    dropped.append(table_id)
                return call(client, table_id, *args, **kwargs)

            with patch.object(CloudClient, name, dropping):
                w.fetch()
                self.wait_until_finished(w)
            assert dropped and not w.Error.active
            assert w.model.page is not expected and len(expected) == 500
            assert np.array_equal(w.model.page.X, expected.X, equal_nan=True)
