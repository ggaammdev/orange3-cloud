"""Cloud Merge Data and Cloud Select by Data Index give what Orange's widgets give
on the full tables, with the same messages: every way of merging, by columns, row
index and row IDs. And which of the machine's tables share the IDs of their rows."""

import numpy as np
import pytest
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.data import filter as data_filter
from Orange.preprocess.preprocess import Normalize, Randomize, RemoveNaNRows
from Orange.widgets.data.owmergedata import INDEX, INSTANCEID, OWMergeData
from Orange.widgets.data.owselectbydataindex import OWSelectByDataIndex
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.protocol.errors import RecipeError
from orangecontrib.cloud.protocol.neighbors import ReferenceDistances
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.aggregate import AggregatedColumn
from orangecontrib.cloud.protocol.recipes.concatenate import Concatenate
from orangecontrib.cloud.protocol.recipes.data_index import ByDataIndex, Rows
from orangecontrib.cloud.protocol.recipes.group_by import GroupBy
from orangecontrib.cloud.protocol.recipes.merge import MergeData, Merging, RowKey
from orangecontrib.cloud.protocol.recipes.neighbors import NeighborRows
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.protocol.recipes.sampling import (
    Sample,
    Sampling,
    SamplingType,
    ShuffledValues,
)
from orangecontrib.cloud.protocol.recipes.unique import Keep, UniqueRows
from orangecontrib.cloud.protocol.table_file import read_table, write_table
from orangecontrib.cloud.server.ops.derive import check_fit_memory, replay
from orangecontrib.cloud.server.worker import OperationError
from orangecontrib.cloud.widgets.owcloudgroupby import OWCloudGroupBy
from orangecontrib.cloud.widgets.owcloudkmeans import OWCloudKMeans
from orangecontrib.cloud.widgets.owcloudmergedata import OWCloudMergeData
from orangecontrib.cloud.widgets.owcloudselectbydataindex import OWCloudSelectByDataIndex


def other_table(n_rows=60, seed=1):
    """A table with columns that fit those of ``small_table``: names in another
    order, texts, times, numbers that repeat and that don't, in all parts."""
    rng = np.random.default_rng(seed)
    kinds = ("c;c;a", "new", "a;b")
    domain = Domain(
        [
            ContinuousVariable("z"),
            TimeVariable("day"),
            DiscreteVariable("kind", values=kinds),
            ContinuousVariable("weight"),
        ],
        DiscreteVariable("y", values=("no", "yes")),
        [StringVariable("key"), StringVariable("label"), ContinuousVariable("rank")],
    )
    X = np.column_stack([
        rng.normal(size=n_rows),
        rng.permutation(n_rows) * 86400.0,
        rng.choice([0, 1, 2, np.nan], n_rows),
        rng.random(n_rows),
    ])  # fmt: skip
    metas = np.empty((n_rows, 3), dtype=object)
    metas[:, 0] = [("", "one", "two", "three")[i] if i < 4 else f"k{i}" for i in range(n_rows)]
    metas[:, 1] = rng.choice(["", "a;b", "b; c"], n_rows)
    metas[:, 2] = rng.permutation(n_rows).astype(float)
    return Table.from_numpy(domain, X, rng.choice([0, 1, np.nan], n_rows), metas)


def some_rows(data):
    """A part of the rows and columns, by steps that a cloud table records."""
    condition = data_filter.FilterContinuous("z", data_filter.FilterContinuous.Greater, 0.5)
    domain = Domain(data.domain[:2], None, data.domain.metas[:1])
    return data_filter.Values([condition])(data).transform(domain)


class TwoTablesTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local, self.extra = small_table(), other_table()
        self.cloud, self.cloud_extra = self.upload(self.local), self.upload(self.extra)


class TestCloudMergeData(TwoTablesTest):
    __test__ = True

    def merged(self, cls, tables, merging, pairs):
        w, _ = self.run_widget(cls, tables[0], {"extra_data": tables[1]}, auto_apply=False)
        w.merging = merging
        domains = [table.domain for table in tables]
        w.attr_boxes.set_state([
            tuple(s if s in (INDEX, INSTANCEID) else d[s] for d, s in zip(domains, pair))  # noqa: B905
            for pair in pairs
        ])  # fmt: skip
        w.attr_boxes.emit_list()
        w.commit.now()
        self.wait_until_finished(w, timeout=60000)
        return w, self.outputs(w)[0]

    def test_same_as_orange(self):
        two = (self.cloud, self.cloud_extra), (self.local, self.extra)
        related = [(data, some_rows(data)) for data in (self.cloud, self.local)]
        turned = [tables[::-1] for tables in two]
        left, inner, outer = Merging
        cases = [
            (two, [(INDEX, INDEX)], Merging),
            (related, [(INSTANCEID, INSTANCEID)], Merging),
            (related, [(INSTANCEID, INSTANCEID), ("z", "z")], [inner]),
            (two, [("name", "key")], Merging),  # text; several rows of the data match one
            (turned, [("key", "name")], [left]),
            (two, [("m", "rank")], [left]),  # numbers in the metas
            (two, [("end", "day")], [left]),
            (turned, [("weight", "z")], [left, outer]),  # nothing matches
            (turned, [("label", "name")], [left, inner, outer]),  # nor here; values repeat
            (two, [("kind", "label")], [inner]),  # categories and text, repeated in both
            (turned, [("kind", "kind"), ("key", "name")], [left]),
            (two, [("name", "key"), ("m", "rank")], [left]),
            (two, [("x", "kind")], [left]),
            (two, [(INDEX, "key")], [left]),
            (two, [("name", INSTANCEID)], [left]),
        ]
        messages = set()
        for (cloud, local), pairs, mergings in cases:
            for merging in mergings:
                with self.subTest(pairs=pairs, merging=merging.name):
                    w, got = self.merged(OWCloudMergeData, cloud, int(merging), pairs)
                    orange, expected = self.merged(OWMergeData, local, int(merging), pairs)
                    shown = self.messages(w)
                    # Orange's names the renamed columns in a random order.
                    assert {frozenset(m) for m in shown} == {
                        frozenset(m) for m in self.messages(orange)
                    }
                    messages |= shown
                    assert (got is None) == (expected is None), shown
                    if got is not None:
                        self.assert_same(got, expected)
                    w.send_report()
        texts = {m.split("\n")[0] if "renamed" in m else m for m in messages}
        assert len(texts) == 10, texts  # all of Orange's messages

    def test_first_choice_of_columns(self):
        """The text columns with the most values in common, found by the machine and
        shown also when they can't be merged; the user's choice comes back with the
        workflow."""
        more = {"extra_data": self.cloud_extra}
        w, (out,) = self.run_widget(OWCloudMergeData, self.cloud, more)
        orange, (expected,) = self.run_widget(OWMergeData, self.local, {"extra_data": self.extra})
        names = [[(a.name, b.name) for a, b in v.attr_boxes.current_state()] for v in (w, orange)]
        assert names[0] == names[1] == [("name", "key")]
        self.assert_same(out, expected)
        w.attr_boxes.set_state([(INDEX, INDEX)])
        w.attr_boxes.emit_list()
        self.wait_until_finished(w)
        other, (out,) = self.reopened(w, self.cloud, more)
        assert other.attr_pairs == other.attr_boxes.current_state() == [(INDEX, INDEX)]
        self.assert_same(out, self.rows(self.outputs(w)[0]))
        turned = {"extra_data": self.cloud}
        w, (out,) = self.run_widget(OWCloudMergeData, self.cloud_extra, turned)
        assert out is None and w.Error.nonunique_right_matched.is_shown()
        assert [(a.name, b.name) for a, b in w.attr_boxes.current_state()] == [("key", "name")]
        # Without text columns in one of them, the row index.
        numbers = self.cloud_extra.transform(Domain(self.cloud_extra.domain[:2]))
        w, (out,) = self.run_widget(OWCloudMergeData, self.cloud, {"extra_data": numbers})
        assert w.attr_pairs == [(INDEX, INDEX)] and out.ref.n_rows == len(self.local)

    def test_inputs(self):
        w, (out,) = self.run_widget(OWCloudMergeData, self.cloud)
        assert out is None and not self.messages(w)  # waits for the other one
        assert not w.settingsHandler.pack_data(w)["context_settings"]
        self.send_signal(w.Inputs.extra_data, self.extra, widget=w)
        assert "Extra Data: this is local data" in str(w.Error.cloud_error)
        nothing = data_filter.SameValue("weight", -1)(self.cloud_extra)
        self.send_signal(w.Inputs.extra_data, nothing, widget=w)
        self.wait_until_finished(w)
        assert self.outputs(w) == [None] and not self.messages(w)  # as Orange's


class TestCloudSelectByDataIndex(TwoTablesTest):
    __test__ = True

    def assert_as_orange(self, cloud, local):
        results = [
            self.run_widget(cls, data, {"data_subset": subset})
            for cls, (data, subset) in (
                (OWCloudSelectByDataIndex, cloud),
                (OWSelectByDataIndex, local),
            )
        ]
        (w, got), (orange, expected) = results
        assert self.messages(w) == self.messages(orange)
        for table, here in zip(got, expected, strict=True):
            assert (table is None) == (here is None)
            if here is not None:
                self.assert_same(table, here)
        w.send_report()
        return w, got

    def test_same_as_orange(self):
        """Also for data without a target, whose "Selected" column becomes it."""
        for part in (lambda data: data, lambda data: data.transform(Domain(data.domain[:3]))):
            cloud, local = part(self.cloud), part(self.local)
            with self.subTest(target=bool(local.domain.class_vars)):
                pairs = (cloud, some_rows(self.cloud)), (local, some_rows(self.local))
                w, (matching, unmatched, _) = self.assert_as_orange(*pairs)
                assert 0 < matching.ref.n_rows < len(self.local) and unmatched.ref.n_rows > 0
                self.assert_as_orange((cloud, None), (local, None))
        w, _ = self.assert_as_orange(
            (self.cloud, self.cloud_extra), (self.local, self.extra)
        )  # tables of their own
        assert w.Warning.instances_not_matching.is_shown()
        nothing = data_filter.SameValue("z", -1)
        self.assert_as_orange(
            (nothing(self.cloud), self.cloud), (nothing(self.local), self.local)
        )  # fmt: skip

    def test_results_of_jobs_share_the_ids(self):
        """k-Means' table with the data that it comes from, also after the machine
        dropped a derived table and made it again."""
        part = some_rows(self.cloud)
        numbers = part.transform(Domain(part.domain.attributes[1:]))
        kmeans, _ = self.run_widget(OWCloudKMeans, numbers, optimize_k=False, k=2)
        clusters = self.get_output(kmeans.Outputs.annotated_data, widget=kmeans)
        for table in self.client.list_tables():
            if table.steps_key:
                self.client.delete_table(table.id)
        w, (matching, *_) = self.run_widget(
            OWCloudSelectByDataIndex, self.cloud, {"data_subset": clusters}
        )
        assert not self.messages(w)
        self.assert_same(matching, self.local[np.isin(self.local.ids, some_rows(self.local).ids)])

    def test_new_rows_match_only_themselves(self):
        """The rows that Cloud Group By makes aren't rows of its table, as in Orange,
        but the same ones for every widget that gets them."""
        groups = [self.run_widget(OWCloudGroupBy, self.cloud)[1][0] for _ in range(2)]
        subset = {"data_subset": groups[0]}
        w, _ = self.run_widget(OWCloudSelectByDataIndex, self.cloud, subset)
        assert w.Warning.instances_not_matching.is_shown()
        w, (matching, *_) = self.run_widget(OWCloudSelectByDataIndex, groups[1], subset)
        assert not self.messages(w) and matching.ref.n_rows == groups[1].ref.n_rows > 1


# --------------------------------------------------------------------------
# The recipes, without a machine


def merge(data, extra, merging, *pairs):
    return MergeData(OtherTable("Extra Data", extra), merging, pairs)


def test_conditions_of_several_kinds():
    """Each condition compares its own kind of values. Orange's widget turns the
    numbers of one table into text here and finds no match, nor that -0 is 0."""
    kind, number = DiscreteVariable("kind", values=("a", "b")), ContinuousVariable("number")
    data = Table.from_list(Domain([kind, number]), [["a", 1], ["b", 2], ["a", -0.0], ["b", 1]])
    text, value = StringVariable("text"), ContinuousVariable("value")
    extra = Table.from_list(
        Domain([ContinuousVariable("n"), value], None, [text]),
        [[1, 10, "a"], [2, 20, "b"], [0, 30, "a"]],
    )
    result = merge(data, extra, Merging.LEFT, ("kind", "text"), ("number", "n"))(data)
    assert [var.name for var in result.domain.attributes] == ["kind", "number", "value"]
    np.testing.assert_array_equal(result.X[:, 2], [10, 20, 30, np.nan])


def test_size_is_known_before_the_result_is_made():
    """The memory check has the real number of rows: 1,000 of 100,000 match."""
    n_rows = 100_000
    data = Table.from_numpy(
        Domain([ContinuousVariable("id"), ContinuousVariable("x")]),
        np.column_stack([np.arange(n_rows), np.ones(n_rows)]),
    )
    extra = Table.from_numpy(Domain([ContinuousVariable("id")]), np.arange(1000.0)[:, None])
    step = merge(data, extra, Merging.INNER, ("id", "id"))
    assert step.result_bytes(data) < 100_000
    step = merge(data, extra, Merging.OUTER, ("x", "id"))
    with pytest.raises(RecipeError, match=r"^Some combinations of values in Data appear in"):
        step.result_bytes(data)
    step = merge(data, data, Merging.LEFT, (RowKey.INDEX, RowKey.INDEX))
    with pytest.raises(
        OperationError, match=r"^The merged table has 100,000 rows and 2 col.* This"
    ):
        check_fit_memory(data, step, 10**6)


def test_steps_keep_the_row_ids(tmp_path):
    """Every step gives rows that have their IDs from the loaded tables, the same
    when it is replayed; tables loaded from the same file have IDs of their own."""
    data, extra = small_table(), other_table()
    other = OtherTable("Extra Data", extra)
    condition = data_filter.FilterContinuous("z", data_filter.FilterContinuous.Greater, 0)
    z = data.get_column("z")
    steps = [
        ("transform", Domain(data.domain[:3], None, data.domain.metas)),
        ("filter", data_filter.Values([condition])),
        ("preprocess", RemoveNaNRows()),
        ("preprocess", Normalize()),
        ("preprocess", Randomize(rand_seed=1)),
        ("preprocess", AggregatedColumn(["z"], "Sum", "sum")),
        ("preprocess", UniqueRows(["name"], Keep.LAST)),
        ("preprocess", Sample(Sampling(SamplingType.BOOTSTRAP, 1))),
        ("preprocess", Concatenate([other])),
        ("preprocess", merge(data, extra, Merging.OUTER, (RowKey.INDEX, RowKey.INDEX))),
        ("preprocess", ByDataIndex(OtherTable("Data Subset", data[::2]), Rows.MATCHING)),
        ("preprocess", NeighborRows(ReferenceDistances(z, z > 1), 9, other)),
    ]
    known = np.concatenate([data.ids, extra.ids])
    for step in steps:
        first, again = replay(data, [step]), replay(data, [step])
        assert len(first) and np.isin(first.ids, known).all(), step
        np.testing.assert_array_equal(first.ids, again.ids)
    path = tmp_path / "table.npz"
    write_table(data, path)
    tables = [data, extra, read_table(path, data.domain), read_table(path, data.domain)]
    ids = np.concatenate([table.ids for table in tables])
    assert len(np.unique(ids)) == len(ids)


def test_ids_of_new_rows():
    """The same in a replay, whatever the recipe has noted about a table; other ones
    for another recipe or table, and never those of loaded rows."""
    data = small_table()
    step = GroupBy(["kind"], {"z": ["Mean"]})
    first = step(data)
    step.result_bytes(data)
    replayed = loads(dumps(step))
    replayed.result_bytes(data[:5])
    np.testing.assert_array_equal(replayed(data).ids, first.ids)
    others = [
        GroupBy(["kind"], {"z": ["Sum"]})(data),
        step(data[1:]),
        step(small_table()),
        step(ShuffledValues(Randomize.RandomizeAttributes, 100)(data)),  # the same rows
        GroupBy(["kind"], {"z - Mean": ["Mean"]})(first),
    ]
    ids = np.concatenate([data.ids, *(table.ids for table in (first, *others))])
    assert len(np.unique(ids)) == len(ids)


def test_text_next_to_a_table_without_text():
    """A step such as Select Columns gives a table without text its metas as numbers,
    which the text of the extra data must not become."""
    key, n = ContinuousVariable("key"), ContinuousVariable("n")
    keys = np.arange(3.0)[:, None]
    extra = Table.from_numpy(
        Domain([key], None, [StringVariable("code")]), keys[:2], metas=[["01234"], ["Oslo"]]
    )
    for metas in ([], [n]):
        data = Table.from_numpy(Domain([key, n]), np.c_[keys, keys]).transform(
            Domain([key], None, metas)
        )
        assert data.metas.dtype == float
        for merging in Merging:
            result = merge(data, extra, merging, ("key", "key"))(data)
            assert list(result.get_column("code"))[:2] == ["01234", "Oslo"]


def test_steps_leave_the_tables_alone():
    """Also their infinity, which is missing in the merged table, as in Orange."""
    data, extra = small_table(), small_table(100, seed=1)
    before = data.X.copy(), extra.X.copy()
    result = merge(data, extra, Merging.OUTER, (RowKey.INDEX, RowKey.INDEX))(data)
    assert np.isinf(data.X).any() and not np.isinf(result.X).any()
    np.testing.assert_array_equal(data.X, before[0])
    np.testing.assert_array_equal(extra.X, before[1])


def test_sparse_features():
    iris = Table("iris")
    dense = iris[:100]
    sparse = dense.to_sparse()
    for merging in Merging:
        step = merge(dense, iris[50:], merging, (RowKey.INSTANCE, RowKey.INSTANCE))
        result = step(sparse)
        assert result.is_sparse() and result.domain == step(dense).domain
        np.testing.assert_array_equal(result.X.toarray(), step(dense).X)
        np.testing.assert_array_equal(result.ids, step(dense).ids)
