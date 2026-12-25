"""Cloud Venn Diagram gives the regions, texts and outputs of Orange's widget: rows matched
by identity, equality and a column's texts, with and without duplicates, and columns by name,
for one to five tables. Where Orange's widget can't be compared (separate loads, categories in
another order, rows in another order), the regions are those that Python's sets give."""

import tracemalloc
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import scipy.sparse as sp
from AnyQt.QtCore import Qt
from AnyQt.QtTest import QTest
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
)
from Orange.data import filter as data_filter
from Orange.preprocess.preprocess import Randomize
from Orange.widgets.visualize.owvenndiagram import (
    EQUALITY_STR,
    IDENTITY_STR,
    OWVennDiagram,
)
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.data.remote_table import (
    LOCAL_INPUT,
    UNAVAILABLE_INPUT,
    RemoteTable,
    is_cloud_table,
    preprocessed,
)
from orangecontrib.cloud.protocol.errors import ErrorCode, RecipeError
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.protocol.recipes.sampling import (
    Sample,
    Sampling,
    SamplingType,
    ShuffledValues,
)
from orangecontrib.cloud.protocol.recipes.venn import (
    OTHER_ROWS,
    Matching,
    Output,
    RowsBy,
    VennColumns,
    VennRows,
    match_rows,
)
from orangecontrib.cloud.server.ops import overlaps as overlaps_module
from orangecontrib.cloud.server.ops.overlaps import overlaps
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets.owcloudvenndiagram import OWCloudVennDiagram

IDENTITY, EQUALITY = Matching(RowsBy.IDENTITY), Matching(RowsBy.EQUALITY)
BY_NAME, BY_TAGS = Matching(RowsBy.COLUMN, "name"), Matching(RowsBy.COLUMN, "tags")
CTRL, NO_KEY = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier
RENAMED = "Some variables have been renamed to avoid duplicates.\n"


def rows_where(data, column, low, high):
    """The rows of a table, or the step for a cloud table, with values in a range."""
    between = data_filter.FilterContinuous.Between
    return data_filter.Values([data_filter.FilterContinuous(column, between, low, high)])(data)


def plain_table(names, kinds, x, values=("p", "q", "r")):
    """A small table with a text column to match by."""
    domain = Domain(
        [ContinuousVariable("x"), DiscreteVariable("kind", values=values)],
        None,
        [StringVariable("name")],
    )
    metas = np.array(names, dtype=object).reshape(-1, 1)
    return Table.from_numpy(domain, np.column_stack([x, kinds]).astype(float), None, metas)


def values_of(table):
    """The values of a table as text, where every missing one is "?"."""
    missing = ("", "nan", "?", None)
    return [
        ["?" if str(row[var]) in missing else str(row[var]) for var in table.domain.variables]
        + ["?" if str(row[var]) in missing else str(row[var]) for var in table.domain.metas]
        for row in table
    ]


class TestCloudVennDiagram(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = small_table(60)
        self.cloud = self.upload(self.local)

    def step(self, data, recipe):
        """``data`` after a recipe, on the machine for a cloud table."""
        if is_cloud_table(data):
            return preprocessed(data, recipe, self.client, self.machine_id)
        return recipe(data)

    def subsets(self, data):
        """Five tables made from one: some rows, other columns, shuffled values, some rows
        several times, and a feature that is a meta column."""
        domain = data.domain
        columns = Domain(domain.attributes[2:] + domain.attributes[:2], None, domain.metas)
        shuffled = ShuffledValues(Randomize.RandomizeAttributes, 50)
        roles = Domain(domain.attributes[1:4], domain.class_var, (domain["kind"], *domain.metas))
        return [
            rows_where(data, "z", -0.8, 5),
            rows_where(data, "z", -5, 0.7).transform(columns),
            self.step(rows_where(data, "z", -0.3, 0.9), shuffled),
            self.step(data, Sample(Sampling(SamplingType.BOOTSTRAP))),
            rows_where(data, "z", 0, 1.5).transform(roles),
        ]

    def venn(self, cls, tables, **settings):
        """The widget after it got the tables."""
        w = self.create_widget(cls, stored_settings=settings)
        self.send_tables(w, tables)
        return w

    def send_tables(self, w, tables):
        for i, table in enumerate(tables):
            self.send_signal(w.Inputs.data, table, i, widget=w)
        self.wait_until_finished(w, timeout=60000)

    def choose(self, w, matching):
        """Match the rows so, as the user does; ``None``: compare the columns."""
        if matching is None:
            w.controls.rowwise.buttons[0].click()
        else:
            wanted = {IDENTITY: IDENTITY_STR, EQUALITY: EQUALITY_STR}.get(matching, matching.column)
            box = w.controls.selected_feature
            box.setCurrentIndex([getattr(v, "name", v) for v in box.model()].index(wanted))
            box.activated[int].emit(box.currentIndex())
        self.wait_until_finished(w, timeout=60000)

    def select(self, w, regions):
        w.scene.blockSignals(True)
        for i, area in enumerate(w.vennwidget.vennareas()):
            area.setSelected(i in regions)
        w.scene.blockSignals(False)
        w.scene.selectionChanged.emit()
        self.wait_until_finished(w, timeout=60000)

    def drawn(self, w):
        """The numbers of the tables and of the regions, and the regions' tooltips."""
        numbers = [item.informativeText for item in w.vennwidget.items()]
        areas = w.vennwidget.vennareas()
        return numbers, [area.text.toPlainText() for area in areas], [a.toolTip() for a in areas]

    def assert_same_output(self, cloud, local):
        assert (cloud is None) == (local is None)
        if local is None:
            return
        got = self.rows(cloud)
        assert got.domain == local.domain == cloud.domain
        assert [v.name for v in got.domain.variables] == [v.name for v in local.domain.variables]
        for var, expected in zip(got.domain.attributes, local.domain.attributes, strict=True):
            assert var.attributes == expected.attributes
        assert values_of(got) == values_of(local)
        assert cloud.ref.n_rows == len(local)

    def test_same_as_orange(self):
        """Counts, texts and outputs for each way to match rows and columns, for one to five
        tables and several selected regions."""
        clouds, locals_ = self.subsets(self.cloud), self.subsets(self.local)
        same = [self.cloud.transform(Domain(self.cloud.domain[:3])), self.cloud]
        same_local = [self.local.transform(Domain(self.local.domain[:3])), self.local]
        cases = [
            # (tables, matching, selected regions, output duplicates)
            ([0], IDENTITY, [1], False),
            ([0, 1], IDENTITY, [2, 3], False),
            ([2, 0, 1], IDENTITY, [1, 3, 7], False),
            ([0, 1, 2, 3, 4], IDENTITY, [], False),
            ([0, 1, 2, 3, 4], IDENTITY, [11, 27, 8, 31], False),
            ([0, 3], EQUALITY, [3], False),
            ([1, 0, 4], BY_NAME, [7], False),
            ([1, 0, 4], BY_NAME, [7], True),
            ([0, 1, 3, 2], BY_TAGS, [15, 5, 2], False),
            ([3, 0, 1], BY_TAGS, [7, 1], True),
            ("columns", None, [], False),
            ("columns", None, [3], False),
            ("columns", None, [2], False),
        ]
        renamed = 0
        for tables, matching, regions, duplicates in cases:
            with self.subTest(tables=tables, matching=matching, regions=regions):
                n = len(same if tables == "columns" else tables)
                by, column = matching or IDENTITY
                w = self.venn(  # as in a saved workflow; other tests click
                    OWCloudVennDiagram,
                    same if tables == "columns" else [clouds[i] for i in tables],
                    rowwise=matching is not None,
                    matched_by=[by.value, column],
                    selection=regions,
                    selected_among=n,
                    output_duplicates=duplicates,
                )
                drawn, outputs = self.drawn(w), self.outputs(w)
                orange = self.venn(
                    OWVennDiagram,
                    same_local if tables == "columns" else [locals_[i] for i in tables],
                    output_duplicates=duplicates,
                )
                self.choose(orange, matching)
                self.select(orange, regions)
                expected, expected_outputs = self.drawn(orange), self.outputs(orange)
                assert not w.Error.active
                numbers, texts, tips = expected
                assert drawn[:2] == (numbers, texts)
                if matching in (IDENTITY, EQUALITY):  # by a column, Orange's have texts too
                    assert drawn[2] == tips
                assert (outputs[0] is not None) == any(int(texts[r] or 0) for r in regions)
                if matching == EQUALITY:  # Orange's rows are in the random order of hashes
                    for cloud, local in zip(outputs, expected_outputs, strict=True):
                        got = self.rows(cloud)
                        assert got.domain == local.domain
                        assert sorted(values_of(got)) == sorted(values_of(local))
                    continue
                for cloud, local in zip(outputs, expected_outputs, strict=True):
                    self.assert_same_output(cloud, local)
                if any("(1)" in v.name or "(2)" in v.name for v in outputs[1].domain.variables):
                    renamed += 1
                    assert w.Warning.renamed_vars.is_shown()
                else:
                    assert not w.Warning.renamed_vars.is_shown()
        assert renamed >= 2

    def test_tables_that_were_loaded_apart(self):
        """The same rows, loaded twice, have none in common by identity, and the widget says
        why. By a column they have; their columns can't be compared, as in Orange."""
        other = self.upload(self.local[::-1])
        w = self.venn(OWCloudVennDiagram, [self.cloud, other], selection=[3], selected_among=2)
        assert self.drawn(w)[1] == ["", "60", "60", "0"]
        assert w.Warning.loaded_apart.is_shown()
        assert self.outputs(w)[0] is None and self.outputs(w)[1].ref.n_rows == 120
        self.choose(w, BY_NAME)
        texts = {str(name) for name in self.local.get_column("name")} - {""}
        assert self.drawn(w)[1] == ["", "0", "0", str(len(texts))]
        assert not w.Warning.loaded_apart.is_shown()
        assert self.outputs(w)[0].ref.n_rows == len(texts)
        self.choose(w, None)
        assert self.messages(w) >= {OTHER_ROWS} and not w.vennwidget.vennareas()
        assert self.outputs(w) == [None, None]

    def test_selection(self):
        """A click selects a region and asks the machine for the outputs once, and not again
        for the counts. The selection is saved, stays for other ways to match the rows, and
        goes with other tables."""
        tables = self.subsets(self.cloud)[:3]
        w = self.venn(OWCloudVennDiagram, tables)
        w.show()
        jobs = []
        run_cloud = w.run_cloud
        with patch.object(w, "run_cloud", lambda *a, **k: jobs.append(1) or run_cloud(*a, **k)):
            for region, keys in ((7, NO_KEY), (1, CTRL), (3, NO_KEY)):
                area = w.vennwidget.vennareas()[region]
                place = w.view.mapFromScene(area.text.mapToScene(area.text.boundingRect().center()))
                QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, keys, place)
                self.wait_until_finished(w, timeout=60000)
                assert w.selection == {7: [7], 1: [1, 7], 3: [3]}[region]
        assert len(jobs) == 3
        counts = [int(text or 0) for text in self.drawn(w)[1]]
        selected = self.outputs(w)[0]
        assert selected.ref.n_rows == counts[3] > 0
        again, outputs = self.reopened_with(w, tables)
        assert again.selection == [3] and outputs[0].key == selected.key
        assert again.vennwidget.vennareas()[3].isSelected()
        self.choose(again, BY_TAGS)
        assert again.selection == [3] and again.vennwidget.vennareas()[3].isSelected()
        self.send_signal(again.Inputs.data, self.cloud, 1, widget=again)
        self.wait_until_finished(again, timeout=60000)
        assert again.selection == [] and self.outputs(again)[0] is None

    def reopened_with(self, w, tables):
        settings = w.settingsHandler.pack_data(w)
        again = self.venn(OWCloudVennDiagram, tables, **settings)
        return again, self.outputs(again)

    def test_inputs(self):
        """Local tables are refused with the input's name, a sixth table with Orange's error,
        and a removed link takes its circle away."""
        w = self.venn(OWCloudVennDiagram, [self.cloud, self.local])
        assert self.messages(w) == {LOCAL_INPUT.format(input="Data")}
        assert self.outputs(w) == [None, None] and not w.vennwidget.vennareas()
        self.send_signal(w.Inputs.data, w.Inputs.data.closing_sentinel, 1, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w) and self.drawn(w)[1] == ["", "60"]
        self.send_tables(w, [self.cloud] * 6)
        assert w.Error.too_many_inputs.is_shown() and len(w.vennwidget.vennareas()) == 32

    def test_lost_table(self):
        """After a restart of the machine, the message names the input."""
        w = self.venn(OWCloudVennDiagram, [self.cloud])
        ref = replace(self.cloud.ref, machine_id="another machine")
        self.send_tables(w, [self.cloud, RemoteTable.placeholder(self.cloud.domain, ref)])
        (message,) = self.messages(w)
        assert message == UNAVAILABLE_INPUT.format(
            name=ref.name, input="Data of Cloud Venn Diagram"
        )
        assert self.outputs(w) == [None, None]


# --------------------------------------------------------------------------
# What Orange's widget can't be compared with


def counted(tables, matching):
    """The counts, checked against sets of the rows' keys."""
    counts = match_rows(tables, matching).counts().tolist()
    if matching.by == RowsBy.IDENTITY:
        keys = [set(table.ids.tolist()) for table in tables]
    elif matching.by == RowsBy.COLUMN:
        keys = [set(map(str, t.get_column(matching.column))) - {""} for t in tables]
    else:
        keys = [set(map(tuple, values_of(table))) for table in tables]
    regions = Counter(
        sum(1 << i for i, own in enumerate(keys) if key in own) for key in set().union(*keys)
    )
    assert counts == [regions[region] for region in range(2 ** len(tables))]
    return counts


def test_other_categories_and_order():
    """Categorical values are the same by their names, not their numbers; and rows of the same
    table are put next to each other by identity, wherever they are."""
    first = plain_table(["a", "b", "c", ""], [0, 1, 2, 1], [1, 2, 3, np.nan])
    second = plain_table(["b", "a", "d", ""], [0, 1, 0, 0], [2, 1, 3, np.nan], ("q", "p"))
    tables = [first, second]
    assert counted(tables, EQUALITY) == [0, 1, 1, 3]
    assert counted(tables, BY_NAME) == [0, 1, 1, 2]
    others = [OtherTable("Data", second)]
    joined = VennRows(others, Output.SELECTED, [3], BY_NAME)(first)
    # The numbers of the two lists of values mean other things: two columns.
    assert [v.name for v in joined.domain.attributes] == ["x", "kind (1)", "kind (2)"]
    assert [[str(row[v]) for v in ("kind (1)", "kind (2)")] for row in joined] == [
        ["p", "p"],
        ["q", "q"],
    ]
    every = VennRows(others, Output.SELECTED, [1, 2, 3], BY_NAME, duplicates=True)(first)
    assert [str(row["kind"]) for row in every] == ["p", "p", "q", "q", "r", "q"]
    turned = first[::-1]
    columns = VennColumns([OtherTable("Data", turned)], Output.ANNOTATED, [3])(first)
    assert values_of(columns) == values_of(first)
    with pytest.raises(RecipeError, match="same instances"):
        VennColumns([OtherTable("Data", first[:3])], Output.ANNOTATED, [3])(first)


def test_sparse_features():
    """Sparse tables give the same result as dense ones."""
    dense = plain_table(list("abcab"), [0, 1, 2, 0, 0], [0, 1, 0, 2, 0])
    sparse = dense.copy()
    with sparse.unlocked():
        sparse.X = sp.csr_matrix(dense.X)
    for matching in (IDENTITY, EQUALITY, BY_NAME):
        results = []
        for table in (dense, sparse):
            tables = [table[:3], table[1:]]
            recipe = VennRows([OtherTable("Data", tables[1])], Output.ANNOTATED, [3], matching)
            results.append((counted(tables, matching), values_of(recipe(tables[0]))))
        assert results[0] == results[1]


def test_equal_rows_have_the_same_id():
    """In both outputs, as in Orange, and in a replay on the machine."""
    data = small_table(60)
    others = [OtherTable("Data", Sample(Sampling(SamplingType.BOOTSTRAP))(data))]
    selected, every = (VennRows(others, output, [3], EQUALITY)(data) for output in Output)
    assert 0 < len(selected) < len(every) == len(np.unique(every.ids))
    assert np.isin(selected.ids, every.ids).all()
    by_name = VennRows(others, Output.SELECTED, [3], BY_NAME)
    replayed = loads(dumps(by_name))
    replayed.others = others  # the machine puts its tables there
    np.testing.assert_array_equal(replayed(data).ids, by_name(data).ids)
    assert not np.isin(by_name(data).ids, data.ids).any()


def test_cancel():
    """Comparing all columns stops after the one that it is at."""
    data = plain_table(["a", "b"], np.arange(2), np.arange(2))
    numbers, texts = Domain(data.domain.attributes), Domain([], None, data.domain.metas)
    for some in (data.transform(numbers), data.transform(texts)):
        check = Mock(side_effect=[None, JobCancelled()])
        with pytest.raises(JobCancelled):
            match_rows([some, some], EQUALITY, check)
    store = WorkerStore()
    store.tables["t"] = data
    store.cancelled.add("j")
    with pytest.raises(JobCancelled):
        overlaps(JobContext("j", "overlaps", {"tables": ["t"]}, {"by": "equality"}, {}, store))


def test_memory(monkeypatch):
    """The estimates cover what matching rows and making the outputs take, and the machine
    refuses both with what to do before it starts, if it has less free."""
    n = 200_000  # small ones need more for each row
    names = [f"text {i}" for i in range(n)]
    data = plain_table(names, np.arange(n) % 3, np.arange(n))
    tables = [data[: n // 2], data[n // 4 :], data[::2]]
    others = [OtherTable("Data", table) for table in tables[1:]]
    n_rows = sum(map(len, tables))
    for matching in (IDENTITY, EQUALITY, BY_NAME):
        tracemalloc.start()
        try:
            match_rows(tables, matching)
            peak = tracemalloc.get_traced_memory()[1]
            assert peak < overlaps_module.matching_bytes(n_rows, matching) < 4 * peak
            recipe = VennRows(others, Output.ANNOTATED, [7], matching)
            needed = recipe.result_bytes(tables[0])
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
            recipe(tables[0])
            peak = tracemalloc.get_traced_memory()[1] - before
            assert peak < needed < 4 * peak
        finally:
            tracemalloc.stop()
    store = WorkerStore()
    store.tables.update(zip(("t-0", "t-1", "t-2"), tables, strict=True))
    params = {"by": "column", "column": "name"}
    ctx = JobContext("j-1", "overlaps", {"tables": list(store.tables)}, params, {}, store)
    assert overlaps(ctx)["counts"] == counted(tables, BY_NAME)
    monkeypatch.setattr(overlaps_module, "make_room", lambda ctx, needed: 1000)
    with pytest.raises(OperationError, match=f"{n_rows:,} rows .* larger machine") as error:
        overlaps(ctx)
    assert error.value.code == ErrorCode.PAYLOAD_TOO_LARGE
