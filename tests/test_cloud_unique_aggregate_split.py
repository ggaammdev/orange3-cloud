"""Cloud Unique, Cloud Aggregate Columns and Cloud Split give what Orange's
widgets give on the full table, with the same messages, also for missing values,
text, times and infinity. Models trained on their columns work on other data. And
what the machine does with a column that would give too many new ones."""

import sys

import numpy as np
import pytest
from Orange.classification import LogisticRegressionLearner
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.widgets.data.owaggregatecolumns import OWAggregateColumns
from Orange.widgets.data.owunique import OWUnique
from Orange.widgets.utils.signals import AttributeList
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.errors import CloudUnsupportedStepError
from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.protocol.recipes.aggregate import AggregatedColumn
from orangecontrib.cloud.protocol.recipes.split import (
    MAX_NEW_COLUMNS,
    DiscreteEncoding,
    OutputType,
    SplitColumn,
    SplitColumnOneHot,
)
from orangecontrib.cloud.protocol.recipes.unique import Keep, UniqueRows
from orangecontrib.cloud.server.ops.derive import check_fit_memory, replay
from orangecontrib.cloud.server.worker import OperationError
from orangecontrib.cloud.widgets.owcloudaggregatecolumns import OWCloudAggregateColumns
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudsplit import OWCloudSplit
from orangecontrib.cloud.widgets.owcloudunique import OWCloudUnique

SPLIT = "Orange.widgets.data.owsplit"
try:
    from Orange.widgets.data.owsplit import OWSplit
except ImportError:
    OWSplit = None  # Orange 3.39 has no Split

TAGS = ["", "a", "a;b", " b ; a", "b;b;c", "y", ";", "c d;a", "x"]


def small_table(n_rows=400, seed=0, infinity=np.inf):
    """Few values per column, so that rows repeat, with missing ones, infinity,
    both zeros, a time, texts with several values and numbers in the metas."""
    rng = np.random.default_rng(seed)
    x = rng.choice([0.0, -0.0, 1.5, infinity, np.nan], n_rows)
    z = rng.normal(size=n_rows)
    day, end = (rng.choice([0.0, 86400.0, np.nan], n_rows) for _ in range(2))
    kind = rng.choice([0, 1, 2, np.nan], n_rows)
    metas = np.empty((n_rows, 3), dtype=object)
    metas[:, 0] = rng.choice(TAGS, n_rows)
    metas[:, 1] = rng.choice([1.0, 2.0, np.nan], n_rows)
    metas[:, 2] = rng.choice(["", "one", "two"], n_rows)
    domain = Domain(
        [
            ContinuousVariable("x"),
            ContinuousVariable("z"),
            TimeVariable("day"),
            TimeVariable("end"),
            DiscreteVariable("kind", values=("a;b", "b; c", "c;c;a")),
        ],
        DiscreteVariable("y", values=("no", "yes")),
        [StringVariable("tags"), ContinuousVariable("m"), StringVariable("name")],
    )
    table = Table.from_numpy(domain, np.zeros((n_rows, 5)), rng.integers(0, 2, n_rows), metas)
    with table.unlocked():  # from_numpy replaces infinity
        table.X = np.column_stack([x, z, day, end, kind])
    return table


class TransformTest(StepWidgetTest):
    __test__ = False

    def setUp(self):
        super().setUp()
        self.local = small_table()
        self.cloud = self.upload(self.local)

    def both(self, cls, orange, configure=None):
        """The Cloud widget and Orange's after the same settings, compared."""
        found = []
        for kind, data in ((cls, self.cloud), (orange, self.local)):
            w, _ = self.run_widget(kind, data)
            if configure:
                configure(w)
                getattr(w, "commit", None) and w.commit.now()
                getattr(w, "apply", None) and w.apply.now()
                self.wait_until_finished(w, timeout=60000)
            found.append((w, self.outputs(w)[0]))
        (w, got), (orange, expected) = found
        assert (got is None) == (expected is None), self.messages(w)
        if expected is not None:
            self.assert_same(got, expected)
        return w, orange

    def without_infinity(self):
        """Tables that a model can learn from, and other data for it."""
        self.local = small_table(infinity=7)
        self.cloud = self.upload(self.local)
        return small_table(50, seed=1, infinity=7)

    def trained_on(self, cloud):
        """A model that the machine trained on all rows of ``cloud``. Its numbers
        differ a little from those of one trained here, on another kind of
        processor."""
        w = self.create_widget(OWCloudLearner)
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.send_signal(w.Inputs.learner, LogisticRegressionLearner(), widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert w.download(), self.messages(w)
        self.wait_until_finished(w, timeout=60000)
        return self.get_output(w.Outputs.local_model, widget=w)


class TestCloudUnique(TransformTest):
    __test__ = True

    def test_same_as_orange(self):
        for tiebreaker in OWCloudUnique.TIEBREAKERS:
            for columns in (["kind"], ["x"], ["y", "day", "tags", "m"], []):

                def configure(w, tiebreaker=tiebreaker, columns=columns):
                    w.tiebreaker = tiebreaker
                    w.selected_vars = [w.data.domain[name] for name in columns]
                    np.random.seed(5)  # Orange's "Random instance"
                    w.seed, w.draw_seed = 5, lambda: 5

                with self.subTest(tiebreaker=tiebreaker, columns=columns):
                    w, orange = self.both(OWCloudUnique, OWUnique, configure)
                    assert not self.messages(w)
                    assert w.controls.tiebreaker.currentText() == tiebreaker

    def test_no_row_left(self):
        def configure(w):
            w.selected_vars = [w.data.domain["y"]]
            w.tiebreaker = "Discard non-unique instances"

        w, _ = self.both(OWCloudUnique, OWUnique, configure)
        assert w.output is None and not self.messages(w)

    def test_random_rows_stay(self):
        """Another random row for each change; the same one after a reopening, for
        the same choice of columns."""
        w, _ = self.run_widget(OWCloudUnique, self.data, tiebreaker="Random instance")
        w.selected_vars = [self.data.domain["color"]]
        ids = []
        for _ in range(2):
            w.commit.now()
            self.wait_until_finished(w)
            ids.append(set(self.rows(self.outputs(w)[0]).get_column("id")))
        assert len(ids[1]) == 3 and ids[0] != ids[1]
        other, (out,) = self.reopened(w, self.data)
        assert [var.name for var in other.selected_vars] == ["color"]
        assert set(self.rows(out).get_column("id")) == ids[1]


class TestCloudAggregateColumns(TransformTest):
    __test__ = True

    def test_same_as_orange(self):
        """Every operation of numbers and of times, and each way to choose columns."""
        numbers, times = ["x", "z", "m"], ["end", "day"]
        cases = [
            {"operation": operation, "variables": columns}
            for operation in OWAggregateColumns.Operations
            for columns in (numbers, times)
        ]
        cases += [{"selection_method": method} for method in (0, 1)]
        cases += [{"variables": ["day", "x"], "operation": "Max", "var_name": "z"}]
        cases += [{"variables": []}]
        for case in cases:

            def configure(w, case=case):
                for name, value in case.items():
                    columns = name == "variables"
                    setattr(w, name, [w.data.domain[v] for v in value] if columns else value)

            with self.subTest(**case):
                w, _ = self.both(OWCloudAggregateColumns, OWAggregateColumns, configure)
                new = w.output.domain.attributes[-1]
                if case.get("variables") == times:
                    counts = ("Sum", "Product", "Variance", "Count non-zero")
                    assert new.is_time == (case["operation"] not in counts)
                w.send_report()
        assert w.output is self.cloud  # no columns: nothing to do

    def test_features_input(self):
        """The columns of the Features input, with Orange's warnings for those
        that can't be used, instead of the ones chosen in the widget."""
        domain = self.local.domain
        absent = [ContinuousVariable(f"absent {i}") for i in range(7)]
        given = AttributeList([domain["x"], domain["kind"], domain["z"], *absent])
        outputs = []
        for cls, data in ((OWCloudAggregateColumns, self.cloud), (OWAggregateColumns, self.local)):
            w = self.create_widget(cls)
            self.send_signal(w.Inputs.features, given, widget=w)
            self.send_signal(w.Inputs.data, data, widget=w)
            self.wait_until_finished(w)
            outputs.append((self.outputs(w)[0], self.messages(w)))
            enabled = [button.isEnabled() for button in w.selection_group.buttons()]
            assert enabled == [False, False, True, False] and not w.controls.variables.isEnabled()
            self.send_signal(w.Inputs.features, None, widget=w)
            assert w.controls.variables.isEnabled() and self.outputs(w) == [data]
        (got, shown), (expected, messages) = outputs
        self.assert_same(got, expected)
        assert shown == messages and len(shown) == 2

    def test_reopened(self):
        """The same column again, and the colors that Orange's Color set here, which
        aren't on the machine."""
        self.cloud.domain["kind"].attributes["colors"] = ("#ff0000", "#00ff00", "#0000ff")
        w, _ = self.run_widget(OWCloudAggregateColumns, self.cloud)
        w.variables, w.operation = [self.cloud.domain["z"]], "Median"
        w.commit.now()
        self.wait_until_finished(w)
        other, (out,) = self.reopened(w, self.cloud)
        assert out.domain == w.output.domain and other.operation_combo.currentText() == "Median"
        assert out.domain["kind"].attributes == self.cloud.domain["kind"].attributes

    def test_model_works_on_other_data(self):
        """As in Orange, on data with a column of that name from the same widget."""

        def configure(w):
            w.variables = [w.data.domain["z"], w.data.domain["m"]]

        other = self.without_infinity()
        w, orange = self.both(OWCloudAggregateColumns, OWAggregateColumns, configure)
        model = self.trained_on(w.output)
        here = LogisticRegressionLearner()(self.outputs(orange)[0])
        assert "agg" in [var.name for var in model.domain.attributes]
        self.send_signal(orange.Inputs.data, other, widget=orange)
        (with_column,) = self.outputs(orange)
        np.testing.assert_allclose(model(with_column, 1), here(with_column, 1), atol=1e-3)
        assert not np.allclose(model(other, 1), here(with_column, 1), atol=1e-3)


has_split = pytest.mark.skipif(OWSplit is None, reason="this Orange has no Split")


class TestCloudSplit(TransformTest):
    __test__ = True

    @has_split
    def test_same_as_orange(self):
        for column, delimiter in (
            ("tags", ";"),
            ("tags", " "),
            ("name", "n"),
            ("kind", ";"),
            ("kind", "; "),
            ("y", "e"),
        ):
            for output in OutputType:

                def configure(w, settings=(column, delimiter, int(output))):
                    w.attribute = w.data.domain[settings[0]]
                    _, w.delimiter, w.output_type = settings

                with self.subTest(column=column, delimiter=delimiter, output=output):
                    w, _ = self.both(OWCloudSplit, OWSplit, configure)
                    assert len(w.output.domain) > len(self.local.domain)
                    spaces = (column, delimiter) == ("kind", ";")
                    assert w.Warning.spaces.is_shown() == spaces and not w.Error.active

    @has_split
    def test_model_works_on_other_data(self):
        """On local data without the new columns: it makes them itself."""
        other = self.without_infinity()
        w, _ = self.run_widget(OWCloudSplit, self.cloud)
        w.attribute, w.output_type = self.cloud.domain["tags"], int(OutputType.NUMERICAL)
        w.commit.now()
        self.wait_until_finished(w)
        model = self.trained_on(w.output)
        orange, _ = self.run_widget(OWSplit, self.local)
        orange.attribute, orange.output_type = self.local.domain["tags"], 1
        orange.apply.now()
        here = LogisticRegressionLearner()(self.outputs(orange)[0])
        assert model.domain == here.domain
        np.testing.assert_allclose(model(other, 1), here(other, 1), atol=1e-3)

    @has_split
    def test_oranges_split_is_refused(self):
        w, (out,) = self.run_widget(OWSplit, self.data)  # of a categorical column
        with pytest.raises(CloudUnsupportedStepError, match="use Cloud Split"):
            resolve(out, self.client, self.machine_id)

    def test_messages(self):
        w, _ = self.run_widget(OWCloudSplit, self.cloud.transform(Domain(self.cloud.domain[:2])))
        assert w.output is None and w.Warning.no_disc.is_shown()
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.wait_until_finished(w)
        assert w.output is not None and not w.Warning.no_disc.is_shown()
        w.delimiter = ""
        w.commit.now()
        assert w.output is None and w.Error.no_delimiter.is_shown()

    def test_too_many_new_columns(self):
        """Refused by the machine before it makes anything, with the reason."""
        local = Table.from_numpy(
            Domain([], None, [StringVariable("id")]),
            np.empty((MAX_NEW_COLUMNS + 1, 0)),
            None,
            np.array([[f"row{i}"] for i in range(MAX_NEW_COLUMNS + 1)], dtype=object),
        )
        w, (out,) = self.run_widget(OWCloudSplit, self.upload(local))
        assert out is None and "'id' has more than 5,000 different" in str(w.Error.cloud_error)
        step = SplitColumn("id", ";")
        with pytest.raises(OperationError, match=r"^Splitting 'id' gives 5,000 new columns\. Fit"):
            check_fit_memory(local[1:], step, 10**8)


def test_split_without_qt(monkeypatch):
    """The machine has no Qt and an older Orange no Split: the add-on's classes
    give the same columns as Orange's, and pickle as Orange's."""
    data, other = small_table(6000), small_table(30, seed=1)
    steps = [SplitColumn(c, ";", kind) for c in ("tags", "kind") for kind in OutputType]
    expected = [step(data) for step in steps] if OWSplit else []
    original = sys.modules.get(SPLIT)
    monkeypatch.setitem(sys.modules, SPLIT, None)  # import fails
    results = [step(data) for step in steps]
    formulas = [table.domain.attributes[-1].compute_value for table in results]
    assert type(formulas[0].compute_shared) is SplitColumnOneHot
    assert type(formulas[-1]) is DiscreteEncoding
    domains = [loads(dumps(table.domain)) for table in results]
    for table, domain in zip(results, domains, strict=True):
        assert domain == table.domain
        np.testing.assert_array_equal(data.transform(domain).X, table.X)
    if OWSplit is None:
        return
    pickles = [dumps(domain) for domain in domains]
    monkeypatch.setitem(sys.modules, SPLIT, original)
    for table, here, pickled in zip(results, expected, pickles, strict=True):
        np.testing.assert_array_equal(table.X, here.X)
        assert loads(pickled) == here.domain
        np.testing.assert_array_equal(
            other.transform(table.domain).X, other.transform(here.domain).X
        )


def test_sparse_features():
    """The new column has its values too: with Orange's widget, they are missing."""
    dense = Table("iris")
    sparse = dense.to_sparse()
    step = AggregatedColumn(["sepal length", "petal width"], "Sum", "agg")
    result = step(sparse)
    assert result.is_sparse() and result.domain == step(dense).domain
    np.testing.assert_array_equal(result.X.toarray(), step(dense).X)


def test_steps_leave_the_table_alone():
    """The steps never change the table that they get, not even its infinity,
    and an empty table goes through them."""
    data = small_table()
    before = data.copy()
    steps = [
        UniqueRows(["x", "name"], Keep.LAST),
        AggregatedColumn(["x", "m"], "Max", "agg"),
        SplitColumn("tags", ";"),
    ]
    for step in steps:
        result = replay(data, [("preprocess", step)])
        assert np.isinf(result.X).any()
        assert replay(data[:0], [("preprocess", step)]).domain[:5] == data.domain[:5]
    np.testing.assert_array_equal(data.X, before.X)
    np.testing.assert_array_equal(data.metas.astype(str), before.metas.astype(str))
