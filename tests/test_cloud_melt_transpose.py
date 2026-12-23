"""Cloud Melt and Cloud Transpose give what Orange's widgets give on the full table,
with the same first choices and messages; and what the machine refuses."""

import numpy as np
import pytest
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
)
from Orange.data import filter as data_filter
from Orange.data.util import get_unique_names_duplicates
from Orange.widgets.data.owmelt import OWMelt
from Orange.widgets.data.owtranspose import OWTranspose
from step_widgets import TransformTest, small_table
from test_orange_copies import FOLLOWS, orange_version

from orangecontrib.cloud.protocol.recipes.reshape import (
    DUPLICATE_NAMES,
    Melt,
    Transpose,
    different_names,
)
from orangecontrib.cloud.server.ops.derive import check_fit_memory, replay
from orangecontrib.cloud.server.worker import OperationError
from orangecontrib.cloud.widgets.owcloudmelt import OWCloudMelt
from orangecontrib.cloud.widgets.owcloudtranspose import OWCloudTranspose

NUMBERS = "Categorical features have been encoded as numbers."


def with_identifiers(data, seed=0):
    """``data`` with columns that can name its rows: a text and a categorical one, both
    missing in some rows, among other columns."""
    rng = np.random.default_rng(seed)
    n, domain = len(data), data.domain
    code = DiscreteVariable("code", values=[f"c{i}" for i in range(n)])
    table = data.transform(
        Domain((*domain.attributes, code), domain.class_vars, (*domain.metas, StringVariable("id")))
    )
    with table.unlocked():
        table.X[:, -1] = np.where(rng.random(n) < 0.1, np.nan, rng.permutation(n))
        table.metas[:, -1] = [f"row {i}" if i % 7 else "" for i in range(n)]
    return table


class TestCloudMelt(TransformTest):
    __test__ = True

    def options(self, idvar=None, **settings):
        def configure(w):
            for name, value in settings.items():
                setattr(w, name, value)
            w.idvar = None if idvar is None else w.data.domain[idvar]

        return configure

    def test_same_as_orange(self):
        """Every option, with rows named by a number, a text and a category."""
        self.local = with_identifiers(self.local)
        self.cloud = self.upload(self.local)
        names = {"item_var_name": "code", "value_var_name": "row"}
        for idvar in (None, "id", "code"):
            for settings in (
                {},
                {"exclude_zeros": True},
                {"only_numeric": False},
                {"only_numeric": False, "exclude_zeros": True, **names},
            ):
                with self.subTest(idvar=idvar, **settings):
                    w, orange = self.both(OWCloudMelt, OWMelt, self.options(idvar, **settings))
                    assert w.idvar_model[1:] == orange.idvar_model[1:]
                    first, item = w.output.domain.attributes
                    expected = self.outputs(orange)[0].domain
                    assert item.values == expected[1].values
                    assert idvar is None or first.values == expected[0].values
                    assert not self.messages(w) and w.output.ref.n_rows > 600

    def test_first_choice(self):
        """The machine finds the columns that can name the rows. The only one is
        chosen; the choice stays with the workflow, and also goes to other data that
        have the column."""
        w, orange = self.both(OWCloudMelt, OWMelt)
        assert w.idvar_model[1:] == orange.idvar_model[1:] == [] and w.idvar is None
        assert w.Information.no_suitable_features.is_shown()
        full, domain = with_identifiers(self.local), self.local.domain
        self.local = full.transform(Domain(domain.attributes, None, full.domain.metas))
        self.cloud = self.upload(self.local)
        w, orange = self.both(OWCloudMelt, OWMelt)
        assert w.idvar == orange.idvar == self.local.domain["id"]
        assert not w.Information.no_suitable_features.is_shown()

        w.idvar = None
        w.commit.now()
        self.wait_until_finished(w)
        other, (out,) = self.reopened(w, self.cloud)
        assert other.idvar is None and other.idvar_model[1:] == [self.local.domain["id"]]
        assert out.domain == w.output.domain and out.domain[0].name == "row"
        both = self.upload(full)
        self.send_signal(other.Inputs.data, both, widget=other)
        self.wait_until_finished(other)
        assert other.idvar is None and len(other.idvar_model) == 3
        other.idvar = both.domain["code"]
        other.commit.now()
        self.wait_until_finished(other)
        part = both.transform(Domain(both.domain.attributes))
        self.send_signal(other.Inputs.data, part, widget=other)
        self.wait_until_finished(other)
        assert other.idvar == both.domain["code"] and other.output.domain[0].name == "code"

    def test_sparse(self):
        """Only the values that a sparse table has, in Orange's order."""
        dense = Table("iris")
        with dense.unlocked():
            dense.X[dense.X < 1] = 0
        self.local = dense.to_sparse()
        self.cloud = self.upload(self.local)
        for settings in ({}, {"exclude_zeros": True, "only_numeric": False}):
            w, _ = self.both(OWCloudMelt, OWMelt, self.options(**settings))
            assert w.output.ref.n_rows == np.count_nonzero(dense.X) < dense.X.size

    def test_nothing_to_melt(self):
        domain = self.cloud.domain
        self.cloud, self.local = (
            table.transform(Domain([domain["kind"]], None, domain.metas))
            for table in (self.cloud, self.local)
        )
        if orange_version() >= FOLLOWS:  # an empty table before
            w, orange = self.both(OWCloudMelt, OWMelt)
            assert self.messages(w) == self.messages(orange) == {"No features to melt"}
        self.both(OWCloudMelt, OWMelt, self.options(only_numeric=False))


class TestCloudTranspose(TransformTest):
    __test__ = True

    def options(self, column, **settings):
        def configure(w):
            w.feature_type = w.GENERIC if column is None else w.FROM_VAR
            w.feature_names_column = None if column is None else w.data.domain[column]
            settings.setdefault("output_column_name", "Feature name")  # Orange 3.39 has no other
            for name, value in settings.items():
                setattr(w, name, value)

        return configure

    def transposed(self, column, **settings):
        """Both widgets' tables, also with the same labels of the columns."""
        w, orange = self.both(OWCloudTranspose, OWTranspose, self.options(column, **settings))
        (expected,) = self.outputs(orange)
        columns = expected.domain.variables + expected.domain.metas
        for domain in (w.output.domain, self.rows(w.output).domain):
            for var, other in zip(domain.variables + domain.metas, columns, strict=True):
                assert var.attributes == other.attributes
                assert not var.is_discrete or var.values == other.values
        return w, orange

    def test_same_as_orange(self):
        """Names from each kind of column, or generic ones."""
        cases = [(None, {}), (None, {"feature_name": "row"}), ("tags", {}), ("m", {}), ("day", {})]
        cases += [(name, {"remove_redundant_inst": True}) for name in ("x", "z", "name")]
        if orange_version() >= FOLLOWS:
            cases += [("name", {"output_column_name": "tags"}), ("z", {"output_column_name": "y"})]
        for column, settings in cases:
            with self.subTest(column=column, **settings):
                w, _ = self.transposed(column, **settings)
                repeated = {DUPLICATE_NAMES.format(column)} if column not in (None, "z") else set()
                assert self.messages(w) == {NUMBERS, *repeated}

    def test_back_again(self):
        """Turned twice, it is the table from before: its target, categories and types."""
        original = self.local
        for column in (None, "name"):
            self.local, self.cloud = original, self.upload(original)
            w, orange = self.transposed(column)
            self.cloud, (self.local,) = w.output, self.outputs(orange)
            w, _ = self.transposed("Feature name")
            back = self.rows(w.output)
            np.testing.assert_array_equal(back.X, original.X[: len(back)])
            assert back.domain.class_vars == original.domain.class_vars
            assert [v.name for v in back.domain.attributes] == ["x", "z", "day", "end", "kind"]

    def test_limit(self):
        """More rows than the limit are refused, with their number and what to do."""
        w, (out,) = self.run_widget(OWCloudTranspose, self.cloud, max_rows=399)
        (message,) = self.messages(w) - {NUMBERS}
        assert out is None and "has 400 rows" in message and "limit is 399" in message
        assert "Cloud Data Sampler or Select Rows" in message
        w.max_rows = 400
        w.commit.now()
        self.wait_until_finished(w)
        assert len(w.output.domain.attributes) == 400
        other, _ = self.reopened(w, self.cloud)
        assert other.max_rows == 400 and other.output.domain == w.output.domain

    def test_own_labels(self):
        """A new column doesn't get the labels of an old one with the same name."""
        w, orange = self.transposed(None)
        self.cloud, (self.local,) = w.output, self.outputs(orange)
        w, _ = self.transposed(None)
        assert w.output.domain[0].name == "Feature 1" and "Feature 001" in self.cloud.domain


class TestEmpty(TransformTest):
    __test__ = True

    def test_no_rows(self):
        """A table without rows gives nothing, as in Orange."""
        none = data_filter.FilterContinuous("z", data_filter.FilterContinuous.Greater, 1e9)
        self.cloud, self.local = (
            data_filter.Values([none])(table) for table in (self.cloud, self.local)
        )
        for cls, orange in ((OWCloudMelt, OWMelt), (OWCloudTranspose, OWTranspose)):
            w, _ = self.both(cls, orange)
            assert w.output is None and not w.Error.active


def test_different_names():
    """The numbers after equal names are Orange's, also next to numbered ones."""
    rng = np.random.default_rng(0)
    parts = ["a", "b", "", "a (1)", "a (2)", "a (7)", "b (2) (3)", "b (2)", "(1)", " (4)", "a\n(2)"]
    for size in rng.integers(0, 15, 300):
        names = [str(name) for name in rng.choice(parts, size)]
        assert different_names(names) == get_unique_names_duplicates(names)


def test_repeatable_without_changes():
    """Both give the same rows and IDs each time, other IDs than the table's, and leave
    the table as it is."""
    data = with_identifiers(small_table())
    before = data.copy()
    recipes = [Melt("id"), Melt("code", only_numeric=False), Transpose("name"), Transpose("tags")]
    for recipe in [*recipes, Transpose("x", remove_redundant=True)]:
        first, second = (replay(data, [("preprocess", recipe)]) for _ in range(2))
        np.testing.assert_array_equal(first.X, second.X)
        np.testing.assert_array_equal(first.ids, second.ids)
        assert not set(first.ids) & set(data.ids)
        np.testing.assert_array_equal(data.X, before.X)
        np.testing.assert_array_equal(data.metas.astype(str), before.metas.astype(str))


def test_refused():
    """The machine counts the rows of the result first; more rows than any limit can't
    become columns."""
    n_rows = 200_000
    data = Table.from_numpy(
        Domain([ContinuousVariable(name) for name in "abc"]), np.ones((n_rows, 3))
    )
    with pytest.raises(OperationError, match="Melting 3 columns of 200,000 rows gives 600,000"):
        check_fit_memory(data, Melt(), 10**7)
    check_fit_memory(data, Melt(), 10**8)
    with pytest.raises(OperationError, match=r"200,000 rows.*limit is 20,000.*Select Rows\."):
        replay(data, [("preprocess", Transpose(max_rows=10**6))])
