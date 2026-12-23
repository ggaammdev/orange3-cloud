"""Cloud Concatenate, and steps that use more than one cloud table: with each
option the widget gives Orange's Concatenate's columns, rows and warnings on the
full tables; tables with steps of their own, fitted or concatenated ones, and
the same table twice go in; a change upstream computes again, and a table that
the machine dropped is made again."""

from unittest.mock import patch

import numpy as np
import pytest
import scipy.sparse as sp
from Orange.data import ContinuousVariable, Domain, Table
from Orange.preprocess import Normalize
from Orange.widgets.data.owconcatenate import OWConcatenate
from Orange.widgets.data.owfeatureconstructor import ContinuousDescriptor, DiscreteDescriptor
from test_derive import CloudTableTest
from test_orange_copies import FOLLOWS, orange_version

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.data.remote_table import (
    LOCAL_INPUT,
    RemoteTable,
    TableUnavailableError,
    preprocessed,
    resolve,
)
from orangecontrib.cloud.protocol.recipes.concatenate import Concatenate
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.protocol.tables import ColumnRole, ColumnSpec
from orangecontrib.cloud.widgets.owcloudconcatenate import OWCloudConcatenate

UNAVAILABLE = "The cloud table 'data' ({} of Cloud Concatenate) is no longer available"


def formula(name, expression):
    return ContinuousDescriptor(name, expression, 3)


class TestCloudConcatenate(CloudTableTest):
    __test__ = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.colors = cls.csv.with_name("colors.csv")
        # Other values of color, more decimals, a numeric "id" and no "x3".
        cls.colors.write_text(
            "x2,color,label,id,x1\n" + "7.123456,pink,yes,1,2\n3,blue,maybe,2,\n,,no,3,4\n" * 5
        )

    def load_colors(self):
        job = self.client.create_table(
            upload_id=self.client.upload(self.colors).id,
            name="colors",
            columns=[ColumnSpec(name="label", role=ColumnRole.TARGET)],
        )
        table_id = self.client.wait_for_job(job, timeout=300).tables["table"].id
        data = RemoteTable.open(self.client, table_id, self.machine_id)
        return data, self.client.table_rows(table_id, 0, 100)

    def concatenate(self, tables, primary=None, cls=OWCloudConcatenate, **settings):
        """The widget after it got the tables, and its output."""
        w = self.create_widget(cls, stored_settings=settings)
        if primary is not None:
            self.send_signal(w.Inputs.primary_data, primary, widget=w)
        for i, table in enumerate(tables):
            self.send_signal(w.Inputs.additional_data, table, i, widget=w)
        self.wait_until_finished(w, timeout=60000)
        return w, self.get_output(w.Outputs.data, widget=w)

    def rows(self, data):
        table_id = resolve(data, self.client, self.machine_id)
        return self.client.table_rows(table_id, 0, 10 * self.N_ROWS)

    def assert_same(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain == cloud.domain
        for table in (got, cloud):
            for var, expected in zip(
                table.domain.variables + table.domain.metas,
                local.domain.variables + local.domain.metas,
                strict=True,
            ):
                if var.is_discrete:
                    assert var.values == expected.values
                if var.is_continuous:
                    assert var.number_of_decimals == expected.number_of_decimals
        columns = cloud.domain.variables + cloud.domain.metas
        expected = local.domain.variables + local.domain.metas
        assert [v.attributes for v in columns] == [v.attributes for v in expected]
        np.testing.assert_array_equal(got.X, local.X)
        np.testing.assert_array_equal(got.Y, local.Y)
        for var in local.domain.metas:
            kind = float if var.is_primitive() else str
            np.testing.assert_array_equal(
                got.get_column(var).astype(kind), local.get_column(var).astype(kind)
            )
        assert cloud.ref.n_rows == len(local) and cloud.ref.name == local.name

    def test_same_as_orange(self):
        """The columns, rows and messages of Orange's widget, for each option."""

        def prepared(data, colors):
            """The input tables, made with Orange's own widgets."""
            part = self.select_rows(self.select_columns(data))
            total = self.feature_constructor(part, formula("sum", "x1 + x2"))
            other = self.feature_constructor(
                colors, formula("sum", "x2 * 2"), DiscreteDescriptor("x3", "a", ("a", "b"), False)
            )
            # The same columns, one of them with other labels.
            x1 = data.domain["x1"]
            x1.attributes = {"unit": "m", "m": 1}
            other_x1 = x1.copy()
            other_x1.attributes = {"unit": "km", "km": 1}
            attributes = [other_x1 if var is x1 else var for var in data.domain.attributes]
            labelled = data.transform(Domain(attributes, data.domain.class_vars, data.domain.metas))
            return {
                "data": data,
                "part": part,
                "sum": total,
                "colors": colors,
                "other": other,
                "labelled": labelled,
            }

        clouds, locals_ = self.load_colors(), None
        cloud = prepared(self.data, clouds[0])
        locals_ = prepared(self.full, clouds[1])
        sources = {"append_source_column": True}
        cases = [
            # (primary table, additional tables, settings)
            (None, ("data", "part", "colors"), {}),
            (None, ("data", "part", "colors"), {"merge_type": 1}),
            (None, ("part", "data"), sources),
            (None, ("colors",), {**sources, "source_column_role": 1, "source_attr_name": "x1"}),
            (None, ("sum", "other"), {**sources, "source_column_role": 2}),
            (None, ("sum", "other"), {"ignore_compute_value": True}),
            (None, ("part", "labelled", "data"), {"merge_type": 1}),
            ("data", ("colors", "sum"), {"merge_type": 1, "ignore_compute_value": True}),
            ("part", ("data", "other"), {**sources, "source_column_role": 1}),
            ("part", ("part", "part"), {"ignore_names": True, **sources}),
            ("part", ("part",), {"ignore_names": True, **sources, "source_column_role": 2}),
            ("part", ("data",), {"ignore_names": True}),
        ]
        if orange_version() < FOLLOWS:
            # Orange 3.39's own widget stops with an error there.
            cases = [c for c in cases if c[2] != {"ignore_names": True, **sources}]
        shown = set()
        for primary, names, settings in cases:
            with self.subTest(primary=primary, tables=names, **settings):
                results = []
                for cls, tables in ((OWCloudConcatenate, cloud), (OWConcatenate, locals_)):
                    more = [tables[name] for name in names]
                    w, out = self.concatenate(more, tables.get(primary), cls, **settings)
                    messages = {"".join(str(m)) for m in (*w.Warning.active, *w.Error.active)}
                    results.append((out, messages))
                (got, got_messages), (expected, messages) = results
                assert got_messages == messages
                shown |= messages
                if expected is None:
                    assert got is None
                else:
                    self.assert_same(got, expected)
        assert len(shown) == 3  # both warnings and the error were tried

    def test_tables_with_steps_of_their_own(self):
        """Tables that the machine fitted or put together itself go in, also
        the same one twice; later steps replay on the result."""
        normalized = preprocessed(self.data, Normalize(), self.client, self.machine_id)
        _, twice = self.concatenate([normalized, normalized])
        local = Normalize()(self.full)
        _, local_twice = self.concatenate([local, local], cls=OWConcatenate)
        self.assert_same(twice, local_twice)
        part, local_part = self.select_rows(twice), self.select_rows(local_twice)
        _, nested = self.concatenate([part, twice, part])
        _, local_nested = self.concatenate([local_part, local_twice, local_part], cls=OWConcatenate)
        self.assert_same(nested, local_nested)
        self.assert_same_rows(self.select_columns(nested), self.select_columns(local_nested))

    def assert_same_rows(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain
        np.testing.assert_array_equal(got.X, local.X)

    def test_change_upstream_and_dropped_tables(self):
        """A change of an additional table computes the result again. A table
        that was dropped is made again, and the result is then found."""
        doubled, tripled = (
            self.feature_constructor(self.data, formula("more", f"x2 * {n}")) for n in (2, 3)
        )
        w, out = self.concatenate([self.data, doubled])
        first = resolve(out, self.client, self.machine_id)
        self.send_signal(w.Inputs.additional_data, tripled, 1, widget=w)
        self.wait_until_finished(w)
        changed = self.get_output(w.Outputs.data, widget=w)
        more = self.rows(changed).get_column("more")
        np.testing.assert_allclose(more[self.N_ROWS :], self.full.get_column("x2") * 3)
        assert resolve(changed, self.client, self.machine_id) != first
        # The machine drops the additional table: the result keeps its key.
        self.client.delete_table(resolve(doubled, self.client, self.machine_id))
        assert resolve(out, self.client, self.machine_id) == first
        # It drops the additional table just before the step that uses it.
        self.client.delete_table(first)
        derive, dropped = CloudClient.derive, []

        def dropping(client, table_id, steps, name=None, columns=None, tables=None):
            if tables and not dropped:
                dropped.extend(tables.values())
                client.delete_table(dropped[0])
            return derive(client, table_id, steps, name, columns, tables)

        with patch.object(CloudClient, "derive", dropping):
            self.send_signal(w.Inputs.additional_data, doubled, 1, widget=w)
            self.wait_until_finished(w)
        assert dropped and not w.Error.active
        again = self.get_output(w.Outputs.data, widget=w)
        more = self.rows(again).get_column("more")
        np.testing.assert_allclose(more[self.N_ROWS :], self.full.get_column("x2") * 2)

    def test_messages_name_the_input(self):
        """Local data and tables of another machine are refused with the name of
        their input, also when a later widget needs the result."""
        elsewhere = RemoteTable.from_info(
            self.client.table_info(self.table_id), self.data.domain, "another machine"
        )
        gone = RemoteTable.placeholder(self.data.domain, self.data.ref.add("filter", None))
        object.__setattr__(gone.ref, "table_id", "t-gone")
        for bad in (elsewhere, gone):
            w, out = self.concatenate([self.data, bad])
            assert out is None
            assert UNAVAILABLE.format("Additional Data") in str(w.Error.cloud_error)
            w, out = self.concatenate([self.data], primary=bad)
            assert out is None
            assert UNAVAILABLE.format("Primary Data") in str(w.Error.cloud_error)
        w, out = self.concatenate([self.data, self.full])
        assert out is None
        assert str(w.Error.cloud_error) == LOCAL_INPUT.format(input="Additional Data")
        _, out = self.concatenate([self.data, self.data])
        with pytest.raises(TableUnavailableError, match="Additional Data of Cloud Concatenate"):
            resolve(self.select_columns(out), self.client, "another machine")

    def test_no_old_output_without_a_machine(self):
        w, out = self.concatenate([self.data, self.data])
        assert out is not None
        self.session.disconnect(forget=False, wait=True)
        w.controls.merge_type.buttons[1].click()
        assert self.get_output(w.Outputs.data, widget=w) is None
        self.session.reattach(wait=True)
        self.process_events()
        self.wait_until_finished(w)
        assert self.get_output(w.Outputs.data, widget=w) is not None

    def test_one_table_passes_through(self):
        w, out = self.concatenate([self.data])
        assert out is self.data and w.task is None
        w, out = self.concatenate([])
        assert out is None and not w.Error.active


def test_local_tables():
    """The recipe works on any tables, without a machine."""
    iris = Table("iris")
    result = Concatenate([OtherTable("Additional Data", iris)])(iris[:10])
    assert len(result) == 160 and result.domain == iris.domain


def test_memory_of_sparse_tables():
    """Only the values that they have count, but all cells if the columns differ."""
    x = [ContinuousVariable(f"x{i}") for i in range(2000)]
    table = Table.from_numpy(Domain(x), sp.random(1000, 2000, 0.001, "csr", random_state=0))
    other = Table.from_numpy(Domain(x[1:]), table.X[:, 1:])
    for extra, least, most in ((table, 2 * table.X.nnz * 12, 10**6), (other, 32 * 10**6, 10**8)):
        recipe = Concatenate([OtherTable("Additional Data", extra)])
        assert least <= recipe.result_bytes(table) <= most


def test_infinity_stays_in_the_tables_put_together():
    """Orange puts missing values in the place of infinity in the result, and
    the tables on the machine keep theirs."""

    def table(*names):
        data = Table.from_domain(Domain([ContinuousVariable(name) for name in names]), 2)
        with data.unlocked():
            data.X[:] = [[1, np.inf], [-np.inf, 4]]
        return data

    for names, options in ((("x", "y"), {}), (("u", "v"), {"primary": True, "ignore_names": True})):
        data, other = table("x", "y"), table(*names)
        result = Concatenate([OtherTable("Additional Data", other)], **options)(data)
        np.testing.assert_array_equal(result.X, [[1, np.nan], [np.nan, 4]] * 2)
        for kept in (data, other):
            assert np.isinf(kept.X).sum() == 2
