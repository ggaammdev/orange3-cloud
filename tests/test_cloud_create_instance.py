"""Cloud Create Instance: the tables of Orange's Create Instance for the same settings,
the row's own output, and values that are saved as plain ones."""

import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.widgets.data.owcreateinstance import (
    ContinuousVariableEditor,
    OWCreateInstance,
    ValueRole,
)
from orangecanvas.scheme.readwrite import literal_dumps
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.protocol.recipes.instance import (
    MARK,
    SOURCE_LABEL,
    CreatedInstance,
    WithInstance,
)
from orangecontrib.cloud.widgets.owcloudcreateinstance import OWCloudCreateInstance
from orangecontrib.cloud.widgets.owcloudselectbydataindex import OWCloudSelectByDataIndex


def finite_table():
    """Without infinity, for which Orange's editor fails, and with a column that has no
    values."""
    table = small_table(infinity=7.25)
    domain = table.domain
    empty = ContinuousVariable("empty")
    wide = table.transform(Domain([*domain.attributes, empty], domain.class_vars, domain.metas))
    wide.name = "small"
    return wide


class TestCloudCreateInstance(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = finite_table()
        self.cloud = self.upload(self.local)

    def assert_same_data(self, cloud, local):
        """As Orange's, whose new column is marked with its widget's class."""
        marks = [v.attributes.get(SOURCE_LABEL) for v in local.domain.metas]
        if marks[-1] is not None:  # Orange puts whole numbers there
            with local.unlocked(local.metas):
                local.metas[:, -1] = local.metas[:, -1].astype(float)
        got = self.rows(cloud)
        ours = [v.attributes.get(SOURCE_LABEL) for v in got.domain.metas]
        assert [m and MARK for m in marks] == ours
        self.assert_same(cloud, local)
        for a, b in zip(got.domain.metas, local.domain.metas, strict=True):
            assert not b.is_discrete or a.values == b.values

    def set_value(self, w, name, value):
        for row in range(w.model.rowCount()):
            if w.model.data(w.model.index(row, 0)) == name:
                w.model.setData(w.model.index(row, 1), value, ValueRole)

    def test_same_as_orange(self):
        orange = self.create_widget(OWCreateInstance)
        self.send_signal(orange.Inputs.data, self.local, widget=orange)
        w, (data, row) = self.run_widget(OWCloudCreateInstance, self.cloud)
        assert not self.messages(w) and w.Information.nans_removed.is_shown()
        assert orange.Information.nans_removed.is_shown()
        self.assert_same_data(data, self.get_output(orange.Outputs.data, widget=orange))

        def compare():
            (data, row) = self.outputs(w)
            self.assert_same_data(data, self.get_output(orange.Outputs.data, widget=orange))
            orange.controls.append_to_data.click()
            alone = self.get_output(orange.Outputs.data, widget=orange)
            self.assert_same(row, alone)
            assert self.rows(row).name and row.ref.name == alone.name == "created"
            w.controls.append_to_data.click()
            assert self.outputs(w)[0].ref == self.outputs(w)[1].ref
            for widget in (w, orange):
                widget.controls.append_to_data.click()

        compare()
        for kind in ("mean", "median"):
            w.set_values(kind)
            orange._initialize_values(kind)
            compare()
        for name, value in (("x", 3.5), ("kind", 2), ("tags", "new; one"), ("m", np.nan), ("y", 0)):
            for widget in (w, orange):
                self.set_value(widget, name, value)
        compare()
        # A row of another table, here or on the machine.
        reference = self.local[7:8]
        self.send_signal(orange.Inputs.reference, reference, widget=orange)
        orange._initialize_values("input")
        for table in (reference, self.upload(reference)):
            w.set_values("median")
            self.send_signal(w.Inputs.reference, table, widget=w)
            w.set_values("input")
            self.wait_until_finished(w, timeout=60000)
            compare()

    def test_reference_with_other_categories(self):
        """Its most frequent category counts by its name. One that the data doesn't
        have, and a column without values, give a missing value."""

        def table(categories, codes):
            domain = Domain([DiscreteVariable("color", categories), ContinuousVariable("n")])
            return Table.from_numpy(domain, np.array([codes, range(len(codes))], dtype=float).T)

        data = self.upload(table(("blue", "red"), [0, 0, 1]))
        for categories, codes, expected in (
            (("red",), [0], 1),
            (("green", "red", "yellow"), [2, 1, 1], 1),
            (("green", "red", "yellow"), [2], np.nan),
            (("blue", "red"), [np.nan, np.nan], np.nan),
        ):
            reference = self.upload(table(categories, codes))
            w, _ = self.run_widget(OWCloudCreateInstance, data, {"reference": reference})
            w.set_values("input")
            self.wait_until_finished(w, timeout=60000)
            np.testing.assert_equal(w.current_values()["color"], expected)

    def test_random_values_are_in_the_range(self):
        w, _ = self.run_widget(OWCloudCreateInstance, self.cloud)
        for _ in range(5):
            w.set_values("random")
            values = w.current_values()
            assert 0 <= values["x"] <= 7.25 and values["kind"] in (0, 1, 2)
            assert np.nanmin(self.local.X[:, 1]) <= values["z"] <= np.nanmax(self.local.X[:, 1])

    def test_the_row_is_found_by_its_id(self):
        """It has the same one in both outputs, and none of the other rows has it."""
        _, (data, row) = self.run_widget(OWCloudCreateInstance, self.cloud)
        more = {"data_subset": row}
        _, (found, others, _) = self.run_widget(OWCloudSelectByDataIndex, data, more)
        assert (found.ref.n_rows, others.ref.n_rows) == (1, len(self.local))
        _, (found, *_) = self.run_widget(OWCloudSelectByDataIndex, self.cloud, more)
        assert found.ref.n_rows == 0

    def test_second_instance_uses_the_same_column(self):
        _, (first, _) = self.run_widget(OWCloudCreateInstance, self.cloud)
        _, (second, _) = self.run_widget(OWCloudCreateInstance, first)
        assert second.domain == first.domain and second.ref.n_rows == len(self.local) + 2
        assert list(self.rows(second).metas[-3:, -1].astype(float)) == [0, 1, 1]

    def test_saved_values(self):
        w, _ = self.run_widget(OWCloudCreateInstance, self.cloud)
        for name, value in (("x", 4.0), ("kind", np.nan), ("name", "mine"), ("m", np.nan)):
            self.set_value(w, name, value)
        w.settingsAboutToBePacked.emit()
        literal_dumps(w.settingsHandler.pack_data(w))  # needs no pickle
        again, (data, _) = self.reopened(w, self.cloud)
        values = again.current_values()
        assert (values["x"], values["name"]) == (4.0, "mine")
        assert np.isnan(values["kind"]) and np.isnan(values["m"])
        self.assert_same(data, self.rows(self.outputs(w)[0]))
        # Without the machine, they are kept for the next time.
        waiting = self.create_widget(OWCloudCreateInstance, stored_settings={"values": {"x": 4.0}})
        waiting.settingsAboutToBePacked.emit()
        assert waiting.values == {"x": 4.0}
        # Values that no longer fit give way to the defaults, and other data has its own.
        odd = {"values": {"kind": 9.0, "x": "text", "tags": 3}}
        other, _ = self.run_widget(OWCloudCreateInstance, self.cloud, **odd)
        assert other.current_values()["kind"] in (0, 1, 2) and other.current_values()["tags"] == ""

    def test_small_numbers_and_infinity(self):
        domain = Domain(
            [ContinuousVariable("tiny"), ContinuousVariable("inf"), ContinuousVariable("same")],
            DiscreteVariable("d", values="ab"), [StringVariable("s")],
        )  # fmt: skip
        X = np.array([[1e-7, 1, 2e-9], [2e-7, 5, 2e-9], [5e-7, 3, 2e-9]])
        metas = np.array([["x"]] * 3, dtype=object)
        local = Table.from_numpy(domain, X, np.array([0, 1, 1]), metas)
        with local.unlocked():
            local.X[0, 1] = np.inf
        w, (data, row) = self.run_widget(OWCloudCreateInstance, self.upload(local))
        got = self.rows(row).X[0]
        np.testing.assert_allclose(got, [2e-7, 5, 2e-9], rtol=1e-6)
        w.show()
        w.view.grab()
        assert w.findChildren(ContinuousVariableEditor)

    def test_other_inputs(self):
        w, outputs = self.run_widget(OWCloudCreateInstance, self.local)
        assert w.Error.cloud_error.is_shown() and outputs == [None, None]
        for button in w.BUTTONS:
            w.set_values(button.lower())
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert self.outputs(w)[0].ref.n_rows == len(self.local) + 1
        w.filter_edit.setText("kin")
        before = w.current_values()
        w.set_values("mean")
        assert w.proxy_model.rowCount() == 1 and w.current_values()["x"] == before["x"]
        w.send_report()
        self.send_signal(w.Inputs.data, None, widget=w)
        assert self.outputs(w) == [None, None] and w.model.rowCount() == 0


def test_ids_and_weights():
    """The machine may make the tables again, with the same rows."""
    plain = finite_table()
    weights = np.full(len(plain), 2.0)
    data = Table.from_numpy(plain.domain, plain.X, plain.Y, plain.metas, weights)
    created = CreatedInstance({"x": 1.0, "kind": 2.0, "tags": "a"})
    step = WithInstance(created, "created")
    first, again = step(data), step(data)
    np.testing.assert_array_equal(first.ids, again.ids)
    np.testing.assert_array_equal(first.ids[:-1], data.ids)
    assert first.ids[-1] == created(data).ids[0] not in data.ids
    assert CreatedInstance({"x": 2.0})(data).ids[0] != first.ids[-1]
    assert list(first.W[-2:]) == [2, 1] and first.domain == step.domain(data.domain)
    assert len(set(first.domain["Source ID"].values)) == 2
    assert data.metas.shape[1] != first.metas.shape[1]  # the machine's table is as it was
