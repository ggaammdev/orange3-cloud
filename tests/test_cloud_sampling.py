"""Cloud Data Sampler and Cloud Randomize: with "replicable" on they give the
rows and values that Orange's widgets give on the full table, with the same
messages; without it, a step keeps its seed, so that the machine and a workflow
that is opened again give the same rows. Also what their base class does with
local data, without a machine and with nothing to change."""

import numpy as np
from Orange.data import DiscreteVariable, Domain, Table
from Orange.data import filter as data_filter
from Orange.widgets.data.owdatasampler import OWDataSampler
from Orange.widgets.data.owfeatureconstructor import DiscreteDescriptor
from Orange.widgets.data.owrandomize import OWRandomize
from orangecanvas.scheme import readwrite
from test_derive import CloudTableTest

from orangecontrib.cloud.data.remote_table import LOCAL_DATA, resolve
from orangecontrib.cloud.protocol.memory import array_bytes
from orangecontrib.cloud.protocol.recipes.sampling import (
    Sample,
    Sampling,
    SamplingType,
    ShuffledValues,
)
from orangecontrib.cloud.server.ops.derive import fit_memory
from orangecontrib.cloud.widgets.owclouddatasampler import OWCloudDataSampler
from orangecontrib.cloud.widgets.owcloudrandomize import OWCloudRandomize

PROPORTION, SIZE, FOLDS, BOOTSTRAP = range(4)


def above(data, limit):
    """The rows with x2 above ``limit``; how many is unknown for a cloud table."""
    condition = data_filter.FilterContinuous("x2", data_filter.FilterContinuous.Greater, limit)
    return data_filter.Values([condition])(data)


class SamplingTest(CloudTableTest):
    __test__ = False

    def rows(self, data):
        return self.client.table_rows(resolve(data, self.client, self.machine_id), 0, 10_000)

    def assert_same(self, cloud, local):
        got = self.rows(cloud)
        assert got.domain == local.domain == cloud.domain and len(got) == len(local)
        np.testing.assert_array_equal(got.X, local.X)
        np.testing.assert_array_equal(got.Y, local.Y)
        np.testing.assert_array_equal(got.metas.astype(str), local.metas.astype(str))
        assert cloud.ref.n_rows in (None, len(local))

    def run_widget(self, cls, data, **settings):
        """The widget after it got the data, and its outputs."""
        w = self.create_widget(cls, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.wait_until_finished(w, timeout=60000)
        return w, self.outputs(w)

    def outputs(self, w):
        return [self.get_output(o.name, widget=w) for o in w.get_signals("outputs")]

    def messages(self, w):
        return {"".join(str(m)) for m in (*w.Error.active, *w.Warning.active)}

    def reopened(self, w, data):
        """The widget of a saved and opened workflow, and its outputs."""
        settings = readwrite.literal_loads(
            readwrite.literal_dumps(w.settingsHandler.pack_data(w))
        )  # plain values: no security warning
        return self.run_widget(type(w), data, **settings)


class TestCloudDataSampler(SamplingTest):
    __test__ = True

    def rare(self, data):
        """``data`` with a target of which one value is in one row only."""
        data = self.feature_constructor(
            data, DiscreteDescriptor("rare", "a if id == 'row7' else b", ("a", "b"), False)
        )
        *attributes, rare = data.domain.attributes
        return data.transform(Domain(attributes, rare, data.domain.metas))

    def test_same_as_orange(self):
        """Each sampling type, stratified or not, on tables with a known and an
        unknown number of rows."""
        few, inputs = above(self.full, 20), {}
        assert 10 < len(few) < 100
        for name, make in {
            "data": lambda data: data,
            "part": self.select_rows,
            "few": lambda data: above(data, 20),
            "none": lambda data: above(data, 1000),
            "rare": self.rare,
        }.items():
            inputs[name] = make(self.data), make(self.full)
        cases = [
            ("data", {}),
            ("data", {"sampleSizePercentage": 10, "stratify": True}),
            ("data", {"sampleSizePercentage": 100}),
            ("data", {"sampling_type": SIZE, "sampleSizeNumber": 500}),
            ("data", {"sampling_type": SIZE, "sampleSizeNumber": 500, "stratify": True}),
            ("data", {"sampling_type": SIZE, "sampleSizeNumber": 500, "replacement": True}),
            ("data", {"sampling_type": FOLDS}),
            ("data", {"sampling_type": FOLDS, "number_of_folds": 7, "selectedFold": 4}),
            ("data", {"sampling_type": FOLDS, "selectedFold": 10, "stratify": True}),
            ("data", {"sampling_type": BOOTSTRAP}),
            ("part", {"sampleSizePercentage": 33}),
            ("part", {"sampling_type": FOLDS, "number_of_folds": 3, "selectedFold": 3}),
            ("part", {"sampling_type": BOOTSTRAP, "stratify": True}),
            ("few", {"sampling_type": SIZE, "sampleSizeNumber": 5000}),  # Orange takes all
            ("few", {"sampling_type": SIZE, "sampleSizeNumber": 200, "replacement": True}),
            ("few", {"sampling_type": FOLDS, "number_of_folds": 100}),  # too many
            ("none", {}),
            ("rare", {"sampleSizePercentage": 10, "stratify": True}),  # can't be stratified
            ("rare", {"sampling_type": FOLDS, "number_of_folds": 5, "stratify": True}),
        ]
        shown = set()
        for name, settings in cases:
            with self.subTest(data=name, **settings):
                cloud, local = inputs[name]
                w, got = self.run_widget(OWCloudDataSampler, cloud, **settings)
                orange, expected = self.run_widget(OWDataSampler, local, **settings, __version__=2)
                assert self.messages(w) == self.messages(orange)
                shown |= self.messages(w)
                if expected[0] is None:
                    assert got == [None, None]
                    continue
                for table, other in zip(got, expected, strict=True):
                    self.assert_same(table, other)
                assert w.size_spin.maximum() == orange.sampleSizeSpin.maximum()
        assert len(shown) == 4  # too many folds, no data, not stratified, bigger sample

    def test_seeds(self):
        """Without "replicable", each press draws other rows. The seed is in the
        step and in the workflow: the rows stay the same when the machine makes
        the tables again, when new data arrives and when the workflow is opened."""
        w, first = self.run_widget(OWCloudDataSampler, self.data, use_seed=False)
        ids = [self.rows(table).get_column("id") for table in first]
        assert sorted(np.concatenate(ids)) == sorted(self.full.get_column("id"))
        w.commit.now()
        self.wait_until_finished(w)
        second = self.rows(self.outputs(w)[0]).get_column("id")
        assert len(second) == len(ids[0]) and set(second) != set(ids[0])

        self.client.delete_table(resolve(self.outputs(w)[0], self.client, self.machine_id))
        self.send_signal(w.Inputs.data, self.data, widget=w)
        self.wait_until_finished(w)
        _, reopened = self.reopened(w, self.data)
        for table in (self.outputs(w)[0], reopened[0]):
            np.testing.assert_array_equal(self.rows(table).get_column("id"), second)

    def test_controls(self):
        """An option chooses its sampling type; the outputs change with the button."""
        w, outputs = self.run_widget(OWCloudDataSampler, self.data)
        assert w.size_spin.maximum() == self.N_ROWS
        w.controls.replacement.click()
        assert w.sampling_type == SIZE and w.size_spin.maximum() > self.N_ROWS
        w.controls.number_of_folds.setValue(4)
        assert w.sampling_type == FOLDS and w.fold_spin.maximum() == 4
        assert self.outputs(w) == outputs and w.task is None
        w.send_report()
        w.commit.now()
        self.wait_until_finished(w)
        assert [table.ref.n_rows for table in self.outputs(w)] == [2250, 750]


class TestCloudRandomize(SamplingTest):
    __test__ = True

    def test_same_as_orange(self):
        part = self.select_rows(self.data), self.select_rows(self.full)
        for (cloud, local), settings in (
            ((self.data, self.full), {}),
            ((self.data, self.full), {"scope_prop": 100, "shuffle_attrs": True}),
            (part, {"shuffle_class": False, "shuffle_metas": True, "scope_prop": 37}),
            (part, {"shuffle_attrs": True, "shuffle_metas": True, "scope_prop": 1}),
        ):
            with self.subTest(**settings):
                settings["random_seed"] = True
                w, (got,) = self.run_widget(OWCloudRandomize, cloud, **settings)
                _, (expected,) = self.run_widget(OWRandomize, local, **settings)
                assert not self.messages(w)
                self.assert_same(got, expected)
                assert not np.array_equal(self.rows(got).Y, local.Y) or not w.shuffle_class

    def test_seeds(self):
        """A changed option shuffles anew; a workflow that is opened again doesn't."""
        w, (first,) = self.run_widget(OWCloudRandomize, self.data)
        assert sorted(self.rows(first).Y) == sorted(self.full.Y)
        np.testing.assert_array_equal(self.rows(first).X, self.full.X)
        for _ in range(2):
            w.controls.shuffle_metas.click()
        self.wait_until_finished(w)
        (second,) = self.outputs(w)
        assert not np.array_equal(self.rows(first).Y, self.rows(second).Y)
        _, (reopened,) = self.reopened(w, self.data)
        np.testing.assert_array_equal(self.rows(reopened).Y, self.rows(second).Y)

    def test_base_class(self):
        """Nothing to shuffle passes the table through, local data is refused,
        and without a machine the step waits for one."""
        w, (out,) = self.run_widget(OWCloudRandomize, self.data, shuffle_class=False)
        assert out is self.data and w.task is None
        w.send_report()
        w.controls.shuffle_class.click()
        self.wait_until_finished(w)
        assert self.outputs(w)[0].steps
        self.send_signal(w.Inputs.data, self.full, widget=w)
        assert self.outputs(w) == [None] and str(w.Error.cloud_error) == LOCAL_DATA
        self.send_signal(w.Inputs.data, None, widget=w)
        assert self.outputs(w) == [None] and not w.Error.active
        self.session.disconnect(wait=True)
        self.process_events()
        self.send_signal(w.Inputs.data, self.data, widget=w)
        assert self.outputs(w) == [None] and w.Error.not_connected.is_shown()
        self.session.reattach(wait=True)
        self.process_events(until=lambda: self.outputs(w) != [None], timeout=30000)
        assert not w.Error.active


def test_too_few_to_stratify():
    """What the machine says when a sample can't be stratified: scikit-learn's
    message, as in Orange. Classes that aren't in the data count too."""
    y = DiscreteVariable("y", values=("a", "b", "c"))
    data = Table.from_numpy(Domain([], y), np.empty((9, 0)), np.array([0.0] * 8 + [1.0]))
    sampling = Sampling(SamplingType.SIZE, size=1, stratified=True)
    step = Sample(sampling)
    assert len(step(data)) == 1 and "least populated" in step.messages[0]
    assert len(step(data[:8])) == 3 and not step.messages


def test_memory_check():
    """The machine makes room for the rows of an output, not for a whole table."""
    data = Table("housing")
    sampling = Sampling(SamplingType.PROPORTION, percentage=10)
    sample, remaining = Sample(sampling), Sample(sampling, remaining=True)
    needed = [fit_memory(data, step) for step in (sample, remaining, ShuffledValues(1, 80))]
    assert needed[0] < array_bytes(data) / 2 < needed[1] and needed[2] < needed[1]
