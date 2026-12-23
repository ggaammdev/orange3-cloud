"""What the tests of the Cloud widgets that change a table with one step share."""

import numpy as np
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from orangecanvas.scheme import readwrite
from test_derive import CloudTableTest

from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload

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


class StepWidgetTest(CloudTableTest):
    """Runs a Cloud widget and Orange's on the same data, and compares them."""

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

    def run_widget(self, cls, data, more=None, **settings):
        """The widget after it got the data (``more``: tables for its other
        inputs, by their attribute names), and its outputs."""
        w = self.create_widget(cls, stored_settings=settings)
        others = [(getattr(w.Inputs, name), table) for name, table in (more or {}).items()]
        self.send_signals([(w.Inputs.data, data), *others], widget=w)
        self.wait_until_finished(w, timeout=60000)
        return w, self.outputs(w)

    def outputs(self, w):
        return [self.get_output(o.name, widget=w) for o in w.get_signals("outputs")]

    def messages(self, w):
        return {"".join(str(m)) for m in (*w.Error.active, *w.Warning.active)}

    def reopened(self, w, data, more=None):
        """The widget of a saved and opened workflow, and its outputs."""
        settings = w.settingsHandler.pack_data(w)
        contexts = settings.pop("context_settings", [])  # Orange's own class
        # Plain values: no security warning.
        settings = readwrite.literal_loads(readwrite.literal_dumps(settings))
        for context in contexts:  # sets, which are in Melt's, are as safe
            values = vars(context).items()
            readwrite.literal_dumps({k: [*v] if isinstance(v, set) else v for k, v in values})
        if contexts:
            settings["context_settings"] = contexts
        return self.run_widget(type(w), data, more, **settings)

    def upload(self, local):
        """The cloud table of a table made here."""
        w, (cloud,) = self.run_widget(OWCloudUpload, local)
        assert not self.messages(w)
        return cloud


class TransformTest(StepWidgetTest):
    """The same for a table with all kinds of columns, uploaded once."""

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
