"""What the tests of the Cloud widgets that change a table with one step share."""

import numpy as np
from orangecanvas.scheme import readwrite
from test_derive import CloudTableTest

from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload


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
        readwrite.literal_dumps([vars(context) for context in contexts])
        if contexts:
            settings["context_settings"] = contexts
        return self.run_widget(type(w), data, more, **settings)

    def upload(self, local):
        """The cloud table of a table made here."""
        w, (cloud,) = self.run_widget(OWCloudUpload, local)
        assert not self.messages(w)
        return cloud
