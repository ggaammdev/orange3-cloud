"""Cloud Upload and Cloud Download: a table goes to the machine and comes back
exactly as it was, whatever its columns and values, and its columns and models
still match; the same table isn't sent again, also after the workflow is opened
again; large ones wait or ask first; and what Cloud Upload refuses."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from Orange.classification import LogisticRegressionLearner
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.preprocess import Discretize, Normalize
from Orange.widgets.data.owcreateinstance import OWCreateInstance
from Orange.widgets.data.owfeatureconstructor import (
    ContinuousDescriptor,
    construct_variables,
)
from test_derive import CloudTableTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.data.local_table import prepare
from orangecontrib.cloud.data.remote_table import LOCAL_DATA, RemoteTable, is_cloud_table
from orangecontrib.cloud.gui import downloads
from orangecontrib.cloud.protocol.pickles import Unavailable, dumps, loads
from orangecontrib.cloud.widgets import owcloudupload
from orangecontrib.cloud.widgets.owclouddownload import OWCloudDownload
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudtranspose import OWCloudTranspose
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload


def everything(n=40):
    """A table with every kind of column and value."""
    rng = np.random.default_rng(0)
    height = ContinuousVariable("height", number_of_decimals=2)
    height.attributes = {"unit": "m", "note": 'a "b"\nc'}
    size = DiscreteVariable("size", values=("small", "large", 'in, "between"', "unused"))
    size.colors = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=np.uint8)
    when = TimeVariable("when", have_date=True, have_time=True)
    day, clock = TimeVariable("day", have_date=True), TimeVariable("clock", have_time=True)
    text, free = StringVariable("text"), StringVariable("free text")
    amount, kind = ContinuousVariable("amount"), DiscreteVariable("kind", values=("b", "a"))
    target, other = DiscreteVariable("target", values=("no", "yes")), ContinuousVariable("other")
    domain = Domain([height, size, when, day], [target, other], [text, clock, amount, kind, free])
    X = np.column_stack(
        [
            rng.normal(size=n),
            rng.integers(0, 3, n),
            rng.uniform(-1e9, 2e9, n),
            86400.0 * np.arange(n),
        ]
    )
    X[0, 0], X[1, 0], X[2], X[3, 0] = np.inf, -np.inf, np.nan, 0.1 + 0.2
    Y = np.column_stack([rng.integers(0, 2, n), rng.normal(size=n)]).astype(float)
    Y[4] = np.nan
    metas = np.empty((n, 5), dtype=object)
    texts = ["", None, np.nan, 'say "hi", all\r\nof you\t', "?", "naïve 数据 🙂", " x ", "nan"]
    metas[:, 0] = [texts[i % len(texts)] for i in range(n)]
    metas[:, 1], metas[:, 2] = rng.uniform(0, 86400, n), rng.normal(size=n)
    metas[:, 3] = rng.integers(0, 2, n).astype(float)
    metas[:, 4] = [f"row {i}" for i in range(n)]
    metas[5, 1:4] = np.nan
    table = Table.from_numpy(domain, np.nan_to_num(X, nan=0), Y, metas, W=rng.uniform(size=n))
    with table.unlocked():
        table.X[:] = X  # from_numpy replaces infinity
    table.name, table.attributes = "every thing", {"source": "here", "Name": [1, "two"]}
    return table


def with_formulas(table):
    """``table`` with columns that Orange computed from others."""
    normalized, binned = Normalize()(table), Discretize()(table)
    new = construct_variables([ContinuousDescriptor("sum", "height + amount", 3)], table)
    domain = table.domain
    computed = [normalized.domain["height"].renamed("z"), binned.domain["height"].renamed("bin")]
    return table.transform(
        Domain([*domain.attributes, *computed, *new], domain.class_vars, domain.metas)
    )


def sparse(kind):
    """A table with a sparse matrix, as Orange's add-on for text makes."""
    words = [ContinuousVariable(f"word {i}", sparse=True) for i in range(20)]
    X = sp.random(60, 20, 0.1, kind, random_state=1)
    domain = Domain(words, DiscreteVariable("spam", values=("no", "yes")))
    table = Table.from_numpy(domain, X, np.arange(60) % 2.0)
    table.name = f"sparse {kind}"
    return table


def look(var):
    """All that Orange keeps about a column, besides its formula."""
    known = {k: v for k, v in vars(var).items() if k not in ("_compute_value", "source_variable")}
    known.pop("unknown_str", None)
    known["_colors"] = np.asarray(known.get("_colors")).tolist()
    return type(var), {k: repr(v) for k, v in known.items()}


def assert_identical(got, expected):
    """Two tables with the same columns, values, weights, name and attributes."""
    assert type(got) is Table
    assert (got.name, got.attributes) == (expected.name, expected.attributes)
    for part in ("attributes", "class_vars", "metas"):
        columns = getattr(got.domain, part), getattr(expected.domain, part)
        assert columns[0] == columns[1]  # as Orange matches them
        assert [look(var) for var in columns[0]] == [look(var) for var in columns[1]]
    for name in ("X", "Y", "W"):
        a, b = getattr(got, name), getattr(expected, name)
        assert sp.issparse(a) == sp.issparse(b) and a.shape == b.shape
        assert a.dtype == b.dtype
        if sp.issparse(a):
            assert a.format == b.format
            a, b = a.toarray(), b.toarray()
        np.testing.assert_array_equal(a, b)
    a, b = got.metas, expected.metas
    if sp.issparse(b):
        a, b = a.toarray(), b.toarray()
    assert a.shape == b.shape and a.dtype == b.dtype
    assert list(map(repr, a.ravel().tolist())) == list(map(repr, b.ravel().tolist()))


class TestCloudUploadDownload(CloudTableTest):
    __test__ = True
    N_ROWS = 300

    def upload(self, data, widget=None, wait=True, **settings):
        """The widget after it got ``data``, and its output."""
        w = widget or self.create_widget(OWCloudUpload, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        if wait:
            self.wait_until_finished(w, timeout=60000)
        return w, self.get_output(w.Outputs.data, widget=w)

    def download(self, data, widget=None, **settings):
        w = widget or self.create_widget(OWCloudDownload, stored_settings=settings)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.wait_until_finished(w, timeout=60000)
        return w, self.get_output(w.Outputs.data, widget=w)

    def test_round_trip(self):
        for local in (
            everything(),
            with_formulas(everything()),
            sparse("csr"),
            sparse("csc"),
            Table("iris"),
            Table("heart_disease"),
        ):
            with self.subTest(table=local.name, columns=len(local.domain)):
                w, cloud = self.upload(local)
                assert is_cloud_table(cloud), [str(m) for m in w.Error.active]
                assert not w.Warning.active, [str(m) for m in w.Warning.active]
                assert (cloud.ref.name, cloud.ref.n_rows) == (local.name, len(local))
                on_machine = self.client.table_domain(cloud.ref.table_id)
                assert on_machine == local.domain == cloud.domain
                _, back = self.download(cloud)
                assert_identical(back, local)
        assert not list((Path(os.environ["ORANGE3_CLOUD_STATE_DIR"]) / "table-files").iterdir())

    def test_transposed_table_turns_back(self):
        """Orange's Transpose keeps the old columns in the table's ``attributes``, with
        which Cloud Transpose turns it back on the machine."""
        heart = Table("heart_disease")[:20]
        transposed = Table.transpose(heart)
        transposed.attributes["old_domain"] = heart.domain
        transposed.attributes["here only"] = lambda: None  # can't be sent
        w, cloud = self.upload(transposed)
        assert is_cloud_table(cloud), [str(m) for m in w.Error.active]
        t = self.create_widget(OWCloudTranspose)
        self.send_signal(t.Inputs.data, cloud, widget=t)
        self.wait_until_finished(t, timeout=60000)
        _, back = self.download(self.get_output(t.Outputs.data, widget=t))
        assert back.domain.attributes == heart.domain.attributes
        assert back.domain.class_vars == heart.domain.class_vars
        np.testing.assert_array_equal(back.X, heart.X)
        np.testing.assert_array_equal(back.Y, heart.Y)
        # Another note is another table.
        first = prepare(heart).key
        heart.attributes = {"old_domain": Table("iris").domain}
        assert prepare(heart).key not in (first, prepare(Table("iris")).key)

    def test_label_with_a_class_that_needs_qt(self):
        """Orange's Create Instance marks its column with its own class. The machine,
        which has no Qt, keeps a stand-in for it, and gives the class back."""
        w = self.create_widget(OWCreateInstance)
        self.send_signal(w.Inputs.data, Table("heart_disease"), widget=w)
        local = self.get_output(w.Outputs.data, widget=w)
        _, back = self.download(self.upload(local)[1])
        label = {"__source_widget": OWCreateInstance}
        for table in (local, back):
            assert table.domain.metas[-1].attributes == label
        np.testing.assert_array_equal(back.metas.astype(float), local.metas)

        sent = dumps(label)
        with patch.dict(sys.modules, {OWCreateInstance.__module__: None}):  # as without Qt
            on_machine = loads(sent)
            sent_back = dumps(on_machine)
        assert issubclass(on_machine["__source_widget"], Unavailable)
        assert loads(sent_back) == label

    def test_models_work_on_both(self):
        """A model trained on the cloud table recognizes the local table's
        columns, computed ones too, and the other way round."""
        table = with_formulas(everything())
        domain = Domain(table.domain.attributes, table.domain.class_vars[0], table.domain.metas)
        local = table.transform(domain)[5:]
        _, cloud = self.upload(local)
        w = self.create_widget(OWCloudLearner)
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.send_signal(w.Inputs.learner, LogisticRegressionLearner(), widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert w.download()
        self.wait_until_finished(w, timeout=60000)
        from_cloud = self.get_output(w.Outputs.local_model, widget=w)
        here = LogisticRegressionLearner()(local)
        expected = here(local, here.Probs)
        assert len(np.unique(expected.round(6), axis=0)) > 10  # not all columns are missing
        np.testing.assert_allclose(from_cloud(local, here.Probs), expected, atol=1e-3)
        _, back = self.download(cloud)
        np.testing.assert_allclose(here(back, here.Probs), expected)

    def test_formula_that_cannot_be_sent(self):
        class OnlyHere:  # a local class can't be pickled
            def __call__(self, data):
                return data.X[:, 0]

        iris = Table("iris")
        new = ContinuousVariable("new", compute_value=OnlyHere())
        local = iris.transform(Domain([*iris.domain.attributes, new], iris.domain.class_vars))
        w, cloud = self.upload(local)
        assert "'new'" in str(w.Warning.without_formula)
        *same, changed = cloud.domain.attributes
        assert same == list(iris.domain.attributes)
        assert changed != new and changed.compute_value is None
        _, back = self.download(cloud)
        np.testing.assert_array_equal(back.X, local.X)

    def test_uploads_the_same_table_once(self):
        load = CloudClient.load_table_file
        with patch.object(CloudClient, "load_table_file", autospec=True, side_effect=load) as sent:
            w, cloud = self.upload(everything(41))
            assert sent.call_count == 1
            settings = w.settingsHandler.pack_data(w)
            again = everything(41)
            again.name = "another name"
            _, other = self.upload(again)  # another widget, made again
            assert other.ref.table_id == cloud.ref.table_id and other.name.startswith("another")
            # The workflow is opened again: also with automatic uploads off.
            _, reopened = self.upload(everything(41), **{**settings, "auto_upload": False})
            assert reopened.ref.table_id == cloud.ref.table_id
            assert sent.call_count == 1
            # Another value is another table. It replaces the widget's last one,
            # which stays on the machine while other widgets have it.
            changed = everything(41)
            with changed.unlocked():
                changed.X[7, 0] += 1
            _, new = self.upload(changed, w)
            assert sent.call_count == 2 and new.ref.table_id != cloud.ref.table_id
            self.client.table_info(cloud.ref.table_id)
            _, iris = self.upload(Table("iris"), w)
            assert new.ref.table_id not in [info.id for info in self.client.list_tables()]
            assert iris.ref.table_id in [info.id for info in self.client.list_tables()]

    def test_large_tables_wait_for_the_button(self):
        patcher = patch.object(owcloudupload, "AUTOMATIC_BYTES", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)
        local = everything(50)
        w, cloud = self.upload(local)
        assert cloud is None and w.Information.not_uploaded.is_shown()
        assert "50 rows and 11 columns" in w.info_label.text()
        w.upload_button.click()
        assert w.upload_button.text() == "Cancel"
        w.upload_button.click()  # cancelled
        self.wait_until_finished(w)
        assert self.get_output(w.Outputs.data, widget=w) is None
        w.upload_button.click()
        self.wait_until_finished(w, timeout=60000)
        cloud = self.get_output(w.Outputs.data, widget=w)
        assert cloud.ref.n_rows == 50 and not w.Information.not_uploaded.is_shown()
        # On another machine, the widget's own table is uploaded without a click.
        self.client.delete_table(cloud.ref.table_id)
        _, again = self.upload(everything(50), **w.settingsHandler.pack_data(w))
        assert again.ref.table_id != cloud.ref.table_id
        # Too big for the machine.
        with patch.object(OWCloudUpload, "machine_memory", return_value=10_000):
            w, cloud = self.upload(everything(60))
            assert cloud is None and "This table probably needs" in str(w.Warning.too_big)
            assert w.upload_button.text() == "Upload anyway"

    def test_refuses_what_is_not_local_data(self):
        w, _ = self.upload(self.data)
        assert w.Error.cloud_table.is_shown()
        sample = Table.from_table_rows(self.data, [0])
        sample.name = "sample"
        for placeholder in (self.data[:1], sample):
            w, cloud = self.upload(placeholder, w)
            assert cloud is None and w.Error.placeholder.is_shown()
        w, _ = self.upload(Table("iris")[:0], w)
        assert w.Error.no_rows.is_shown() and not w.Error.placeholder.is_shown()
        assert "Cloud Upload" in LOCAL_DATA

    def test_download_asks_and_downloads_once(self):
        fetched = []
        real = CloudClient.download_file

        def download_file(client, download_id, file, on_progress=None):
            fetched.append(download_id)
            return real(client, download_id, file, on_progress)

        patcher = patch.object(CloudClient, "download_file", download_file)
        patcher.start()
        self.addCleanup(patcher.stop)

        w, back = self.download(self.data)
        assert type(back) is Table and back.name == "data" and back.domain == self.data.domain
        for name in ("X", "Y"):
            np.testing.assert_array_equal(getattr(back, name), getattr(self.full, name))
        assert "300 rows and" in w.info_label.text()
        # The same input again, also made anew, isn't downloaded again.
        same = RemoteTable.open(self.client, self.table_id, self.machine_id)
        assert self.download(same, w)[1] is back and len(fetched) == 1
        assert w.download_button.text() == "Download again"
        w.download_button.click()
        self.wait_until_finished(w, timeout=60000)
        assert len(fetched) == 2
        # Steps are replayed on the machine.
        fewer = self.select_columns(self.data)
        _, back = self.download(fewer, w)
        assert back.domain == fewer.domain and len(back) == self.N_ROWS and len(fetched) == 3

        # Over the limit, which depends on this computer's memory, it asks.
        asked, answers = [], [False, True]
        w.confirm_download = lambda info: asked.append(info.n_rows) or answers.pop(0)
        with patch.object(downloads, "computer_memory", return_value=8 * 1000):
            assert downloads.large_table_bytes() == 1000
            _, back = self.download(self.data, w)
            assert back is None and w.Information.not_downloaded.is_shown() and not asked
            assert "300 rows and" in w.info_label.text()
            w.download_button.click()
            assert asked == [300] and w.task is None and len(fetched) == 3
            w.download_button.click()
            self.wait_until_finished(w, timeout=60000)
        assert asked == [300, 300] and len(fetched) == 4
        assert len(self.get_output(w.Outputs.data, widget=w)) == 300

        _, back = self.download(Table("iris"), w)
        assert back is None and w.Error.local_data.is_shown()


def test_key_is_the_same_in_another_orange():
    """The machine's name of a table doesn't depend on Python's random hashes."""
    code = "import test_cloud_upload_download as t; print(t.key())"
    env = {**os.environ, "PYTHONHASHSEED": "7", "QT_QPA_PLATFORM": "offscreen"}
    folder = Path(__file__).parent
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=folder, env=env, capture_output=True, text=True
    )
    assert out.stdout.strip() == key(), out.stderr


def key():
    return prepare(with_formulas(everything())).key
