"""Cloud Predictions: the ``predict`` operation, and the widget against the
machine's server (with its job system) running in-process over HTTPS:
predictions kept on the machine as a new cloud table that Cloud Data Table
shows, with the same predictions and scores as Orange's own Predictions
widget. Models on this computer go to the machine first.

``TestCloudPredictionsMillion`` predicts 1M rows:
``pytest -m slow tests/test_cloud_predictions.py``.
"""

import copy
import pickle
import shutil
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from conftest import SPEC, https_server
from Orange.base import Model
from Orange.classification import LogisticRegressionLearner, TreeLearner
from Orange.classification.rules import CN2Learner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.modelling.column import ColumnLearner
from Orange.preprocess import ProjectPCA
from Orange.regression import LinearRegressionLearner
from Orange.widgets.evaluate.owpredictions import OWPredictions
from Orange.widgets.evaluate.utils import SelectableColumnsHeader
from Orange.widgets.tests import base  # not WidgetTest itself: pytest would collect it
from orangecanvas.registry import WidgetDescription
from orangecanvas.scheme import Scheme, SchemeNode
from test_cloud_file import write_csv
from test_widget_base import TOKEN, SharedMachineProvider

from orangecontrib.cloud.client.session import CloudSession, HandleStore
from orangecontrib.cloud.data import local_model
from orangecontrib.cloud.data.cloud_model import CloudModel
from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.protocol.pickles import dumps, load, loads
from orangecontrib.cloud.protocol.tables import ColumnSpec
from orangecontrib.cloud.server import forked
from orangecontrib.cloud.server.app import ServerConfig, create_machine_app
from orangecontrib.cloud.server.ops import model_files, predict
from orangecontrib.cloud.server.ops.parts import RecipeParts
from orangecontrib.cloud.server.worker import (
    JobCancelled,
    JobContext,
    OperationError,
    WorkerStore,
)
from orangecontrib.cloud.widgets import local_models
from orangecontrib.cloud.widgets.owclouddatatable import OWCloudDataTable
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudpredictions import OWCloudPredictions


def test_predict_operation_in_blocks(monkeypatch):
    """Predicting block by block gives the predictions of one call on all
    rows; a model for another target fails alone."""
    monkeypatch.setattr(predict, "BLOCK_BYTES", 1)  # blocks of 1000 rows
    data = Table("housing")
    data = Table.concatenate([data] * 5)  # 2,530 rows: 3 blocks
    store = WorkerStore()
    store.tables["t-1"] = data
    store.objects["o-1"] = model = LinearRegressionLearner()(data)
    store.objects["o-2"] = LogisticRegressionLearner()(Table("iris"))
    ctx = JobContext("j-1", "predict", {"data": "t-1", "models": ["o-1", "o-2"]}, {}, {}, store)
    values = predict.predict_operation(ctx)
    assert values["rows"] == len(data)
    assert values["models"][0]["failed"] is None and values["models"][0]["scored"]
    assert values["models"][1]["failed"] and not values["models"][1]["scored"]
    table = store.tables[ctx.tables["table"].id]
    assert [v.name for v in table.domain.metas] == ["linear regression"]
    np.testing.assert_allclose(table.get_column("linear regression"), model(data))
    assert np.shares_memory(table.X, data.X)  # the attributes aren't copied
    ids = [s["id"] for s in values["scorers"]]
    rmse = values["scores"][""][0][ids.index("RMSE")]
    assert rmse == pytest.approx(np.sqrt(np.mean((model(data) - data.Y) ** 2)))
    assert values["scores"][""][1] is None


def predicted_by(model, data):
    """The ``predict`` operation's values for one model, and its table."""
    store = WorkerStore()
    store.tables["t-1"], store.objects["o-1"] = data, model
    ctx = JobContext("j-1", "predict", {"data": "t-1", "models": ["o-1"]}, {}, {}, store)
    values = predict.predict_operation(ctx)
    table = store.tables[ctx.tables["table"].id] if ctx.tables else None
    return values["models"][0], table


def test_missing_columns_and_values(monkeypatch):
    """Columns that the data hasn't count as missing, as in Orange, and are named. A part of
    the rows without any value doesn't make the model fail; all rows without one do."""
    monkeypatch.setattr(predict, "BLOCK_BYTES", 1)  # blocks of 1000 rows
    data = Table("housing")
    data = Table.concatenate([data] * 3)
    model = LinearRegressionLearner()(data)
    others = data.transform(Domain(data.domain.attributes[2:], data.domain.class_var)).copy()
    with others.unlocked():
        others.X[:1000] = np.nan  # the first block
    found, table = predicted_by(model, others)
    assert found["failed"] is None and found["missing_columns"] == ["CRIM", "ZN"]
    np.testing.assert_allclose(table.get_column("linear regression"), model(others))
    with others.unlocked():
        others.X[:] = np.nan
        others.X[0, 0] = 1  # Orange looks at the values only if there are any
    model = LinearRegressionLearner()(data[:, ["CRIM", "ZN", "MEDV"]])
    found, table = predicted_by(model, others)
    assert predict.NO_VALUES in found["failed"] and table is None


def test_model_without_values_in_a_block(monkeypatch):
    """Orange's models refuse rows that have values, but none in the model's columns: one with a
    column of the data as probabilities too, also if the data has only this column."""
    monkeypatch.setattr(predict, "BLOCK_BYTES", 1)  # blocks of 1000 rows
    p = np.random.default_rng(0).random(1500)
    y = (p > 0.4).astype(float)
    p[:1000] = np.nan
    target, column = DiscreteVariable("y", values=("no", "yes")), ContinuousVariable("p")
    data = Table.from_numpy(
        Domain([ContinuousVariable("x"), column], target), np.column_stack([y, p]), y
    )
    alone = data.transform(Domain([], target, [column]))
    trained = LogisticRegressionLearner()(data[1000:, ["p", "y"]])
    for model, table in (
        (trained, data),
        (ColumnLearner(target, column)(data), data),
        (ColumnLearner(target, column)(alone), alone),
    ):
        found, predicted = predicted_by(model, table)
        assert found["failed"] is None, found
        probabilities = predicted.get_column(f"{model.name} (yes)").astype(float)
        assert len(probabilities) == 1500
        np.testing.assert_allclose(probabilities[1000:], model(table[1000:], Model.Probs)[:, 1])
        assert len(np.unique(probabilities[:1000])) == 1  # all missing, or the model's average
    # Such a model needs no other column of the data that it comes from.
    model = ColumnLearner(target, column)(data)
    assert predicted_by(model, alone)[0]["missing_columns"] == []
    assert predicted_by(model, data[:, ["x", "y"]])[0]["missing_columns"] == ["p"]


@pytest.fixture(scope="module")
def heart():
    """Rows with missing values, and a target that isn't easy to predict."""
    return Table("heart_disease")


def test_columns_that_formulas_read(heart):
    """A column that can't be computed counts as missing, also if its formula takes missing
    values as something else, as that of principal components does. The model fails if the data
    has nothing for it, and else the columns are named."""
    table = ProjectPCA(n_components=2)(heart)
    model = LogisticRegressionLearner()(table)
    # Copies of these columns: Orange predicts the same for all rows.
    found, predicted = predicted_by(loads(dumps(model)), table)
    assert predict.NO_VALUES in found["failed"] and predicted is None
    assert found["missing_columns"] == ["PC1", "PC2"]
    assert predicted_by(model, table[:, ["PC2", "diameter narrowing"]])[0]["missing_columns"] == [
        "PC1"
    ]
    fewer = heart.transform(Domain(heart.domain.attributes[2:], heart.domain.class_var))
    found, _ = predicted_by(model, fewer)
    assert found["failed"] is None and found["missing_columns"] == ["age", "gender"]
    assert predicted_by(model, heart)[0]["missing_columns"] == []


def test_predictions_need_room(heart, monkeypatch):
    """The predictions of many models with many classes can be larger than the data."""
    model = LogisticRegressionLearner()(heart)
    store = WorkerStore()
    store.tables["t-1"], store.objects["o-1"] = heart, model
    inputs = {"data": "t-1", "models": ["o-1"] * 3}
    needed = predict._needed_bytes(heart, [predict._Prediction(model, "m")] * 3)
    assert needed > 3 * 3 * 8 * len(heart)
    monkeypatch.setattr("orangecontrib.cloud.server.room.memory_budget", lambda: needed - 1)
    with pytest.raises(OperationError, match="303 rows with 3 models needs .* Use fewer models"):
        predict.predict_operation(JobContext("j-1", "predict", inputs, {}, {}, store))
    assert not store.objects.keys() - {"o-1"} and list(store.tables) == ["t-1"]


class SlowModel(Model):
    """A model that takes no notice of a cancelled job, like scikit-learn's."""

    def predict(self, X):
        self.started.touch()
        time.sleep(120)
        return np.zeros(len(X))


@pytest.mark.skipif(not forked.available(), reason="threads can't be stopped")
def test_stop_ends_predicting(tmp_path, monkeypatch):
    monkeypatch.setattr(RecipeParts, "available", staticmethod(forked.available))
    data = Table("housing")
    model = SlowModel(data.domain)
    model.started, model.name = tmp_path / "started", "slow"
    store = WorkerStore()
    store.tables["t-1"], store.objects["o-1"] = data, model
    ctx = JobContext("j-1", "predict", {"data": "t-1", "models": ["o-1"]}, {}, {}, store)
    ctx.progress = lambda *_: model.started.exists() and store.cancelled.add("j-1")
    started = time.monotonic()
    with pytest.raises(JobCancelled):
        predict.predict_operation(ctx)
    assert time.monotonic() - started < 60


def test_local_model_goes_without_training_data():
    """A model from Orange's widgets has its training data, which stays here. The model that
    arrives predicts the same, has the same name each time it is opened, and the user's isn't
    changed."""
    data = Table("titanic")
    for learner in (TreeLearner(), CN2Learner()):
        model = learner(data)
        model.instances = data
        saved = pickle.dumps(model)
        ready, again = (local_model.prepare(pickle.loads(saved)) for _ in range(2))
        assert ready.key == again.key and len(saved) > ready.size_bytes
        assert ready.size_bytes < len(dumps(model)) / 5
        with ready.file(lambda: None) as file:
            arrived = load(file)
        np.testing.assert_array_equal(arrived(data, Model.Probs), model(data, Model.Probs))
        assert arrived.instances is None and model.instances is data


def test_machine_refuses_what_it_cannot_read(tmp_path):
    """The message says why."""
    cases = {
        b"cno_such_package\nModel\n.": "hasn't something that the model needs: No module named",
        b"not a pickle": "can't read the model 'm'",
        dumps([1]): "isn't an Orange model",
    }
    for content, message in cases.items():
        path = tmp_path / "model.pickle"
        path.write_bytes(content)
        params = {"path": str(path), "name": "m", "content_key": "k"}
        with pytest.raises(OperationError, match=message):
            ctx = JobContext("j-1", "load_model", {}, params, {}, WorkerStore())
            model_files.load_model_operation(ctx)


def test_no_room_for_a_model(tmp_path, monkeypatch):
    """A model takes more memory while it is read than its file."""
    path = tmp_path / "model.pickle"
    path.write_bytes(b"x" * 1000)
    monkeypatch.setattr(model_files, "make_room", lambda ctx, needed: 2000)
    ctx = JobContext("j-1", "load_model", {}, {"path": str(path), "name": "m"}, {}, WorkerStore())
    with pytest.raises(OperationError, match="'m' needs about .* Choose a larger machine size"):
        model_files.load_model_operation(ctx)


def test_link_from_cloud_learner():
    """Cloud Learner has two outputs that fit. Orange Canvas chooses the model on the machine."""
    learner, predictions = (
        SchemeNode(WidgetDescription(**widget.get_widget_description()))
        for widget in (OWCloudLearner, OWCloudPredictions)
    )
    links = Scheme().propose_links(learner, predictions)
    weights = {source.name: weight for source, _, weight in links}
    assert weights["Model"] > weights["Model (local)"]


class TestCloudPredictions(base.WidgetTest):
    N_ROWS = 2_000

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.folder = folder = Path(tempfile.mkdtemp())
        cls.tear_down_stack.callback(shutil.rmtree, folder, ignore_errors=True)
        config = ServerConfig(
            token=TOKEN, machine="test-machine", data_dir=folder / "machine", worker_threads=2
        )
        url, cert, _ = cls.tear_down_stack.enter_context(
            https_server(create_machine_app(config), folder)
        )
        cls.provider = SharedMachineProvider(url, cert)
        cls.csv = folder / "data.csv"
        write_csv(cls.csv, cls.N_ROWS)

    def setUp(self):
        super().setUp()
        self.state = Path(tempfile.mkdtemp())
        self.session = CloudSession(self.provider, store=HandleStore(self.state / "m.json"))
        self._previous, CloudSession._instance = CloudSession._instance, self.session
        self.session.start_machine(spec=SPEC, wait=True)
        self.process_events()
        client = self.session.client
        if not hasattr(type(self), "table_id"):  # load once per class
            job = client.create_table(
                upload_id=client.upload(self.csv).id,
                name="data",
                columns=[ColumnSpec(name="label", role="target")],
            )
            type(self).table_id = client.wait_for_job(job, timeout=300).tables["table"].id
        self.machine_id = self.session.handle.machine_id
        self.data = RemoteTable.open(client, self.table_id, self.machine_id)

    def tearDown(self):
        super().tearDown()
        self.session.disconnect(forget=True, wait=True)
        self.session.shutdown()
        CloudSession._instance = self._previous
        shutil.rmtree(self.state, ignore_errors=True)

    def fit(self, learner) -> CloudModel:
        """Train on the machine, as Cloud Learner does."""
        client = self.session.client
        job = client.submit_job(
            JobKind.FIT, inputs={"data": self.table_id}, objects={"learner": learner}
        )
        result = client.wait_for_job(job, timeout=600)
        info = result.objects["model"]
        return CloudModel(
            object_id=info.id,
            name=learner.name,
            domain=self.data.domain,
            learner_name=type(learner).__name__,
            model_type=info.type,
            table_id=self.table_id,
            n_rows=self.N_ROWS,
            machine_id=self.machine_id,
            size_bytes=info.size_bytes,
        )

    def predict(self, models, timeout=300000):
        w = self.create_widget(OWCloudPredictions)
        self.send_signal(w.Inputs.data, self.data, widget=w)
        for i, model in enumerate(models):
            self.send_signal(w.Inputs.predictors, model, i, widget=w)
        self.wait_until_finished(w, timeout=timeout)
        assert not w.Error.active, [str(m) for m in w.Error.active]
        assert w.predicted is not None
        return w

    def models(self):
        return [self.fit(LogisticRegressionLearner()), self.fit(TreeLearner(max_depth=5))]

    def test_predictions(self):
        models = self.models()
        w = self.predict(models)
        out = self.get_output(w.Outputs.predictions, widget=w)
        # A new cloud table with all rows, on the machine.
        assert is_cloud_table(out) and out.ref.n_rows == self.N_ROWS
        assert out.ref.table_id != self.table_id and out.ref.machine_id == self.machine_id
        metas = [v.name for v in out.domain.metas]
        assert metas == [
            "id",
            "logistic regression",
            "logistic regression (no)",
            "logistic regression (yes)",
            "tree",
            "tree (no)",
            "tree (yes)",
        ]
        assert f"Predicted {self.N_ROWS:,} rows with 2 models" in w.info_label.text()
        assert f"Scores on {self.N_ROWS:,} rows" in w.info_label.text()
        assert w.cloud_status.startswith("Computed with Orange")
        # Scores on all rows.
        model = w.score_table.model
        assert model.rowCount() == 2
        header = [model.horizontalHeaderItem(c).text() for c in range(model.columnCount())]
        assert {"CA", "AUC", "F1", "Prec", "Recall"} <= set(header)
        scores = w.scores()
        assert set(scores) == {"logistic regression", "tree"}
        assert all(0 <= s["CA"] <= 1 for s in scores.values())
        assert set(w.scores("yes")) == set(scores)

        # Cloud Data Table shows the predictions.
        table = self.create_widget(OWCloudDataTable)
        self.send_signal(table.Inputs.data, out, widget=table)
        self.wait_until_finished(table, timeout=60000)
        assert not table.Error.active
        assert table.n_rows == self.N_ROWS
        assert f"{self.N_ROWS:,} rows, 11 columns" in table.info_label.text()
        page = table.model.page
        np.testing.assert_allclose(
            page.get_column("tree (no)") + page.get_column("tree (yes)"), 1.0
        )

        # Replaced predictions are deleted on the machine at the next run.
        self.send_signal(w.Inputs.predictors, models[0], 1, widget=w)
        self.wait_until_finished(w, timeout=120000)
        listed = {t.id for t in self.session.client.list_tables()}
        assert out.ref.table_id not in listed

    def test_same_as_orange_predictions(self):
        """The predictions and scores equal those of Orange's Predictions
        widget on the same rows with the downloaded models."""
        if self.N_ROWS > 100_000:
            self.skipTest("compared on the small table")
        models = self.models()
        w = self.predict(models)
        client = self.session.client
        out = self.get_output(w.Outputs.predictions, widget=w)
        cloud = client.table_rows(out.ref.table_id, 0, self.N_ROWS)
        local = client.table_rows(self.table_id, 0, self.N_ROWS)
        local_models = [m.download(client, self.machine_id) for m in models]
        assert all(isinstance(m, Model) for m in local_models)

        ow = self.create_widget(OWPredictions)
        self.send_signal(ow.Inputs.data, local, widget=ow)
        for i, m in enumerate(local_models):
            self.send_signal(ow.Inputs.predictors, m, i, widget=ow)
        orange = self.get_output(ow.Outputs.selected_predictions, widget=ow)
        shared = [v.name for v in orange.domain.metas if v.name in cloud.domain]
        assert "tree" in shared and "logistic regression (yes)" in shared
        for name in shared:
            if name == "id":
                assert list(cloud.get_column(name)) == list(orange.get_column(name))
            else:
                np.testing.assert_allclose(cloud.get_column(name), orange.get_column(name))
        # Orange's scores table shows three decimals.
        omodel = ow.score_table.model
        role = SelectableColumnsHeader.ShownHintRole
        header = [omodel.horizontalHeaderItem(c).data(role) for c in range(omodel.columnCount())]
        compared = 0
        for row, m in enumerate(models):
            ours = w.scores()[m.name]
            for col, scorer_id in enumerate(header):
                if scorer_id in ours and ours[scorer_id] is not None:
                    assert omodel.item(row, col).text() == f"{ours[scorer_id]:.3f}", scorer_id
                    compared += 1
        assert compared >= 2 * 5  # CA, AUC, F1, Prec, Recall at least

    def orange_model(self, learner) -> Model:
        """A model that Orange trained on this computer, saved it and opened it again."""
        rows = self.session.client.table_rows(self.table_id, 0, 1000)
        model = learner(rows)
        model.instances = rows  # as Orange's learner widgets do
        return pickle.loads(pickle.dumps(model))

    def test_models_on_this_computer(self):
        """Orange's own models predict all rows on the machine, next to cloud models. The
        same one is sent once, and again after the machine lost it."""
        client = self.session.client
        tree = self.orange_model(TreeLearner(max_depth=5))
        w = self.predict([tree, self.fit(LogisticRegressionLearner())])
        out = self.get_output(w.Outputs.predictions, widget=w)
        assert out.ref.n_rows == self.N_ROWS
        cloud = client.table_rows(out.ref.table_id, 0, 5000)
        data = client.table_rows(self.table_id, 0, 5000)
        np.testing.assert_array_equal(cloud.get_column("tree"), tree(data))
        assert set(w.scores()) == {"tree", "logistic regression"}
        assert "tree: " in w.models_label.text() and "on the machine" in w.models_label.text()
        assert w.upload_button.isHidden() and not w.Warning.active

        (key,) = w.uploaded_keys
        with mock.patch.object(client, "upload", side_effect=AssertionError):
            again = self.predict([pickle.loads(pickle.dumps(tree))])  # another widget
        assert again.sent.on_machine == w.sent.on_machine
        client.delete_object(again.sent.on_machine[key])
        again.predict()
        self.wait_until_finished(again, timeout=60000)
        assert again.scores()["tree"] == w.scores()["tree"]
        assert again.sent.on_machine != w.sent.on_machine

    def test_large_model_on_this_computer(self):
        """The user decides whether a large model is sent, after seeing its size."""
        model = self.orange_model(LogisticRegressionLearner())
        with mock.patch.object(local_models, "AUTOMATIC_BYTES", 0):
            w = self.create_widget(OWCloudPredictions)
            self.send_signal(w.Inputs.data, self.data, widget=w)
            self.send_signal(w.Inputs.predictors, model, 0, widget=w)
            self.wait_until_finished(w, timeout=60000)
            assert "logistic regression: " in str(w.Information.not_uploaded)
            assert w.predicted is None and not w.upload_button.isHidden()
            w.upload_button.click()
            self.wait_until_finished(w, timeout=60000)
            assert w.predicted is not None and not w.Information.active
            # Later the workflow is opened with a new machine: the user agreed already.
            self.session.client.delete_object(*w.sent.on_machine.values())
            settings = w.settingsHandler.pack_data(w)
            w = self.create_widget(OWCloudPredictions, stored_settings=settings)
            self.send_signal(w.Inputs.data, self.data, widget=w)
            self.send_signal(w.Inputs.predictors, model, 0, widget=w)
            self.wait_until_finished(w, timeout=60000)
            assert w.predicted is not None

    def test_problems_of_models_on_this_computer(self):
        w = self.create_widget(OWCloudPredictions)
        self.send_signal(w.Inputs.data, self.data, widget=w)
        other = LogisticRegressionLearner()(Table("heart_disease"))
        self.send_signal(w.Inputs.predictors, other, 0, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert predict.NO_VALUES in str(w.Error.predictor_failed)
        assert "'age', 'gender', 'chest pain'" in str(w.Warning.missing_columns)
        (replaced,) = w.sent.on_machine.values()
        broken = self.orange_model(LogisticRegressionLearner())
        del broken.skl_model.intercept_  # as if another version had saved it
        self.send_signal(w.Inputs.predictors, broken, 0, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert "Another version of Orange" in str(w.Error.predictor_failed)
        assert replaced not in [info.id for info in self.session.client.list_objects()]
        broken = copy.copy(broken)
        broken.key = lambda: None
        self.send_signal(w.Inputs.predictors, broken, 0, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert "can't be sent to the machine" in str(w.Error.cloud_error)

    def test_errors(self):
        w = self.create_widget(OWCloudPredictions)
        assert w.info_label.text() == "No data and no models."
        model = self.fit(TreeLearner(max_depth=3))
        self.send_signal(w.Inputs.data, Table("iris"), widget=w)
        self.send_signal(w.Inputs.predictors, model, 0, widget=w)
        assert "local data, not a cloud table" in str(w.Error.cloud_error)
        assert w.task is None
        # A model deleted on the machine.
        self.session.client.delete_object(model.object_id)
        self.send_signal(w.Inputs.data, self.data, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert "no longer available" in str(w.Error.cloud_error)
        assert self.get_output(w.Outputs.predictions, widget=w) is None


@pytest.mark.slow
class TestCloudPredictionsMillion(TestCloudPredictions):
    """Predictions for 1M rows, viewed in Cloud Data Table, with scores."""

    N_ROWS = 1_000_000

    test_errors = test_large_model_on_this_computer = None
    test_problems_of_models_on_this_computer = None
