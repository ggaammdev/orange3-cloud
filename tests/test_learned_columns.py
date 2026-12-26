"""Columns with something learned in their formulas, such as principal components, equal their
copies: a model that was trained in another process, or that comes back from the user's
computer, finds them in the table."""

import numpy as np
import pytest
from Orange.base import Model
from Orange.classification import LogisticRegressionLearner, SimpleTreeLearner
from Orange.data import Table
from Orange.preprocess import Discretize, Impute, Normalize, ProjectPCA, discretize, impute
from Orange.preprocess.preprocess import PreprocessorList

from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.server.ops import derive, learn, predict
from orangecontrib.cloud.server.worker import JobContext, WorkerStore

LEARNED = {
    "principal components": ProjectPCA(n_components=2),
    "a model's values": Impute(method=impute.Model(SimpleTreeLearner(max_depth=3))),
    "cut points": Discretize(method=discretize.EntropyMDL(force=True)),
    "one after the other": PreprocessorList(
        [Impute(method=impute.Model(SimpleTreeLearner())), ProjectPCA(n_components=3), Normalize()]
    ),
}


@pytest.mark.parametrize("recipe", LEARNED.values(), ids=LEARNED)
def test_learned_columns_match_their_copies(recipe, monkeypatch):
    """A model that comes from the process that trained it, or from the user's computer, has
    copies of its table's columns. Orange's principal components and imputed values equal only
    themselves, so such a model predicted from nothing, or failed."""
    heart = Table("heart_disease")  # with missing values, and a target that isn't easy
    table, again = (derive.replay(heart, [("preprocess", recipe)]) for _ in range(2))
    copied = loads(dumps(table.domain))
    assert copied == table.domain == again.domain and hash(copied) == hash(table.domain)
    np.testing.assert_allclose(heart.transform(copied).X, table.X)

    def in_another_process(_ctx, work, *_, shared):
        refs = {"shared": shared}
        return [loads(dumps(work(0), refs), refs)]

    monkeypatch.setattr(learn, "in_processes", in_another_process)
    store = WorkerStore()
    store.tables = {"table": table, "raw": heart}
    parts = {"learner": LogisticRegressionLearner()}
    ctx = JobContext("j-1", "fit", {"data": "table"}, {}, parts, store)
    learn.fit_operation(ctx)
    trained = store.objects[ctx.objects["model"].id]
    assert all(var is table.domain[var.name] for var in trained.original_domain.variables)
    store.objects = {
        "trained": trained,
        "sent back": loads(dumps(trained)),
        "from the computer": LogisticRegressionLearner()(heart.transform(copied)),
    }
    expected = LogisticRegressionLearner()(table)(table, Model.Probs)[:, 1]
    names = list(store.objects)
    for data in ("table", "raw"):
        inputs = {"data": data, "models": names}
        ctx = JobContext("j-2", "predict", inputs, {"names": names}, {}, store)
        values = predict.predict_operation(ctx)
        predicted = store.tables[ctx.tables["table"].id]
        for name, model in zip(names, values["models"], strict=True):
            assert model["failed"] is None and model["missing_columns"] == []
            got = predicted.get_column(f"{name} (1)").astype(float)
            np.testing.assert_allclose(got, expected, atol=1e-6)
