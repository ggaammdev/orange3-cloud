"""Orange's learners on the machine, without a machine: CN2 Rule Induction without Qt, how long
it takes, learners inside of learners, and Stacking's folds."""

import sys
import threading
from collections import OrderedDict
from unittest.mock import patch

import numpy as np
import pytest
from Orange.classification import LogisticRegressionLearner, NaiveBayesLearner
from Orange.classification.calibration import CalibratedLearner
from Orange.classification.scoringsheet import ScoringSheetLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.ensembles.stack import StackedFitter
from Orange.evaluation import CrossValidation
from Orange.evaluation.scoring import Score
from Orange.modelling import (
    RandomForestLearner,
    SGDLearner,
    SklAdaBoostLearner,
    SklTreeLearner,
    TreeLearner,
)
from Orange.regression import CurveFitLearner, LinearRegressionLearner, PLSRegressionLearner
from Orange.widgets.model import owrules

from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.server import rules
from orangecontrib.cloud.server.ops import evaluate, learn, rule_time, stacking
from orangecontrib.cloud.server.ops.learners import limit_cores, use_all_cores
from orangecontrib.cloud.server.worker import JobCancelled, JobContext, OperationError, WorkerStore


def cn2(ordering="ordered", covering="exclusive"):
    """CN2 Rule Induction's learner, as its widget makes it."""
    params = OrderedDict(
        [("Rule ordering", ordering), ("Covering algorithm", covering), ("Gamma", 0.7)]
        + [("Evaluation measure", "entropy"), ("Restrict to equality", False), ("Beam width", 3)]
        + [("Minimum rule coverage", 1), ("Maximum rule length", 3)]
        + [("Default alpha", 1.0), ("Parent alpha", 1.0)]
    )
    learner = owrules.CustomRuleLearner(None, None, params)
    learner.name = "CN2 Rule Induction"
    return learner


class FailsOnFolds(NaiveBayesLearner):
    """Fails on fewer rows than those of :func:`small_table`."""

    name = "bad one"

    def fit_storage(self, table):
        if len(table) < 120:
            raise ValueError(f"only {len(table)} rows")
        return super().fit_storage(table)


def small_table(n=120, columns=3):
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=(n, columns - 1)), rng.integers(0, 3, n)])
    y = (X[:, 0] + (X[:, -1] == 1) + 0.5 * rng.normal(size=n) > 0).astype(float)
    attributes = [ContinuousVariable(f"x{i}") for i in range(columns - 1)]
    color = DiscreteVariable("color", values=("red", "green", "blue"))
    domain = Domain([*attributes, color], DiscreteVariable("y", values=("no", "yes")))
    return Table.from_numpy(domain, X, y)


def described(model):
    return [
        (str(r), r.quality, r.length, r.curr_class_dist.tolist(), r.probabilities.tolist())
        for r in model.rule_list
    ]


@pytest.mark.parametrize(
    ("words", "words_there"),
    [(("ordered", "exclusive"), ("urejena", "eno pravilo")), (("unordered", "weighted"), None)],
)
def test_cn2_without_qt(monkeypatch, words, words_there):
    """Where Orange's widget module can't be imported (the machine has no Qt), CN2's learner
    unpickles as the machine's stand-in, which finds Orange's rules, and its model is Orange's
    own again on the user's computer. The settings are in the language of the user's Orange:
    English, or Slovenian."""
    data = small_table()
    learner = cn2(*words)
    expected = learner(data)
    ordering, covering = words_there or words
    learner.rule_ordering, learner.covering_algorithm = ordering, covering
    learner.params["Rule ordering"] = ordering
    sent = dumps(learner)
    monkeypatch.setitem(sys.modules, "Orange.widgets.model.owrules", None)  # import fails
    learner = loads(sent)
    assert type(learner) is rules.RuleLearner and learner.name == "CN2 Rule Induction"
    shares = []
    learner.set_progress_advance_callback(shares.append)
    model = learner(data)
    assert described(model) == described(expected)
    np.testing.assert_allclose(model(data, 1), expected(data, 1))
    assert len(shares) == len(model.rule_list) - 1 and 0.5 < sum(shares) < 1.0001
    back = dumps(model)
    monkeypatch.setitem(sys.modules, "Orange.widgets.model.owrules", owrules)
    downloaded = loads(back)
    assert type(downloaded) is owrules.CustomRuleClassifier
    assert vars(downloaded).keys() == vars(expected).keys()
    assert downloaded.params["Rule ordering"] == ordering  # in the user's language
    assert all(r.covered_examples is None is r.parent_rule for r in downloaded.rule_list)
    # A learner that comes back, as in evaluation results, is Orange's own too.
    assert type(loads(dumps(loads(sent)))) is owrules.CustomRuleLearner


def test_cores_of_learners_inside():
    data = small_table()
    forest = RandomForestLearner()
    stacked = StackedFitter([CalibratedLearner(forest), NaiveBayesLearner()])
    use_all_cores(stacked, data)
    params = forest.get_learner(data).params
    assert params["n_jobs"] == -1
    limit_cores(stacked, data, 2)
    assert params["n_jobs"] == 2
    params["n_jobs"] = 1  # the learner's default: it gets what there is
    limit_cores(stacked, data, 4)
    assert params["n_jobs"] == 4


def fit(learner, data, **params):
    """What the machine's ``fit`` job gives, and its context."""
    store = WorkerStore()
    store.tables["t"] = data
    ctx = JobContext("j", "fit", {"data": "t"}, params, {"learner": learner}, store)
    values = learn.fit_operation(ctx)
    objects = [store.objects[info.id] for info in ctx.objects.values()]
    return values, objects[0] if objects else None


def test_scores_are_those_of_orange():
    """The learners that aren't in the other tests: cross-validated on the machine, with the
    predictions and scores that Orange gives here with the same seeds."""
    trees = {"estimator": SklTreeLearner(max_depth=2, random_state=0), "random_state": 0}
    stacked = StackedFitter([TreeLearner(max_depth=2), NaiveBayesLearner()])
    categories = small_table()
    x0, x1, color = categories.domain.attributes
    numbers = categories.transform(Domain([x1, color], x0))
    formula = CurveFitLearner("a * x1 + b", available_feature_names=["x1"], functions=[])
    for data, score, learners in (
        (categories, "CA", [SklAdaBoostLearner(**trees), CalibratedLearner(NaiveBayesLearner())]),
        (categories, "AUC", [cn2(), ScoringSheetLearner(), SGDLearner(random_state=0), stacked]),
        (numbers, "RMSE", [LinearRegressionLearner(), PLSRegressionLearner(), formula]),
        (numbers, "MAE", [SGDLearner(random_state=0), SklAdaBoostLearner(**trees)]),
    ):
        store = WorkerStore()
        store.tables["t"] = data
        ctx = JobContext(
            "j", "evaluate", {"data": "t"}, {"folds": 3}, {"learners": learners}, store
        )
        values = evaluate.evaluate_operation(ctx)
        assert [learner["failed"] for learner in values["learners"]] == [None] * len(learners)
        expected = CrossValidation(k=3, random_state=42)(data, learners)
        results = store.objects[ctx.objects["results"].id]
        np.testing.assert_allclose(results.predicted, expected.predicted)
        place = [scorer["id"] for scorer in values["scorers"]].index(score)
        scores = [row[place] for row in values["scores"][""]]
        np.testing.assert_allclose(scores, Score.registry[score]()(expected))
        _, model = fit(learners[0], data)
        np.testing.assert_allclose(model(data), learners[0](data)(data))


def test_stacking_is_that_of_orange():
    """The machine cross-validates Stacking's learners itself, side by side. The model is the
    one that Orange makes."""
    data = small_table()
    learners = [TreeLearner(max_depth=3), LogisticRegressionLearner(), NaiveBayesLearner()]
    expected = StackedFitter(learners)(data)
    with patch.object(stacking, "run_parts", wraps=stacking.run_parts) as run_parts:
        _, model = fit(StackedFitter(learners), data)
    assert len(run_parts.call_args.args[2]) == 5 * 3  # folds and learners
    assert type(model) is type(expected) and len(model.models) == 3
    np.testing.assert_allclose(model(data, 1), expected(data, 1))

    with pytest.raises(OperationError, match="bad one: ValueError: only 96 rows"):
        fit(StackedFitter([FailsOnFolds(), NaiveBayesLearner()]), data)


def test_cn2_model_has_columns_for_the_viewer():
    values, model = fit(cn2(), small_table())
    assert values["learner"] == "CN2 Rule Induction" and len(model.instances) == 0
    assert model.instances.domain == model.original_domain


def test_cn2_stops():
    """A cancelled job ends CN2 after the rule that it is at. (On the machine at once: there
    it has a process of its own.)"""
    ctx = JobContext("j", "fit", {}, {}, {}, WorkerStore())
    learner = loads(dumps(cn2()))
    found = learn._RulesFound(ctx, learner)
    data = small_table()
    threading.Timer(0.0, lambda: ctx.store.cancelled.add("j")).start()
    with pytest.raises(JobCancelled):
        for _ in range(1000):
            learner(data)
    assert found.numbers[1] > 0


def test_how_long_cn2_takes(monkeypatch):
    """The machine tries CN2 on some rows, wherever it is inside of the learners, and only
    says how long it takes if that is long."""
    data = small_table(3000, 20)
    values, model = fit(cn2(), data, most_seconds=0)
    assert model is None and values.keys() == {"rows", "learner", "expected_seconds"}
    assert values["learner"] == "CN2 Rule Induction" and values["expected_seconds"] > 0

    monkeypatch.setattr(rule_time, "_seconds", lambda *_: 100.0)
    monkeypatch.setattr(rule_time, "worker_threads", lambda: 4)
    store = WorkerStore()

    def says(learners, folds=1, most_seconds=60, data=data):
        params = {"most_seconds": most_seconds}
        ctx = JobContext("j", "evaluate", {}, params, {}, store)
        return rule_time.only_says(ctx, learners, data, len(data), folds)

    assert says([cn2()], most_seconds=100) is None
    assert says([cn2()], most_seconds=None) is None
    assert says([NaiveBayesLearner()], most_seconds=0) is None
    assert says([cn2()], data=data[:100]) is None  # it takes seconds
    assert says([cn2()])["expected_seconds"] == 100
    # Ten folds on four cores; and Stacking trains it for five folds, and once more.
    assert says([NaiveBayesLearner(), cn2()], 10)["expected_seconds"] == 325
    stacked = StackedFitter([CalibratedLearner(cn2()), NaiveBayesLearner()])
    assert says([stacked])["expected_seconds"] == 200
    assert says([stacked], 2)["expected_seconds"] == 600
    store.tables["t"] = data
    params, parts = {"folds": 10, "most_seconds": 60}, {"learners": [cn2()]}
    ctx = JobContext("j", "evaluate", {"data": "t"}, params, parts, store)
    values = evaluate.evaluate_operation(ctx)
    assert values["expected_seconds"] == 325 and not ctx.objects
    store.cancelled.add("j")
    monkeypatch.undo()
    with pytest.raises(JobCancelled):
        says([cn2()], most_seconds=0)
