"""Logistic Regression on large tables (``server/ops/logistic.py``), against Orange's own training
when that goes on for long enough."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from Orange.classification import LogisticRegressionLearner
from Orange.classification.calibration import CalibratedLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from sklearn.linear_model import LogisticRegression

from orangecontrib.cloud.server.ops import logistic, sparse_rows
from orangecontrib.cloud.server.ops.learners import train

ROWS = 2_003


@pytest.fixture(autouse=True)
def every_table(monkeypatch):
    """Small tables count as large, and are added up in blocks of about 100 rows."""
    monkeypatch.setattr(sparse_rows, "LARGE_FROM", 1)
    monkeypatch.setattr(logistic, "BLOCK_VALUES", 1_000)


def make(values=2, categories=(4, 3), weights=False):
    """A table with so many target values, a column for each of the ``categories`` and three
    numbers of different sizes."""
    rng = np.random.default_rng(0)
    columns = [rng.integers(0, size, ROWS) for size in categories]
    numbers = rng.normal(size=(ROWS, 3))
    raw = numbers @ rng.normal(size=(3, values))
    for column, size in zip(columns, categories, strict=True):
        raw += rng.normal(size=(size, values))[column]
    y = (raw + rng.gumbel(size=raw.shape)).argmax(axis=1)
    X = np.column_stack([*columns, numbers * [0.1, 1, 8] + [0, 3, 5]]).astype(float)
    attributes = [
        DiscreteVariable(f"c{i}", values=[f"v{j}" for j in range(size)])
        for i, size in enumerate(categories)
    ]
    attributes += [ContinuousVariable(f"n{i}") for i in range(3)]
    target = DiscreteVariable("y", values=[f"t{i}" for i in range(values)])
    W = rng.random(ROWS) * 3 if weights else None
    return Table.from_numpy(Domain(attributes, target), X, y.astype(float), W=W)


def settled(table, **settings):
    """Orange's own model, after as many steps as it takes."""
    return LogisticRegressionLearner(**{**settings, "tol": 1e-10, "max_iter": 50_000})(table)


@pytest.mark.parametrize(
    ("table", "settings"),
    [
        ({}, {}),
        ({"values": 4}, {}),
        ({"categories": ()}, {}),
        ({"values": 3, "categories": ()}, {"penalty": None}),
        ({"values": 3}, {"C": 0.01}),
        ({"values": 3}, {"fit_intercept": False}),
        ({"values": 3, "weights": True}, {"class_weight": "balanced"}),
    ],
    ids=["two", "four", "numbers", "no penalty", "strong", "no intercept", "weights"],
)
def test_minimum_is_the_one_that_orange_looks_for(table, settings):
    table = make(**table)
    model, expected = (
        train(LogisticRegressionLearner(**settings), table),
        settled(table, **settings),
    )
    skl_model, other = model.skl_model, expected.skl_model
    assert type(model) is type(expected) and type(skl_model) is LogisticRegression
    assert skl_model.n_iter_[0] < min(100, other.n_iter_[0])
    np.testing.assert_allclose(model(table, 1), expected(table, 1), atol=1e-4)
    np.testing.assert_array_equal(skl_model.classes_, other.classes_)
    assert skl_model.coef_.shape == other.coef_.shape
    assert skl_model.intercept_.shape == other.intercept_.shape
    # So that what the viewers show is the same too.
    size = np.abs(other.coef_).max()
    np.testing.assert_allclose(skl_model.coef_, other.coef_, atol=2e-3 * size)


def test_many_columns(monkeypatch):
    table = make(values=3, categories=(60, 5))
    monkeypatch.setattr(logistic, "MOST_RELATED", 50)
    model = train(LogisticRegressionLearner(max_iter=1_000), table)
    np.testing.assert_allclose(model(table, 1), settled(table)(table, 1), atol=1e-4)


def test_large_numbers_close_together():
    """Such as times, in seconds since 1970, where Orange's training stops at once."""
    table = make(categories=())
    times = Table.from_numpy(table.domain, table.X * [1, 1, 1e4] + [0, 0, 1.7e9], table.Y)
    model = train(LogisticRegressionLearner(), times)
    np.testing.assert_allclose(model(times, 1), settled(table)(table, 1), atol=1e-3)


def test_rare_target_value():
    """The penalty counts for more beside five rows than beside hundreds."""
    table = make(values=4)
    rare = np.flatnonzero(table.Y == 3)[5:]
    with table.unlocked():
        table.Y[rare] = 0
    model = train(LogisticRegressionLearner(), table)
    assert model.skl_model.n_iter_[0] < 100
    np.testing.assert_allclose(model(table, 1), settled(table)(table, 1), atol=1e-3)


def test_curves_equally_for_each_target_value():
    """In the new variables, with the data and the penalty as they count for each value."""
    rng, varies, penalty = np.random.default_rng(0), np.array([0.5, 0.3, 0.01]), 1e-3
    X = np.column_stack([np.eye(4)[rng.integers(0, 4, ROWS)], rng.normal(size=(ROWS, 2)) * [1, 50]])
    with ThreadPoolExecutor(2) as pool:
        rows = logistic._Rows(X, np.zeros(ROWS, int), np.full(ROWS, 1 / ROWS), True, pool)
        changed = logistic._Variables(rows, penalty, varies)
    for value, share in enumerate(varies**2):
        ways = changed.directions * changed.units[:, value]
        curves = ways.T @ (share * np.cov(X.T, bias=True) + penalty * np.eye(6)) @ ways
        np.testing.assert_allclose(curves, np.eye(6), atol=1e-6)


def test_cores_change_nothing():
    table = make(values=3)
    models = [train(LogisticRegressionLearner(n_jobs=cores), table) for cores in (1, 4)]
    np.testing.assert_array_equal(models[0].coefficients, models[1].coefficients)


def test_learners_inside_of_others(monkeypatch):
    """Calibrated Learner trains its own on the folds of a cross-validation."""
    made, found = [], logistic._minimum
    monkeypatch.setattr(logistic, "_minimum", lambda *args: made.append(1) or found(*args))
    train(CalibratedLearner(LogisticRegressionLearner()), make())
    assert made


def test_others_are_trained_as_in_orange(monkeypatch):
    """Other penalties and solvers, and small tables: the same to the last digit."""
    table = make()
    learners = [
        LogisticRegressionLearner(penalty="l1", random_state=0),
        LogisticRegressionLearner(solver="liblinear", random_state=0),
        LogisticRegressionLearner(),
    ]
    with pytest.raises(ValueError, match="dual"):  # scikit-learn's own error
        train(LogisticRegressionLearner(dual=True), table)
    infinite = make()
    with infinite.unlocked():
        infinite.X[5, -1] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        train(LogisticRegressionLearner(), infinite)
    for learner in learners:
        if learner is learners[-1]:
            monkeypatch.setattr(sparse_rows, "LARGE_FROM", ROWS * 10 + 1)
        expected, before = learner(table), dict(vars(learner))
        model = train(learner, table)
        assert vars(learner) == before
        np.testing.assert_array_equal(model.coefficients, expected.coefficients)
