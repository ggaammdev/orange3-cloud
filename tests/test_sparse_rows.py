"""Tables without the zeros that categories become (``server/ops/sparse_rows.py``), against those
that Orange's own preprocessors make."""

import numpy as np
import pytest
from Orange.classification import LogisticRegressionLearner, NaiveBayesLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.modelling import SklTreeLearner
from Orange.preprocess import Continuize, Normalize, RemoveNaNColumns, SklImpute
from scipy import sparse

from orangecontrib.cloud.server.ops import sparse_rows
from orangecontrib.cloud.server.ops.logistic import trained_large

ROWS = 1_003


@pytest.fixture(autouse=True)
def every_table(monkeypatch):
    """Small tables count as large."""
    monkeypatch.setattr(sparse_rows, "LARGE_FROM", 1)


@pytest.fixture
def table():
    """With missing values, also of the target, and columns that Orange leaves out: a category
    with a single value, and columns without any."""
    rng = np.random.default_rng(0)
    attributes = [
        DiscreteVariable("color", values=tuple("abcdefgh")),
        ContinuousVariable("x"),
        DiscreteVariable("single", values=("v",)),
        DiscreteVariable("no category", values=("p", "q")),
        ContinuousVariable("no number"),
        DiscreteVariable("two", values=("n", "y")),
        ContinuousVariable("few"),
    ]
    nothing = np.full(ROWS, np.nan)
    columns = [rng.integers(0, 7, ROWS), rng.normal(5, 3, ROWS), np.zeros(ROWS), nothing]
    columns += [nothing, rng.integers(0, 2, ROWS), rng.poisson(0.3, ROWS)]
    X = np.column_stack(columns).astype(float)
    y = (rng.normal(size=ROWS) < (X[:, 1] - 5) / 3 + (X[:, 0] == 3)).astype(float)
    X[::9, 0] = X[::7, 1] = X[::11, 5] = y[::50] = np.nan
    domain = Domain(
        attributes, DiscreteVariable("y", values=("no", "yes")), [StringVariable("name")]
    )
    names = np.array([[f"n{i}"] for i in range(ROWS)], dtype=object)
    return Table.from_numpy(domain, X, y, names, W=rng.random(ROWS))


def prepared(learner, table):
    with trained_large([learner]):
        return learner.preprocess(table)


def with_defaults(*preprocessors):
    """As Orange's widget makes a learner with preprocessors."""
    learner = LogisticRegressionLearner(preprocessors=preprocessors)
    learner.use_default_preprocessors = True
    return learner


def test_rows_are_those_of_orange(table):
    no_weights = Table.from_numpy(table.domain, table.X, table.Y, table.metas)
    learners = [
        (LogisticRegressionLearner(), table),
        (with_defaults(Normalize()), no_weights),  # which can't weigh rows
    ]
    for learner, data in learners:
        before, expected = dict(vars(learner)), learner.preprocess(data)
        rows = prepared(learner, data)
        assert vars(learner) == before
        assert sparse.issparse(rows.X) and not sparse.issparse(expected.X)
        np.testing.assert_allclose(rows.X.toarray(), expected.X, rtol=1e-12, atol=1e-15)
        for name in ("Y", "metas", "W"):
            np.testing.assert_array_equal(getattr(rows, name), getattr(expected, name))
        assert [var.name for var in rows.domain.attributes] == [
            var.name for var in expected.domain.attributes
        ]
        # The model computes the columns of a new table with those of its domain.
        new = data[:200].transform(rows.domain)
        same = data[:200].transform(expected.domain)
        np.testing.assert_allclose(new.X, same.X, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "learner",
    [
        LogisticRegressionLearner(penalty="l1"),
        LogisticRegressionLearner(solver="saga"),
        LogisticRegressionLearner(
            preprocessors=[Continuize(), RemoveNaNColumns(), SklImpute(strategy="median")]
        ),
        with_defaults(Continuize(multinomial_treatment=Continuize.FirstAsBase)),
        SklTreeLearner(),
        NaiveBayesLearner(),
    ],
    ids=["l1", "saga", "median", "first as base", "tree", "naive bayes"],
)
def test_other_learners_get_the_rows_of_orange(learner, table):
    rows, expected = prepared(learner, table), learner.preprocess(table)
    assert not sparse.issparse(rows.X)
    np.testing.assert_array_equal(rows.X, expected.X)


def test_other_tables_are_those_of_orange(table, monkeypatch):
    """Few rows, few zeros, and tables that are sparse already."""
    learner = LogisticRegressionLearner()
    numbers = table[:, ["x", "few", "two", "y"]]
    assert not sparse.issparse(prepared(learner, numbers).X)
    already = table[:, ["x", "color", "y"]].to_sparse()
    assert type(prepared(learner, already).X) is type(learner.preprocess(already).X)
    monkeypatch.setattr(sparse_rows, "LARGE_FROM", ROWS * 15 + 1)
    assert not sparse.issparse(prepared(learner, table).X)
