"""Cloud Feature as Predictor, compared with Orange's widget on the same rows, and its model in
Cloud Predictions."""

import threading
from unittest.mock import patch

import numpy as np
from Orange.base import Model
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.widgets.evaluate.owfeatureaspredictor import OWFeatureAsPredictor
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.protocol.recipes.impute import Method
from orangecontrib.cloud.widgets.owcloudfeatureaspredictor import OWCloudFeatureAsPredictor
from orangecontrib.cloud.widgets.owcloudimpute import OWCloudImpute
from orangecontrib.cloud.widgets.owcloudpredictions import OWCloudPredictions


def scored_table(n_rows=400):
    """A target, and columns that can predict it: a probability in the metas, a score that isn't
    one, only in the last rows, and a category with the target's values in another order."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_rows).astype(float)
    p = np.clip(0.5 + (y - 0.5) * 0.4 + rng.normal(0, 0.2, n_rows), 0, 1)
    score = rng.random(n_rows)
    score[-3:] = 7, -3, np.nan
    guess = np.where(rng.random(n_rows) < 0.8, 1 - y, y)
    guess[:5] = np.nan
    domain = Domain(
        [
            ContinuousVariable("score"),
            DiscreteVariable("guess", values=("yes", "no")),
            DiscreteVariable("other", values=("a", "b")),
        ],
        DiscreteVariable("y", values=("no", "yes")),
        [ContinuousVariable("p")],
    )
    x = np.column_stack([score, guess, np.zeros(n_rows)])
    return Table.from_numpy(domain, x, y, p.reshape(-1, 1))


class TestCloudFeatureAsPredictor(StepWidgetTest):
    __test__ = True

    def choose(self, w, column, transform=None):
        """Choose the column, and whether it goes through the function, as the user does."""
        combo = w.column_combo
        combo.setCurrentIndex([var.name for var in combo.model()].index(column))
        combo.activated.emit(combo.currentIndex())
        self.wait_until_finished(w, timeout=60000)
        box = getattr(w, "transformation_box", None) or w.cb_transformation
        if transform is not None and box.isChecked() != transform:
            box.click()
            self.wait_until_finished(w, timeout=60000)
        return box.isChecked(), box.isEnabled(), box.text()

    def predictions(self, model, data):
        w = self.create_widget(OWCloudPredictions)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.send_signal(w.Inputs.predictors, model, 0, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert not w.Error.active, self.messages(w)
        return self.rows(self.get_output(w.Outputs.predictions, widget=w))

    def assert_same(self, w, orange, cloud, local):
        learner, model = self.outputs(w)
        expected_learner, expected = self.outputs(orange)
        assert vars(learner) == vars(expected_learner)
        here = self.client.get_object(model.object_id)
        assert model.name == here.name
        numbers = (expected.intercept, expected.coefficient)
        if expected.intercept is None:
            assert (here.intercept, here.coefficient) == numbers and not w.info_label.text()
            assert model.name == expected.name
        else:
            np.testing.assert_allclose((here.intercept, here.coefficient), numbers, rtol=1e-6)
            assert f"Coefficient: {numbers[1]:.3g}"[:-1] in w.info_label.text()
        got = self.predictions(model, cloud)
        np.testing.assert_allclose(got.get_column(model.name), expected(local), rtol=1e-6)
        if local.domain.class_var.is_discrete:
            probabilities = expected(local, Model.Probs)
            for i, value in enumerate(local.domain.class_var.values):
                column = got.get_column(f"{model.name} ({value})")
                np.testing.assert_allclose(column, probabilities[:, i], rtol=1e-6)

    def test_same_as_orange(self):
        scored = scored_table()
        housing = Table("housing")
        for local, choices in (
            (scored, [("p", False), ("p", True), ("score", None), ("guess", None)]),
            (housing, [("LSTAT", False), ("LSTAT", True)]),
        ):
            cloud = self.upload(local)
            w, _ = self.run_widget(OWCloudFeatureAsPredictor, cloud)
            orange, _ = self.run_widget(OWFeatureAsPredictor, local)
            columns = [[var.name for var in x.column_combo.model()] for x in (w, orange)]
            assert columns[0] == columns[1] and "other" not in columns[0]
            for column, transform in choices:
                with self.subTest(column=column, transform=transform):
                    shown = [self.choose(x, column, transform) for x in (w, orange)]
                    assert shown[0] == shown[1]
                    assert not self.messages(w)
                    self.assert_same(w, orange, cloud, local)
        # Orange's own widget works on a cloud table if it needs no values.
        orange, (_, model) = self.run_widget(OWFeatureAsPredictor, cloud)
        got = self.predictions(model, cloud).get_column(model.name)
        np.testing.assert_allclose(got, local.get_column(orange.column))
        again, (learner, model) = self.reopened(w, cloud)
        assert again.column.name == "LSTAT" and learner.fit_regression
        assert model.name == w.fitted.model.name

    def test_range_of_the_column_before(self):
        """The machine finds a column's range while the user is back at another column."""
        w, _ = self.run_widget(
            OWCloudFeatureAsPredictor, self.upload(scored_table()), auto_apply=False
        )
        first = w.column.name
        (second,) = {"p", "score"} - {first}
        known, go_on, stats = dict(w.ranges), threading.Event(), CloudClient.stats

        def waits(*args, **kwargs):
            go_on.wait(60)
            return stats(*args, **kwargs)

        combo = w.column_combo
        names = [var.name for var in combo.model()]
        with patch.object(CloudClient, "stats", waits):
            for name in (second, first):
                combo.setCurrentIndex(names.index(name))
                combo.activated.emit(combo.currentIndex())
            assert w.task is not None
            go_on.set()
            self.wait_until_finished(w, timeout=60000)
        assert w.column.name == first and known.keys() == {first}
        assert w.ranges.keys() == {first, second} and w.ranges[first] == known[first]
        assert w.ranges[second] != known[first]

    def test_column_with_a_learned_formula(self):
        """The model computes its column for other data, with what the machine learned."""
        heart = Table("heart_disease")
        data, other = self.upload(heart[::2].copy()), self.upload(heart[1::2].copy())
        _, (filled,) = self.run_widget(OWCloudImpute, data, _default_method_index=int(Method.MODEL))
        w, (_, model) = self.run_widget(
            OWCloudFeatureAsPredictor, filled, column_hint="major vessels colored"
        )
        assert w.column.compute_value is not None and not self.messages(w)
        got = self.predictions(model, other).get_column(model.name)
        assert not np.isnan(got).any()

    def test_problems(self):
        w, outputs = self.run_widget(OWCloudFeatureAsPredictor, Table("heart_disease"))
        assert "local data" in str(w.Error.cloud_error) and outputs == [None, None]
        cloud = self.upload(scored_table())
        domain = cloud.domain
        without_target = cloud.transform(Domain(domain.attributes))
        w, outputs = self.run_widget(OWCloudFeatureAsPredictor, without_target)
        assert w.Error.no_class.is_shown() and outputs == [None, None]
        useless = cloud.transform(Domain([domain["other"]], domain.class_var))
        w, outputs = self.run_widget(OWCloudFeatureAsPredictor, useless)
        assert w.Error.no_variables.is_shown() and outputs == [None, None]
        empty = scored_table()
        with empty.unlocked():
            empty.X[:, 0] = np.nan
        w, outputs = self.run_widget(OWCloudFeatureAsPredictor, self.upload(empty))
        assert "'score' has no values" in str(w.Error.no_values) and outputs == [None, None]
        self.choose(w, "p")
        assert not self.messages(w) and None not in self.outputs(w)
