"""Cloud Parameter Fitter, compared with Orange's widget on the same rows."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from conftest import SPEC
from Orange.classification import NaiveBayesLearner
from Orange.data import Domain, Table
from Orange.data.filter import HasClass
from Orange.evaluation import AUC, CrossValidation, TestOnTrainingData
from Orange.modelling import RandomForestLearner
from Orange.preprocess import Randomize
from Orange.regression import PLSRegressionLearner
from Orange.widgets.evaluate.owparameterfitter import OWParameterFitter
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.protocol.pickles import dumps
from orangecontrib.cloud.server import forked
from orangecontrib.cloud.server.ops.parts import _PartRunner
from orangecontrib.cloud.server.ops.validate import Validation, validate_operation
from orangecontrib.cloud.server.worker import JobContext, OperationError, WorkerStore
from orangecontrib.cloud.widgets.owcloudparameterfitter import (
    OWCloudParameterFitter,
    range_values,
)


def forest(n=2, **params):
    return RandomForestLearner(n_estimators=n, random_state=0, **params)


def orange_scores(data, learner):
    """What Orange's widget computes for a learner."""
    options = {"suppresses_exceptions": False}
    trained = TestOnTrainingData()(data, [learner], **options)
    tested = CrossValidation(k=7)(data, [learner], **options)
    return AUC(trained)[0], AUC(tested)[0]


def without_some_targets(data):
    data = data.copy()
    with data.unlocked():
        data.Y[::9] = np.nan
    return data


class TestCloudParameterFitter(StepWidgetTest):
    __test__ = True

    def drawn(self, w):
        """What the plot shows: the scores by value, and the names of the axes."""
        bars = w.graph._FitterPlot__data or []
        axes = [w.graph.getAxis(side).labelText for side in ("left", "bottom")]
        return {value: scores for value, scores in bars}, axes

    def fit(self, cls, data, learner, **settings):
        return self.run_widget(cls, data, {"learner": learner}, **settings)[0]

    def type_values(self, w, text):
        edit = getattr(w, "manual_edit", None) or w.edit
        edit.setText(text)
        edit.textEdited.emit(text)
        edit.returnPressed.emit()
        self.wait_until_finished(w, timeout=60000)

    def assert_same(self, w, orange, values):
        (got, axes), (expected, orange_axes) = self.drawn(w), self.drawn(orange)
        assert list(got) == list(expected) == values and axes == orange_axes
        # Random Forest's scores with ties between splits can differ by rounding.
        np.testing.assert_allclose(list(got.values()), list(expected.values()), atol=1e-9)
        assert w.range_preview.steps() == orange.range_preview.steps()
        combos = [x.controls.parameter_index.currentText() for x in (w, orange)]
        assert combos[0] == combos[1] and combos[0]

    def test_same_as_orange(self):
        jobs = []
        submit = CloudClient.submit_job

        def spy(client, kind, *args, **kwargs):
            jobs.append((kind, [str(name) for name in kwargs["params"].get("names", ())]))
            return submit(client, kind, *args, **kwargs)

        with patch.object(CloudClient, "submit_job", spy):
            for name, learner, typed in (
                ("iris", forest(), "5, 1"),
                ("housing", PLSRegressionLearner(n_components=3), "2, 4, ..., 14"),
            ):
                with self.subTest(name):
                    local = Table(name)
                    cloud = self.upload(local)
                    w, orange = (
                        self.fit(cls, data, learner)
                        for cls, data in (
                            (OWCloudParameterFitter, cloud),
                            (OWParameterFitter, local),
                        )
                    )
                    first = [1, 2] if name == "iris" else [1, 2, 3]
                    assert not self.messages(w)
                    self.assert_same(w, orange, first)
                    assert f"{len(local)} rows, {8 * len(first)} parts" in w.info_label.text()
                    jobs.clear()
                    for widget in (w, orange):
                        self.type_values(widget, typed)
                        assert widget.type == widget.MANUAL
                    values = [1, 5] if name == "iris" else [2, 4, 6, 8, 10, 12, 14]
                    self.assert_same(w, orange, values)
                    assert w.manual_steps == orange.manual_steps
                    # Only the new values were computed.
                    label = w.parameter_combo.currentText()
                    new = [f"{label}: {value}" for value in values if value not in first]
                    assert jobs == [("validate", new)]
        size = ("Fonts", "Axis title", "Font size"), 17  # not a font: each computer has its own
        w.set_visual_settings(*size)
        again, _ = self.reopened(w, cloud, {"learner": learner})
        assert self.drawn(again) == self.drawn(w) and again.visual_settings == dict([size])
        w.send_report()
        assert "2, 4, 6, 8, 10, 12, 14" in w.report_html

    def assert_last_score(self, w, local, learner):
        """The scores belong to this learner and these data, not to earlier ones."""
        np.testing.assert_allclose(w.scores()[3], orange_scores(local, learner), atol=1e-9)

    def test_range_of_a_new_learner(self):
        cloud = self.upload(Table("iris"))
        w = self.fit(OWCloudParameterFitter, cloud, forest(2), maximum=3)
        assert (w.minimum, w.maximum) == (1, 3)  # as in the workflow
        self.send_signal(w.Inputs.learner, forest(1, max_depth=2), widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert (w.minimum, w.maximum) == (1, 3) and list(w.scores()) == [1, 2, 3]
        self.assert_last_score(w, Table("iris"), forest(3, max_depth=2))
        self.send_signal(w.Inputs.data, self.upload(Table("heart_disease")), widget=w)
        self.wait_until_finished(w, timeout=60000)
        self.assert_last_score(w, Table("heart_disease"), forest(3, max_depth=2))
        self.send_signal(w.Inputs.learner, NaiveBayesLearner(), widget=w)
        assert w.Warning.no_parameters.is_shown() and not w.scores() and w.task is None

    def test_preprocessors_are_kept(self):
        """Orange's widget leaves them out."""
        local = Table("heart_disease")
        cloud = self.upload(local)
        shuffled = Randomize(Randomize.RandomizeClasses, rand_seed=1)
        learner = forest(3, preprocessors=[shuffled])
        learner.use_default_preprocessors = True
        w = self.fit(OWCloudParameterFitter, cloud, learner, type=1, manual_steps="3")
        expected = orange_scores(local, learner)
        assert abs(expected[0] - orange_scores(local, forest(3))[0]) > 0.1
        np.testing.assert_allclose(w.scores()[3], expected, atol=1e-9)

    def test_rows_without_target(self):
        """They aren't used. Orange's widget takes them for rows with the first value."""
        local = without_some_targets(Table("heart_disease"))
        w = self.fit(OWCloudParameterFitter, self.upload(local), forest(), type=1, manual_steps="2")
        assert w.Information.without_target.is_shown()
        np.testing.assert_allclose(
            w.scores()[2], orange_scores(HasClass()(local), forest()), atol=1e-9
        )

    def test_stop_and_lost_connection(self):
        """The scores that are there stay, and the others are computed when it goes on."""
        cloud = self.upload(Table("heart_disease"))
        w = self.create_widget(
            OWCloudParameterFitter, stored_settings={"type": 1, "manual_steps": "1, 2, 1000"}
        )
        self.send_signals([(w.Inputs.data, cloud), (w.Inputs.learner, forest())], widget=w)
        self.process_events(lambda: len(w.scores()) == 2, timeout=60000)
        first = w.scores()
        assert "2 of 3 values are done" in w.info_label.text() and w.task is not None
        assert list(self.drawn(w)[0]) == [1, 2]
        w.run_button.click()
        assert w.Information.stopped.is_shown() and w.run_button.text() == "Start"
        assert w.task is None and w.scores() == first
        w.run_button.click()
        assert w.task is not None
        self.session.disconnect(forget=False, wait=True)
        self.process_events()
        assert w.Error.connection_lost.is_shown() and w.scores() == first
        self.type_values(w, "1, 2, 3")
        assert w.Error.not_connected.is_shown()
        w.auto_commit = False
        self.type_values(w, "7")  # it waits for Apply
        self.session.start_machine(wait=True, spec=SPEC)  # the same machine
        self.process_events()
        self.wait_until_finished(w, timeout=60000)
        assert list(w.scores()) == [1, 2, 3] and not self.messages(w)
        assert "8 parts" in w.info_label.text()

    def test_problems(self):
        iris = Table("iris")
        w = self.fit(OWCloudParameterFitter, iris, forest())
        assert "local data" in str(w.Error.cloud_error)
        cloud = self.upload(iris)
        domain = cloud.domain
        for table, error in (
            (cloud.transform(Domain(domain.attributes)), "missing_target"),
            (
                cloud.transform(Domain(domain.attributes[2:], domain.attributes[:2])),
                "multiple_targets_data",
            ),
        ):
            self.send_signal(w.Inputs.data, table, widget=w)
            assert getattr(w.Error, error).is_shown() and w.task is None
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w) and list(w.scores()) == [1, 2]
        w.controls.minimum.setValue(5)
        assert w.Error.min_max_error.is_shown() and not w.scores()
        self.type_values(w, "0, 1")
        assert "at least 1" in str(w.Error.manual_steps_error)
        self.type_values(w, "1, 2, ..., 2000")
        assert w.Error.too_many_values.is_shown() and w.task is None
        self.send_signal(w.Inputs.learner, PLSRegressionLearner(), widget=w)
        assert w.Error.incompatible_learner.is_shown() and w.task is None
        few = self.upload(iris[::30].copy())
        w = self.fit(OWCloudParameterFitter, few, forest())
        assert "At least 7 instances" in str(w.Error.cloud_error)


class FailsWithFive(RandomForestLearner):
    """A learner that fails with five trees."""

    def __call__(self, data, progress_callback=None):
        if self.kwargs["n_estimators"] == 5:
            raise ValueError("no")
        return super().__call__(data, progress_callback)


def validate(learners, data, **params):
    """The values of a ``validate`` job, and what it found before."""
    store, found = WorkerStore(), []
    store.tables["t"] = data
    ctx = JobContext("j", "validate", {"data": "t"}, params, {"learners": learners}, store)
    with patch.object(ctx, "found", found.append):
        try:
            return validate_operation(ctx), found
        except OperationError as exc:
            return str(exc), found


def test_job():
    iris = Table("iris")
    values, found = validate([forest(1), forest(2)], iris, folds=5)
    assert values["parts"] == 12 and values["scorer"] == "AUC"
    scores = [tuple(pair) for pair in values["scores"]]
    assert [step["scores"] for step in found] == [[scores[0], None], scores]
    # A learner that fails ends the job, after the scores of those before it.
    error, found = validate([forest(1), FailsWithFive(n_estimators=5)], iris, names=["1", "5"])
    assert error == "5: ValueError: no" and len(found) == 1
    error, _ = validate([forest(1)], iris[:50])
    assert "same target value" in error


def test_steps_of_a_range():
    for low, high in ((4, 4), (1, 15), (1, 16), (1, 17), (3, 100), (95, 260), (7, 12345)):
        orange = SimpleNamespace(minimum=low, maximum=high)
        assert range_values(low, high) == OWParameterFitter._steps_from_range(orange)


def test_memory_of_parts():
    """What a part of one value used counts for the parts of the others, which start later."""

    class Forked:
        def memory(self, name):
            return {"0-0": 300, "1-0": 1000}[name]

    learners = [dumps(forest(1)), dumps(forest(2))]
    run = Validation(None, Table("iris"), learners, ["1", "2"], 7)
    run.forked = Forked()
    runner = _PartRunner(None, run, [(0, 1)], None)
    runner.running = {"a": (0, 0), "b": (1, 0)}
    runner.schedule.part_memory = {0: 100, 1: 100}
    runner.free = 2000
    runner._watch_processes()
    assert runner.schedule.part_memory == {0: 1100, 1: 1100}
    runner.free = 3000
    assert runner._startable() is None
    runner.free = 3300
    assert runner._startable() == (0, 1)
    # The processes of other jobs have their share of the memory, and these know of ours.
    runner._count_running()
    with patch.object(forked, "others_memory", return_value=400) as others:
        assert runner._budget() == 2900 and runner._startable() is None
    others.assert_called_with(run.forked)
    assert run.forked.counted == 2200


def test_cores_of_parts():
    """A part gets the cores of those that its memory leaves no room for."""
    keys = [(fold, learner) for fold in range(3) for learner in range(2)]
    runner = _PartRunner(None, Validation(None, Table("iris"), [], [], 3), keys, None)
    runner.threads = runner.limit = 16
    runner.schedule.part_memory = {0: 700, 1: 700}
    assert runner._cores_for((0, 0), budget=3600) == 3  # five at a time
    # The first one used more than thought: the others run one at a time.
    runner.schedule.part_memory[0] = 2500
    assert runner._cores_for((1, 0), budget=3600) == 16
    assert runner._cores_for((0, 1), budget=3600) == 3
    # One beside others gets no more than they leave.
    runner.running, runner.cores = {"a": (0, 1)}, {(0, 1): 3}
    assert runner._cores_for((1, 0), budget=3600) == 13
    runner.cores[(0, 1)] = 16
    assert runner._cores_for((1, 1), budget=3600) == 1
