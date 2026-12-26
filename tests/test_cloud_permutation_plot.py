"""Cloud Permutation Plot, compared with Orange's widget on the same rows."""

from unittest.mock import patch

import numpy as np
import pyqtgraph as pg
from conftest import SPEC
from Orange.classification import LogisticRegressionLearner, NaiveBayesLearner
from Orange.data import Domain, Table
from Orange.data.filter import HasClass
from Orange.modelling import RandomForestLearner
from Orange.regression import LinearRegressionLearner
from Orange.widgets.evaluate.owpermutationplot import OWPermutationPlot
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.server.ops.permute import Permutations, Shuffles, permute_operation
from orangecontrib.cloud.server.worker import JobContext, OperationError, WorkerStore
from orangecontrib.cloud.widgets import owcloudpermutationplot
from orangecontrib.cloud.widgets.owcloudpermutationplot import OWCloudPermutationPlot


def without_some_targets(data):
    data = data.copy()
    with data.unlocked():
        data.Y[::9] = np.nan
    return data


class TestCloudPermutationPlot(StepWidgetTest):
    __test__ = True

    def permute(self, cls, data, learner, n=4):
        return self.run_widget(cls, data, {"learner": learner}, n_permutations=n)[0]

    def set_number(self, w, n):
        """As the user types it. Then the run, if there is one."""
        w.controls.n_permutations.setValue(n)
        if isinstance(w, OWCloudPermutationPlot):
            self.process_events(lambda: not w._wait.isActive())
        self.wait_until_finished(w, timeout=60000)

    def drawn(self, w):
        """The points and the lines in the plot."""
        kinds = (pg.ScatterPlotItem, pg.PlotCurveItem)
        items = [item for item in w.graph.getPlotItem().items if isinstance(item, kinds)]
        return [np.column_stack(item.getData()) for item in items]

    def assert_same(self, w, orange):
        got, expected = self.drawn(w), self.drawn(orange)
        assert len(got) == len(expected) == 4
        for mine, theirs in zip(got, expected, strict=True):
            np.testing.assert_allclose(mine, theirs, atol=1e-9)
        labels = [[x.graph.getAxis(a).labelText for a in ("left", "bottom")] for x in (w, orange)]
        assert labels[0] == labels[1]
        for start, slope in w.lines().values():  # the table shows them as Orange's
            for value in (start, start + 100 * slope):
                assert f"{value:.4f}</td>" in w.lines_label.text()
                assert f"{value:.4f}</td>" in orange._info.text()

    def test_same_as_orange(self):
        jobs = []
        submit = CloudClient.submit_job

        def spy(client, kind, *args, **kwargs):
            jobs.append((kind, kwargs["params"].get("permutations")))
            return submit(client, kind, *args, **kwargs)

        with patch.object(CloudClient, "submit_job", spy):
            for name, learner in (
                ("iris", LogisticRegressionLearner()),
                ("housing", LinearRegressionLearner()),
            ):
                with self.subTest(name):
                    local = Table(name)
                    cloud = self.upload(local)
                    jobs.clear()
                    w = self.permute(OWCloudPermutationPlot, cloud, learner)
                    orange = self.permute(OWPermutationPlot, local, learner)
                    assert not self.messages(w)
                    self.assert_same(w, orange)
                    assert f"{len(local)} rows, 40 parts" in w.info_label.text()
                    # More permutations compute only the new ones, and fewer none.
                    for n in (6, 2):
                        for widget in (w, orange):
                            self.set_number(widget, n)
                        self.assert_same(w, orange)
                    assert jobs == [("permute", [0, 1, 2, 3, 4]), ("permute", [5, 6])]
        size = ("Fonts", "Axis title", "Font size"), 17  # not a font: each computer has its own
        w.set_visual_settings(*size)
        again, _ = self.reopened(w, cloud, {"learner": learner})
        assert again.visual_settings == dict([size]) and again.n_permutations == 2
        self.assert_same(again, orange)
        w.send_report()
        assert "Corr = 100" in w.report_html

    def test_other_data(self):
        """The points belong to the present data and learner, and rows without a target value
        aren't used."""
        w = self.permute(OWCloudPermutationPlot, self.upload(Table("iris")), NaiveBayesLearner(), 2)
        local = without_some_targets(Table("heart_disease"))
        self.send_signal(w.Inputs.data, self.upload(local), widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert w.Information.without_target.is_shown()
        self.assert_same(
            w, self.permute(OWPermutationPlot, HasClass()(local), NaiveBayesLearner(), 2)
        )

    def test_stop_and_lost_connection(self):
        """The points that are there stay, and the others are computed when it goes on. The
        widget says how long it takes."""
        cloud = self.upload(Table("heart_disease"))
        learner = RandomForestLearner(n_estimators=5, random_state=0)
        w = self.create_widget(OWCloudPermutationPlot, stored_settings={"n_permutations": 1000})
        with patch.object(owcloudpermutationplot, "LONG_RUNTIME", 0):
            self.send_signals([(w.Inputs.data, cloud), (w.Inputs.learner, learner)], widget=w)
            self.process_events(lambda: len(w.points()) > 2, timeout=60000)
        first = w.points()
        assert "of 1,000 permutations are done" in w.info_label.text() and w.task is not None
        assert "The permutations take about" in str(w.Warning.long_runtime)
        assert len(self.drawn(w)[0]) == len(first)
        w.controls.n_permutations.setValue(999)
        w.run_button.click()  # before the run for the new number
        assert not w._wait.isActive()
        w.controls.n_permutations.setValue(1000)
        w._wait.stop()
        assert w.Information.stopped.is_shown() and not w.Warning.long_runtime.is_shown()
        assert w.task is None and w.points() == first
        w.run_button.click()
        assert w.task is not None
        self.session.disconnect(forget=False, wait=True)
        self.process_events()
        assert w.Error.connection_lost.is_shown() and w.points().items() >= first.items()
        w.controls.n_permutations.setValue(len(first) + 2)
        self.process_events(lambda: not w._wait.isActive())
        assert w.Error.not_connected.is_shown()
        self.session.start_machine(wait=True, spec=SPEC)  # the same machine
        self.process_events()
        self.wait_until_finished(w, timeout=60000)
        assert list(w.points()) == list(range(len(first) + 3)) and not self.messages(w)

    def test_problems(self):
        iris = Table("iris")
        w = self.permute(OWCloudPermutationPlot, iris, LogisticRegressionLearner(), 1)
        assert "local data" in str(w.Error.cloud_error)
        cloud = self.upload(iris)
        attributes = cloud.domain.attributes
        for domain, error in (
            (Domain(attributes), "incompatible_learner"),
            (Domain(attributes[2:], attributes[:2]), "multiple_targets_data"),
            (Domain(attributes[1:], attributes[0]), "incompatible_learner"),
        ):
            self.send_signal(w.Inputs.data, cloud.transform(domain), widget=w)
            assert getattr(w.Error, error).is_shown() and w.task is None and not self.drawn(w)
        for rows, message in ((slice(0, 150, 30), "At least 7 instances"), (slice(50), "the same")):
            self.send_signal(w.Inputs.data, self.upload(iris[rows].copy()), widget=w)
            self.wait_until_finished(w, timeout=60000)
            assert message in str(w.Error.cloud_error) and not w.points()
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w) and list(w.points()) == [0, 1]


class FailsWithShuffled(NaiveBayesLearner):
    """A learner that fails if the first row isn't of the first class."""

    def __call__(self, data, progress_callback=None):
        if data.Y[0]:
            raise ValueError("no")
        return super().__call__(data, progress_callback)


def context(data, learner=None, **params):
    store = WorkerStore()
    store.tables["t"] = data
    return JobContext("j", "permute", {"data": "t"}, params, {"learner": learner}, store)


def permute(learner, data, **params):
    """The values of a ``permute`` job, and what it found before."""
    ctx, found = context(data, learner, **params), []
    with patch.object(ctx, "found", found.append):
        try:
            return permute_operation(ctx), found
        except OperationError as exc:
            return str(exc), found


def test_job():
    iris = Table("iris")
    before = iris.Y.copy()
    values, found = permute(NaiveBayesLearner(), iris, permutations=[0, 1, 2], folds=5)
    assert values["parts"] == 18 and values["scorer"] == "AUC"
    assert values["correlations"][0] == 100
    scores = [tuple(pair) for pair in values["scores"]]
    assert [step["scores"] for step in found] == [
        [scores[0], None, None],
        [*scores[:2], None],
        scores,
    ]
    assert all(step["correlations"] == values["correlations"] for step in found)
    assert found[0]["expected_seconds"] > 0
    # A permutation is the same one in every job.
    again, _ = permute(NaiveBayesLearner(), iris, permutations=[2, 1], folds=5)
    assert again["scores"] == values["scores"][:0:-1]
    assert again["correlations"] == values["correlations"][:0:-1]
    np.testing.assert_array_equal(iris.Y, before)
    # A learner that fails ends the job, after the scores of those before it.
    error, found = permute(FailsWithShuffled(), iris, permutations=[0, 1])
    assert error == "permutation 1: ValueError: no" and len(found) == 1
    housing = Table("housing").copy()
    with housing.unlocked():
        housing.Y[:] = 1
    error, _ = permute(LinearRegressionLearner(), housing, permutations=[0])
    assert "same target value" in error


def test_tables_share_all_but_the_target():
    zoo = Table("zoo")
    run = Permutations(context(zoo), zoo, NaiveBayesLearner(), [0, 3], 7)
    table = run.table(1)
    for part in ("X", "metas", "W", "ids"):
        assert getattr(table, part) is getattr(zoo, part), part
    assert (table.Y != zoo.Y).any() and sorted(table.Y) == sorted(zoo.Y)
    assert run.tables(0, 1)[0].X is zoo.X


def test_shuffles_that_are_kept():
    """If there is no room for all orders, the others are made from those that are kept."""
    n, last = 100, 25
    some = Shuffles(n, last, most_bytes=4 * 8 * n)
    orders = [order.copy() for order in some.make()]
    assert some.every == 7 and len(some._kept) == 4
    target = np.random.RandomState(1).rand(n)
    shuffled = target.copy()
    np.random.seed(0)
    for number in range(last + 1):
        np.testing.assert_array_equal(target[orders[number]], shuffled)
        np.testing.assert_array_equal(some.order(number), orders[number])
        np.random.shuffle(shuffled)
