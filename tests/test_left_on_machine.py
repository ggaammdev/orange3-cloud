"""What the Cloud widgets' jobs leave on the machine: it is there while an output needs it, and
goes when nothing does, also after a lost connection, a run that was cut off and with the widget.
"""

import threading
from unittest.mock import patch

import numpy as np
from conftest import SPEC
from Orange.classification import LogisticRegressionLearner, MajorityLearner
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table
from Orange.data.filter import FilterContinuous, Values
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import CloudConnectionError, CloudError
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.widgets.finding import KeepsFound
from orangecontrib.cloud.widgets.owclouddistances import OWCloudDistances
from orangecontrib.cloud.widgets.owcloudkmeans import OWCloudKMeans
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudmds import OWCloudMDS
from orangecontrib.cloud.widgets.owcloudneighbors import OWCloudNeighbors
from orangecontrib.cloud.widgets.owcloudpredictions import OWCloudPredictions
from orangecontrib.cloud.widgets.owcloudselforganizingmap import OWCloudSelfOrganizingMap
from orangecontrib.cloud.widgets.owcloudtestandscore import OWCloudTestAndScore
from orangecontrib.cloud.widgets.owcloudtsne import OWCloudTSNE
from orangecontrib.cloud.widgets.task import CloudTask


def table(n_rows=120):
    rng = np.random.default_rng(0)
    y = DiscreteVariable("y", values=("no", "yes"))
    domain = Domain([ContinuousVariable(name) for name in "abc"], y)
    return Table.from_numpy(domain, rng.normal(size=(n_rows, 3)), rng.integers(0, 2, n_rows))


def other_metric(w):
    w._metric_index = 1 - w._metric_index  # Euclidean, normalized or not
    w._metric_changed()


class TestLeftOnMachine(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.local = table()
        self.cloud = self.upload(self.local)
        self.reference = Values([FilterContinuous("a", FilterContinuous.Greater, 1)])(self.cloud)
        self.rows(self.reference)  # so that the machine has all that isn't of a widget
        self.before = self.on_machine()

    def left(self):
        """What the widgets' jobs left there."""
        return self.on_machine() - self.derived() - self.before

    def derived(self):
        """The tables made by recorded steps, which other widgets may use too."""
        return {info.id for info in self.session.client.list_tables() if info.steps_key}

    def neighbors(self):
        w, (first,) = self.run_widget(OWCloudNeighbors, self.cloud, {"reference": self.reference})
        return w, first

    def test_outputs_can_be_read_until_others_replace_them(self):
        find, there = KeepsFound.find, []

        def while_finding(w, task, *args):
            there.append(task.has_object(first))
            return find(w, task, *args)

        w, _ = self.neighbors()
        first = w.found.object_id
        with patch.object(KeepsFound, "find", while_finding):
            other_metric(w)
            self.wait_until_finished(w, timeout=60000)
        assert there == [True] and self.left() == {w.found.object_id} != {first}

        # The outputs of a map wait for "Send Selection", also after another one is drawn.
        w, (_, sent) = self.run_widget(OWCloudSelfOrganizingMap, self.cloud, auto_commit=False)
        first = w.found.object_id
        with patch.object(KeepsFound, "find", while_finding):
            w.run_button.click()
            self.wait_until_finished(w, timeout=60000)
        assert there == [True] * 2 and w.found.object_id != first
        assert self.outputs(w)[1] is sent and len(self.rows(sent)) == len(self.local)
        w.commit.now()
        assert first not in self.on_machine() and w.found.object_id in self.on_machine()

    def test_no_room_for_both(self):
        """If the machine has no memory for another result besides the one that is sent, the
        widget sends nothing, and the run begins again without that one."""
        find, sent = KeepsFound.find, []

        def refuses(w, task, *args):
            sent.append(w.output is not None)
            if task.has_object(first):
                raise CloudError(ErrorCode.PAYLOAD_TOO_LARGE, "The machine has too little memory.")
            return find(w, task, *args)

        w, _ = self.neighbors()
        first = w.found.object_id
        with patch.object(KeepsFound, "find", refuses):
            other_metric(w)
            self.process_events(lambda: w.output is not None and w.task is None, timeout=60000)
        assert sent == [True, False] and not w.Error.active
        assert self.left() == {w.found.object_id}

    def test_lost_connection(self):
        """A run that didn't start still leaves its work to the next one: to delete what the
        run before left."""
        for cls, change in (
            (OWCloudDistances, lambda w: w.metric_buttons.button(2).click()),
            (OWCloudKMeans, lambda w: w.invalidate(unconditional=True)),
            (OWCloudMDS, lambda w: w.run()),
            (OWCloudTSNE, lambda w: w.run()),
        ):
            with self.subTest(cls.__name__):
                w, _ = self.run_widget(cls, self.cloud)
                first = self.left()
                self.session.disconnect(forget=False, wait=True)
                self.process_events()
                change(w)
                assert first and w.Error.not_connected.is_shown()
                self.session.start_machine(wait=True, spec=SPEC)  # the same machine
                self.process_events()
                self.wait_until_finished(w, timeout=60000)
                assert not w.Error.active and self.left() and not self.left() & first
                w.onDeleteWidget()
                assert not self.left()

    def test_runs_that_are_cut_off(self):
        """The user changes the input at the moment when a job is done, whose result the widget
        then never gets."""
        first, second = MajorityLearner(), LogisticRegressionLearner()
        model, other = (learner(self.local) for learner in (first, second))
        for cls, data, name, values in (
            (OWCloudLearner, "data", "learner", (first, second)),
            (OWCloudTestAndScore, "train_data", "learner", (first, second)),
            (OWCloudPredictions, "data", "predictors", (model, other)),
        ):
            with self.subTest(cls.__name__):
                done, go_on, cut = threading.Event(), threading.Event(), set()
                wait_for_job = CloudTask.wait_for_job

                def wait(task, job, **kwargs):
                    result = wait_for_job(task, job, **kwargs)  # noqa: B023
                    if not done.is_set():  # noqa: B023
                        cut.update(info.id for info in result.objects.values())  # noqa: B023
                        done.set()  # noqa: B023
                        go_on.wait(60)  # noqa: B023
                    return result

                w = self.create_widget(cls)
                signal = getattr(w.Inputs, name)
                self.send_signal(getattr(w.Inputs, data), self.cloud, widget=w)
                with patch.object(CloudTask, "wait_for_job", wait):
                    self.send_signal(signal, values[0], 0, widget=w)
                    self.process_events(done.is_set, timeout=60000)
                    self.send_signal(signal, values[1], 0, widget=w)
                    go_on.set()
                    self.wait_until_finished(w, timeout=60000)
                assert not self.messages(w) and cut
                assert not cut & self.on_machine()

    def test_connection_lost_as_the_job_ends(self):
        """The job is done when the widget wants to cancel it, so it left something."""
        wait_for_job, lost = CloudClient.wait_for_job, []

        def wait(client, job, *args, **kwargs):
            result = wait_for_job(client, job, *args, **kwargs)
            if lost:
                return result
            lost.append(result.objects["distances"].id)
            raise CloudConnectionError("The connection was lost.")

        with patch.object(CloudClient, "wait_for_job", wait):
            w, _ = self.run_widget(OWCloudDistances, self.cloud)
            assert w.waits_for_machine and self.left() == set(lost)
            w.commit.now()
            self.wait_until_finished(w, timeout=60000)
        assert self.left() == {w.output.object_id} != set(lost)

    def test_deleted_widgets(self):
        """The widget takes what it left with it, but nothing that others use."""
        fewer = self.cloud.transform(Domain(self.cloud.domain.attributes[:2]))
        w, _ = self.run_widget(OWCloudDistances, fewer)
        neighbors, _ = self.neighbors()
        assert self.left() == {w.output.object_id, neighbors.found.object_id}
        derived = self.derived()
        w.onDeleteWidget()
        assert self.left() == {neighbors.found.object_id} and self.derived() == derived
        self.session.disconnect(forget=False, wait=True)
        neighbors.onDeleteWidget()  # it can't, and that is no error

        # Another widget may use a model of this computer, as may the workflow, opened again.
        w = self.create_widget(OWCloudPredictions)
        self.session.start_machine(wait=True, spec=SPEC)
        self.process_events()
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.send_signal(w.Inputs.predictors, MajorityLearner()(self.local), 0, widget=w)
        self.wait_until_finished(w, timeout=60000)
        (sent,), predictions = w.sent.on_machine.values(), w.predicted.info.id
        assert {sent, predictions} <= self.on_machine()
        w.onDeleteWidget()
        assert sent in self.on_machine() and predictions not in self.on_machine()
        self.session.client.delete_object(sent)  # else the other tests find it
