"""The dialogs that rank a viewer's plots ("Find Informative Mosaics", "Score
Combinations"): Orange's own dialogs, with the scores computed by the machine.

Orange scores one combination of columns after the other on a thread of the computer.
Here the thread runs ``score_plots`` jobs (``server/ops/plot_scores.py``), each for the
next few seconds of combinations, and adds their scores to the ranking as they come. So
everything else is as in Orange: the best combinations show while the machine still
scores, "Pause" and closing the dialog stop it (the running job is cancelled),
"Continue" goes on after the last scores, choosing a row shows its columns, and new
data starts afresh.

Writing one: a subclass of :class:`JobRanking` and of the Orange widget's dialog says
which plot it is for, and the viewer gets it from Orange's mixin::

    class SomethingRank(JobRanking, OrangesVizRank):
        def job_params(self):
            return {"plot": "something"}  # of PlotScoresParams, without the columns

    class OWCloudSomething(RankingViewer, OWCloudSelectionViewer, VizRankMixin(SomethingRank)):
        ...  # as Orange's widget: vizrank_button(), init_vizrank(), disable_vizrank()

The machine scores the viewer's cloud table (``self.data``). The dialog's own data only
says which columns there are. Orange's part of the dialog needs its ``state_generator``
to go through the combinations as the machine does.
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from functools import partial
from itertools import islice
from queue import Queue
from typing import Any

from AnyQt.QtWidgets import QLabel
from Orange.data import Variable
from Orange.widgets.utils.concurrent import TaskState
from Orange.widgets.visualize.utils.vizrank import QueuedScore, Result, RunState

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.protocol.jobs import JobKind, PlotScoresParams
from orangecontrib.cloud.widgets.task import CloudTask, run_again_if_gone

__all__ = ["MAX_LISTED", "JobRanking", "RankingViewer"]

log = logging.getLogger(__name__)

#: The ranking has the best combinations up to this number: Orange's list of all of
#: them would slow the window down (four of 50 columns: 230,300).
MAX_LISTED = 10_000
#: Seconds that the first job scores, and the later ones at most: each takes twice as
#: long as the one before, so the first scores come soon, and few jobs do most of the work.
FIRST_SECONDS, MOST_SECONDS = 1.0, 8.0
#: Most scores of one job, however quick they are: adding them to the list takes time.
MOST_SCORES = 2000

NOT_CONNECTED = "Not connected to a cloud machine. Open Cloud settings… to start one."
CONNECTION_LOST = "The machine was stopped or can't be reached."


class JobRanking:
    """Makes one of Orange's ranking dialogs (``VizRankDialogAttrs``) score on the machine:
    a mixin, before Orange's class (see the module's documentation)."""

    #: Which combinations usually have no score, for the user.
    SKIPPED = "{:,} combinations have too many values to be drawn."

    def __init__(self, parent: Any, *args: Any, **kwargs: Any):
        super().__init__(parent, *args, **kwargs)
        #: The cloud table whose columns are combined.
        self.table = parent.data
        #: The columns in the order that the machine combines them, once it has said so.
        self._columns: list[int] | None = None
        #: How many combinations have no score.
        self.n_skipped = 0
        #: Why some of them have none for another reason than :attr:`SKIPPED`, and how many.
        self.failed: Counter[str] = Counter()
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.layout().addWidget(self.message)
        self._show("")

    def job_params(self) -> dict[str, Any]:
        """The plot's own :class:`PlotScoresParams`. Override."""
        raise NotImplementedError

    def score_attributes(self) -> list[Variable]:
        """The columns to combine. Orange orders them here; the machine does it, with its
        first scores. Until then only their number counts."""
        return [var for var in self.attrs if var is not self.attr_color]

    def bar_length(self, score: float) -> float:
        """The bars of p-values (Orange's Sieve Diagram has none for the smallest, 0)."""
        if score > 1:  # there is no test
            return 0
        return 1 if score <= 0 else min(1, -math.log10(score) / 50)

    def _show(self, text: str) -> None:
        self.message.setText(text)
        self.message.setVisible(bool(text))

    def _left_out(self) -> list[str]:
        """What the ranking doesn't have, and why, as sentences."""
        skipped = self.n_skipped - self.failed.total()
        left_out = [self.SKIPPED.format(skipped)] if skipped else []
        for reason, n in self.failed.items():
            left_out.append(f"Not scored: {n:,} ({reason.rstrip('.')}).")
        return left_out

    # ------------------------------------------------------------------
    # Running

    def prepare_run(self) -> None:
        self.n_skipped, self.failed = 0, Counter()
        super().prepare_run()

    def start_computation(self) -> None:
        """Score the combinations that have no scores yet."""
        viewer = self.parent()
        if not viewer.session.is_connected:
            self._show(NOT_CONNECTED)
            return
        #: What the thread needs, taken here: the machine may change meanwhile.
        self._client, self._handle = viewer.session.client, viewer.session.handle
        super().start_computation()
        if self.task is not None:  # else there is nothing left to score
            self._show("")
            viewer.end_before_closing(self.task)

    def pause_computation(self, new_state: int = RunState.Paused) -> None:
        """Stop scoring; the combinations of the cancelled job come first later."""
        if self.run_state.state == RunState.Running:
            self._show(" ".join(self._left_out()))
        super().pause_computation(new_state)

    def shutdown(self) -> None:
        """Stop scoring for good, without waiting for the machine (the viewer does, for a
        moment, when it is closed)."""
        self.cancel()

    def connection_lost(self) -> None:
        """Pause when the machine is gone."""
        if self.run_state.state == RunState.Running:
            self.pause_computation()
            self._show(CONNECTION_LOST)

    def run_vizrank(
        self, _: Any, scores: list[float], __: Any, completed: int, state: TaskState
    ) -> Result:
        """Instead of Orange's loop over ``compute_score``: runs jobs until every
        combination has its score, and hands on their scores after each (worker thread)."""
        task = CloudTask(self._client, state, self._handle and self._handle.machine_id)
        combinations = islice(self.state_generator(), completed, None)
        columns, n_skipped, seconds = self._columns, self.n_skipped, FIRST_SECONDS
        scores, failed = list(scores), self.failed
        while True:
            with self._client.giving_up_when(task.is_cancelled):
                job = partial(self._score_some, columns=columns, first=completed, seconds=seconds)
                values = run_again_if_gone(job, task)
            columns, seconds = values["columns"], min(2 * seconds, MOST_SECONDS)
            queue = _ranked(values["scores"], combinations, scores)
            completed += len(values["scores"])
            n_skipped += values["scores"].count(None)
            failed = failed + Counter(values["failed"])
            result = Result(
                queue=queue, scores=list(scores), completed_states=completed,
                columns=columns, n_skipped=n_skipped, failed=failed, jobs=task.job_results,
                most_rows=task.most_rows,
            )  # fmt: skip
            task.job_results = []
            if completed >= values["total"] or not values["scores"]:
                return result
            task.send_partial(result)

    def _score_some(
        self, task: CloudTask, columns: list[int] | None, first: int, seconds: float
    ) -> dict[str, Any]:
        """The values of a job that scores the combinations from ``first`` on."""
        domain = self.table.domain
        params = PlotScoresParams(
            columns=columns or [domain.index(var) for var in self.score_attributes()],
            first=first, seconds=seconds, limit=MOST_SCORES, **self.job_params(),
        )  # fmt: skip
        if columns is not None:
            params.sort = False
        table_id = task.resolve(self.table, share=0)  # the bar shows the scored combinations
        job = task.client.submit_job(
            JobKind.SCORE_PLOTS, inputs={"data": table_id}, params=params.model_dump()
        )
        # The job's progress counts all combinations, with those of the jobs before.
        return task.wait_for_job(job, of_whole_task=True).values

    # ------------------------------------------------------------------
    # Results (GUI thread)

    def _connect_signals(self, state: TaskState) -> None:
        super()._connect_signals(state)
        state.status_changed.connect(self._show)
        state.progress_changed.connect(self.progressBarSet)

    def _disconnect_signals(self, state: TaskState) -> None:
        super()._disconnect_signals(state)
        state.status_changed.disconnect(self._show)
        state.progress_changed.disconnect(self.progressBarSet)

    def on_partial_result(self, result: Result) -> None:
        """Add a job's scores to the ranking."""
        viewer = self.parent()
        viewer.session.record_jobs(self._handle, result.jobs)
        viewer.session.usage.count_result(type(viewer), result.most_rows)
        self.n_skipped, self.failed = result.n_skipped, result.failed
        if result.columns != self._columns:
            self._columns = result.columns
            self._attr_order = [self.table.domain[index] for index in result.columns]
        super().on_partial_result(result)

    def _update_model(self) -> None:
        super()._update_model()
        extra = self.rank_model.rowCount() - MAX_LISTED
        if extra > 0:
            self.rank_model.removeRows(MAX_LISTED, extra)

    def on_done(self, result: Result) -> None:
        """Add the last job's scores, and say which combinations aren't listed."""
        self.on_partial_result(result)
        super().on_done(result)
        left_out = self._left_out()
        if result.completed_states - self.n_skipped > MAX_LISTED:
            left_out.append(f"The list has the best {MAX_LISTED:,} combinations.")
        self._show(" ".join(left_out))

    def on_exception(self, ex: Exception) -> None:
        """Say what went wrong. "Continue" tries again, from the last scores on."""
        log.error("Scoring stopped: %s", ex, exc_info=ex)
        if isinstance(ex, CloudError):
            self.parent().session.usage.count_error(ex.code)
        self.progressBarFinished()
        self.set_run_state(RunState.Paused)
        self._show(getattr(ex, "message", "") or str(ex) or type(ex).__name__)

    def auto_select(self, attrs: list[Variable]) -> None:
        """Select the combination that the user chose in the viewer, if it is listed. (With
        a filter, Orange's dialogs would select, and show, another one.)"""
        self.rank_table.selectionModel().clear()
        for row in range(self.rank_model.rowCount()):
            index = self.rank_model.index(row, 0)
            if list(index.data(self._AttrRole)) == list(attrs):
                shown = self.model_proxy.mapFromSource(index)
                if shown.isValid():
                    self.rank_table.selectRow(shown.row())
                    self.rank_table.scrollTo(shown)
                return


def _ranked(new: list[float | None], combinations: Iterator[Any], scores: list[float]) -> Queue:
    """Put the ``new`` scores of the next ``combinations`` into the sorted ``scores``, as
    Orange does (of equal ones, the later comes first): where each goes, for the dialog."""
    queue: Queue = Queue()
    for score, combination in zip(new, combinations, strict=False):
        if score is None:
            continue
        position = bisect_left(scores, score)
        if position < MAX_LISTED:
            scores.insert(position, score)
            del scores[MAX_LISTED:]
            queue.put_nowait(QueuedScore(position=position, score=score, state=combination))
    return queue


class RankingViewer:
    """A mixin for a Cloud viewer with a ranking dialog, before its other base classes."""

    def onDeleteWidget(self) -> None:
        # First, so that the base class waits for the dialog's job to be cancelled.
        self.shutdown_vizrank()
        super().onDeleteWidget()

    def _on_session_disconnected(self) -> None:
        if self.vizrank_dialog is not None:
            self.vizrank_dialog.connection_lost()
        super()._on_session_disconnected()
