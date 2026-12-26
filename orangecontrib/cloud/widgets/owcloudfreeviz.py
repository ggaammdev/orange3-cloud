"""Cloud FreeViz: Orange's FreeViz for a cloud table.

FreeViz moves the anchors of a table's features so that rows of the same class come
together and rows of different classes apart, or with a numeric target, rows with other
values (:mod:`.projections`). The machine runs Orange's optimization on all rows, as jobs of
a few seconds: after each, the plot shows where the anchors are, and the next one goes on
from there (``server/ops/project.py``). So "Stop" keeps what there is, and "Resume" goes on,
also from anchors that the user has moved.

In each step, Orange computes the force between each two rows, and refuses more than 10,000
rows. The machine computes them all too up to that many. Of more rows, it computes those
between far groups of rows together, from sums over all their rows, which differs by less
than 0.1 % (``server/ops/pair_forces.py``). The widget says so.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from AnyQt.QtCore import Qt
from AnyQt.QtGui import QFontMetrics
from Orange.data import Domain, Variable
from Orange.projection import FreeViz
from Orange.widgets import gui
from Orange.widgets.settings import Setting, SettingProvider
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owfreeviz import InitType
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.jobs import ProjectParams, ProjectResult
from orangecontrib.cloud.protocol.projections import Extent, Projection
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.projection_graph import FreeVizGraph
from orangecontrib.cloud.widgets.projections import (
    Finder,
    OWCloudProjectionWidget,
    ProjectionResult,
    run_project_job,
    two_valued,
)
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudFreeViz"]

GRAVITY_VALUES = [0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5]
#: Seconds that the first job optimizes, and the later ones at most: each takes twice as
#: long as the one before.
FIRST_SECONDS, MOST_SECONDS = 0.5, 4.0
#: The anchors rest when none has moved farther than this in ten iterations.
REST = 1e-4


def nearness(moved: float | None) -> float:
    """How near the anchors are to rest, for the progress bar, from how far they ``moved`` in
    ten iterations, on a logarithmic scale. It isn't a share of the time: with many rows, they
    can go on moving by little for long."""
    if moved is None:
        return 0.0
    return min(max(math.log(max(moved, REST)) / math.log(REST), 0.0), 0.99)


class OWCloudFreeViz(OWCloudProjectionWidget):
    """The FreeViz projection of all rows of a cloud table."""

    name = "Cloud FreeViz"
    description = (
        "The FreeViz projection of a cloud table, optimized on all rows to separate the "
        "classes: every point, or the density of all rows."
    )
    icon = "icons/CloudFreeViz.svg"
    category = sections.VISUALIZE
    priority = 240
    keywords = "cloud, freeviz, viz, projection"

    class Error(OWCloudProjectionWidget.Error):
        no_class_var = Msg("Data must have a target variable.")
        multiple_class_vars = Msg("Data must have a single target variable.")
        not_enough_features = Msg("At least two features are required.")

    class Warning(OWCloudProjectionWidget.Warning):
        removed_features = Msg("Categorical features with more than two values are not shown.")

    class Information(OWCloudProjectionWidget.Information):
        far_groups = Msg(
            "The forces between far groups of rows are computed together, from all their "
            "rows. They differ by less than 0.1 % from those summed pair by pair."
        )

    GRAPH_CLASS = FreeVizGraph
    graph = SettingProvider(FreeVizGraph)
    initialization = Setting(int(InitType.Circular))
    balance = Setting(False)
    gravity_index = Setting(4)

    def __init__(self):
        #: Where the optimization is, ``None`` before it has begun.
        self._state: ProjectResult | None = None
        #: Whether the task that runs is the optimization.
        self._optimizing = False
        #: Whether it hasn't answered yet for choices that the user made meanwhile.
        self._choices_wait = False
        super().__init__()
        self.add_radius_slider()
        self._show_state()

    def add_feature_controls(self) -> None:
        box = gui.vBox(self.controlArea, box="Optimize", spacing=0)
        gui.comboBox(
            box, self, "initialization", label="Initialization:", items=InitType.items(),
            orientation=Qt.Orientation.Horizontal, callback=self._initialization_changed,
        )  # fmt: skip
        row = gui.hBox(box)
        gui.checkBox(row, self, "balance", "Gravity", callback=self._gravity_changed)
        gui.hSlider(
            row, self, "gravity_index", minValue=0, maxValue=len(GRAVITY_VALUES) - 1,
            callback=self._gravity_dragged, createLabel=False,
        )  # fmt: skip
        self.gravity_label = gui.widgetLabel(row, str(GRAVITY_VALUES[self.gravity_index]))
        metrics = QFontMetrics(self.font())
        self.gravity_label.setFixedWidth(
            max(metrics.horizontalAdvance(str(value)) for value in GRAVITY_VALUES)
        )
        self.gravity_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.run_button = gui.button(box, self, "Start", callback=self._start_or_stop)
        self.iterations_label = gui.widgetLabel(box, "")

    # ------------------------------------------------------------------
    # The columns

    def choose_variables(self, domain: Domain | None) -> None:
        self._state = None
        removed = domain is not None and len(self._features(domain)) < len(domain.attributes)
        self.Warning.removed_features(shown=removed)
        self.Error.no_class_var(shown=domain is not None and not domain.class_vars)
        self.Error.multiple_class_vars(shown=domain is not None and len(domain.class_vars) > 1)
        few = domain is not None and bool(domain.class_var) and len(domain.attributes) < 2
        self.Error.not_enough_features(shown=few)
        self.Information.far_groups.clear()

    @staticmethod
    def _features(domain: Domain) -> list[Variable]:
        return [var for var in domain.attributes if two_valued(var)]

    @property
    def effective_variables(self) -> Sequence[Variable]:
        domain = self.data.domain
        if domain.class_var is None or len(domain.attributes) < 2:
            return []
        return self._features(domain)

    # ------------------------------------------------------------------
    # The first projection

    def finder(self, variables: tuple[Variable, ...]) -> Finder:
        params, start = self._params(variables), None
        if self.initialization == InitType.Random:
            start = FreeViz.init_random(len(variables), 2)

        def find(task: CloudTask, table_id: str) -> tuple[Projection, None]:
            projection = run_project_job(task, table_id, params).projection
            return projection if start is None else projection.with_anchors(start), None

        return find

    def _params(self, variables: Sequence[Variable], **options: Any) -> ProjectParams:
        domain = self.data.domain
        return ProjectParams(
            method="freeviz",
            columns=[domain.index(var) for var in variables],
            target=domain.index(domain.class_var),
            gravity=GRAVITY_VALUES[self.gravity_index] if self.balance else None,
            **options,
        )

    def coordinate_names(self, n: int) -> list[str]:
        return ["freeviz-x", "freeviz-y"]

    def plot_scale(self, extent: Extent) -> tuple[Any, Any]:
        radius = extent.radius or 1.0
        return (0.0, 0.0), (radius, radius)

    def _initialization_changed(self) -> None:
        self._state = None
        if self.is_optimizing:
            self._outdated = True
            self._optimize()
        else:
            self.refresh()

    # ------------------------------------------------------------------
    # Optimizing

    @property
    def is_optimizing(self) -> bool:
        """Whether the machine moves the anchors."""
        return self._optimizing and self.task is not None

    def can_move_anchors(self) -> bool:
        return super().can_move_anchors() and not self.is_optimizing

    def ask(self, projection: Projection | None) -> None:
        """While the machine optimizes, it goes on with the new choices."""
        if self.is_optimizing and projection is not None:
            self._choices_wait = True
            self._optimize()
        else:
            super().ask(projection)

    def _start_or_stop(self) -> None:
        if self.is_optimizing:
            self.cancel()
            if self._outdated:  # no job has begun with the new initialization
                self.refresh()
            elif self._choices_wait:  # nor with a new colour or the like
                self.ask(self.projection)
            else:
                self.up_to_date = True  # with the last job's anchors
                self.commit.deferred()
        else:
            self._optimize()

    def _optimize(self) -> None:
        """Have the machine move the anchors, from where they are, until they rest."""
        variables = tuple(self.effective_variables) if self.data is not None else ()
        if not variables:
            return
        question, params = self.question(variables), self._params(variables)
        find = self.finder(variables) if self._outdated else None
        projection, state = self.projection, self._state

        def work(task: CloudTask) -> ProjectionResult:
            table_id = task.resolve(question.data)
            info = task.client.table_info(table_id)
            start = projection if find is None else find(task, table_id)[0]
            now, seconds = state or ProjectResult(projection=start), FIRST_SECONDS
            while True:
                options = {
                    "start": now.projection, "iteration": now.iteration,
                    "ten_before": now.ten_before, "seconds": seconds,
                }  # fmt: skip
                asked = params.model_copy(update=options)
                last, now = now, run_project_job(task, table_id, asked, nearness(now.moved))
                if now.moved is None:
                    now = now.model_copy(update={"moved": last.moved})
                result = question.answer(task, table_id, info, now.projection)
                result.more = now
                if now.done:
                    return result
                task.send_partial(result)
                seconds = min(2 * seconds, MOST_SECONDS)

        self.fetch(work, self.show_result)
        self._optimizing = self.task is not None
        self._show_state()

    def on_partial_result(self, result: ProjectionResult) -> None:
        """Draw where the anchors are after a job."""
        self.result = result
        self.show_result(result)

    def show_result(self, result: ProjectionResult) -> None:
        self._choices_wait = False
        if result.more is not None:
            self._state = result.more
            self.Information.far_groups(shown=not result.more.every_pair)
        super().show_result(result)
        self._show_state()

    def on_done(self, outcome: Any) -> None:
        self._optimizing = False
        super().on_done(outcome)
        self._show_state()

    def on_exception(self, ex: Exception) -> None:
        self._optimizing = False
        super().on_exception(ex)
        self._show_state()

    def cancel(self) -> None:
        super().cancel()
        self._optimizing = False
        self._show_state()

    def _show_state(self) -> None:
        """What the button does now."""
        if self.is_optimizing:
            text = "Stop"
        else:
            text = "Start" if self._state is None or self._state.done else "Resume"
        self.run_button.setText(text)
        self.iterations_label.setText(self._iterations_text())
        self.run_button.setEnabled(self.projection is not None or self.is_optimizing)

    def _iterations_text(self) -> str:
        if self._state is None:
            return "Not optimized yet"
        iterations = f"{self._state.iteration:,} iterations"
        return iterations + (", the anchors rest" if self._state.done else "")

    def _anchor_moved(self, index: int, x: float, y: float) -> None:
        super()._anchor_moved(index, x, y)
        self._state = None  # the next optimization begins here
        self._show_state()

    def _gravity_dragged(self) -> None:
        self.balance = True
        self._gravity_changed()

    def _gravity_changed(self) -> None:
        """As in Orange: an optimization goes on with the new gravity, also one that has
        ended."""
        self.gravity_label.setText(str(GRAVITY_VALUES[self.gravity_index]))
        if self.is_optimizing or (self._state is not None and self._state.done):
            self._optimize()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudFreeViz).run()
