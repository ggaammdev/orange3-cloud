"""Cloud Linear Projection: Orange's Linear Projection for a cloud table.

Each row's place is the sum of its values in the chosen numeric columns, each times the
place of the column's anchor (:mod:`.projections`). The anchors are on a circle, or the
machine finds them on all rows with Orange's linear discriminant analysis (LDA) or
principal component analysis (PCA). "Suggest Features" ranks combinations of columns by how
well their projections separate the colours, scored on all rows by the machine.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain
from typing import Any

import numpy as np
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting, SettingProvider
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owlinearprojection import LinearProjectionVizRank, Placement
from Orange.widgets.visualize.utils.vizrank import VizRankMixin
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.jobs import ProjectParams
from orangecontrib.cloud.protocol.projections import Extent, Projection, circular_anchors
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.projection_graph import LinearProjectionGraph
from orangecontrib.cloud.widgets.projections import (
    ChosenColumns,
    Finder,
    OWCloudProjectionWidget,
    ProjectionRanking,
    ProjectionResult,
    run_project_job,
)
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["CloudLinearProjectionRank", "OWCloudLinearProjection"]

#: The placements, by their method in the jobs.
METHODS = {Placement.Circular: "circular", Placement.LDA: "lda", Placement.PCA: "pca"}


def lda_problem(target: Variable | None, counts: Sequence[int] | None) -> str | None:
    """Why LDA can't use the table's ``target``, in the words of Orange's widget; ``None``
    if it can. ``counts``: how many rows have each of its values, once this is known."""
    if target is None:
        return "Current data has no target variable"
    if not target.is_discrete:
        return f"{target.name} is not categorical"
    if counts is None:
        return None
    values = [value for value, count in zip(target.values, counts, strict=True) if count]
    if not values:
        return f"Data has no defined values for {target.name}"
    if len(values) > 2:
        return None
    number, noun = ("one", "value") if len(values) == 1 else ("two", "values")
    names = " and ".join(f"'{value}'" for value in values)
    return (
        f"Data contains just {number} distinct {noun} ({names}) for '{target.name}'; "
        "at least three are required."
    )


class CloudLinearProjectionRank(ProjectionRanking, LinearProjectionVizRank):
    """ "Suggest Features", with the scores from the machine."""

    plot = "linear_projection"

    def least_columns(self) -> int:
        return self.n_attrs

    def job_params(self) -> dict[str, Any]:
        return {**super().job_params(), "placement": METHODS[self.parent().placement]}


class OWCloudLinearProjection(
    ChosenColumns, OWCloudProjectionWidget, VizRankMixin(CloudLinearProjectionRank)
):
    """Linear projections of all rows of a cloud table."""

    name = "Cloud Linear Projection"
    description = (
        "A linear projection of a cloud table, with the anchors on a circle or from LDA or "
        "PCA of all rows: every point, or the density of all rows."
    )
    icon = "icons/CloudLinearProjection.svg"
    category = sections.VISUALIZE
    priority = 240
    keywords = "cloud, linear projection, pca, lda, dimensionality reduction"

    Projection_name = {
        Placement.Circular: "Circular Placement",
        Placement.LDA: "Linear Discriminant Analysis",
        Placement.PCA: "Principal Component Analysis",
    }

    class Error(OWCloudProjectionWidget.Error):
        no_cont_features = Msg("Plotting requires numeric features")

    class Information(OWCloudProjectionWidget.Information):
        no_lda = Msg("LDA placement is disabled due to unsuitable target.\n{}")

    GRAPH_CLASS = LinearProjectionGraph
    graph = SettingProvider(LinearProjectionGraph)
    placement = Setting(int(Placement.Circular))
    selected_vars = ContextSetting([])
    n_attrs_vizrank = Setting(3)

    def __init__(self):
        #: How many rows have each value of the target, once the machine has said so.
        self._class_counts: list[int] | None = None
        super().__init__()
        self.add_radius_slider()
        self._check_placements()

    def add_feature_controls(self) -> None:
        self.add_column_controls(None, "Suggest Features")
        self.radio_placement = gui.radioButtonsInBox(
            self.features_box, self, "placement",
            btnLabels=[self.Projection_name[x] for x in Placement],
            callback=self._placement_changed,
        )  # fmt: skip

    # ------------------------------------------------------------------
    # The columns and the placement

    @OWCloudProjectionWidget.Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self._class_counts = None
        super().set_data(data)
        self.Error.no_cont_features(
            shown=self.data is not None and not self._numeric(self.data.domain)
        )
        self._check_placements()
        self.prepare_ranking()

    @staticmethod
    def _numeric(domain: Domain | None) -> list[Variable]:
        columns = chain(domain.variables, domain.metas) if domain is not None else ()
        return [var for var in columns if var.is_continuous]

    def choose_variables(self, domain: Domain | None) -> None:
        variables = self._numeric(domain)
        self.selected_vars[:] = variables[:3]
        self.model_selected[:] = variables

    def _placement_changed(self) -> None:
        self._check_placements()
        self.prepare_ranking()
        self.refresh()

    def _check_placements(self) -> None:
        """Offer LDA only if the target is suitable, as Orange does."""
        problem = None
        if self.data is not None:
            problem = lda_problem(self.data.domain.class_var, self._class_counts)
        self.Information.no_lda(problem, shown=problem is not None)
        self.radio_placement.buttons[Placement.LDA].setEnabled(problem is None)
        if problem is not None and self.placement == Placement.LDA:
            self.placement = int(Placement.Circular)
        self.controls.graph.hide_radius.setEnabled(self.placement != Placement.Circular)

    # ------------------------------------------------------------------
    # The projection

    def refresh(self) -> None:
        self._check_placements()
        super().refresh()

    def finder(self, variables: tuple[Variable, ...]) -> Finder:
        domain, target, known = self.data.domain, self.data.domain.class_var, self._class_counts
        placement = self.placement
        columns = [domain.index(var) for var in variables]

        def find(task: CloudTask, table_id: str) -> tuple[Projection, list[int] | None]:
            counts, found = known, placement
            if counts is None and target is not None and target.is_discrete:
                counts = _value_counts(task, table_id, domain.index(target))
            if lda_problem(target, counts) is not None and found == Placement.LDA:
                found = Placement.Circular
            if found == Placement.Circular:
                return Projection.of(circular_anchors(len(columns))), counts
            index = domain.index(target) if found == Placement.LDA else None
            params = ProjectParams(method=METHODS[found], columns=columns, target=index)
            return run_project_job(task, table_id, params).projection, counts

        return find

    def show_result(self, result: ProjectionResult) -> None:
        if result.more is not None:
            self._class_counts = result.more
            self._check_placements()
        super().show_result(result)

    def coordinate_names(self, n: int) -> list[str]:
        prefix = {Placement.Circular: "C-", Placement.LDA: "LD-", Placement.PCA: "PC"}
        ends = ("x", "y") if n == 2 and self.placement != Placement.PCA else ("1", "2")
        return [prefix[self.placement] + end for end in ends[:n]]

    def plot_scale(self, extent: Extent) -> tuple[Any, Any]:
        spans = np.subtract(extent.high, extent.low)
        return extent.mean, np.where(spans == 0, 1.0, spans)

    def can_move_anchors(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # "Suggest Features"

    def prepare_ranking(self) -> None:
        color, problem = self.attr_color, None
        variables = self._numeric(None if self.data is None else self.data.domain)
        if self.data is None:
            problem = "There is no data."
        elif color is None:
            problem = "Color variable has to be selected"
        elif self.placement == Placement.LDA and (color.is_continuous or len(color.values) < 3):
            problem = "LDA needs a categorical color variable with at least three values."
        elif len([var for var in variables if var is not color]) < 3:
            problem = "Not enough available continuous variables"
        if problem is None:
            self.init_vizrank(self.data, variables, color, self.n_attrs_vizrank)
        else:
            self.disable_vizrank(problem)


def _value_counts(task: CloudTask, table_id: str, column: int) -> list[int]:
    """How many rows have each value of a categorical column."""
    request = StatsRequest(kind=StatsKind.DISTRIBUTION, columns=[column])
    stats = task.client.stats(table_id, request)
    return [int(n) for n in next(iter(stats["columns"].values()))["counts"]]


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudLinearProjection).run()
