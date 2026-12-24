"""Cloud Radviz: Orange's Radviz for a cloud table.

The anchors of the chosen columns are on a circle, and each pulls a row with the strength
of its value there, from 0 for the column's lowest value to 1 for its highest: the row is at
the mean of the anchors, weighted by these (:mod:`.projections`). The machine finds the
lowest and highest values, of all rows without missing ones. "Suggest features" ranks
combinations of columns by how well the nearest rows in their plots predict the colour,
scored on all rows by the machine.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import chain
from typing import Any

import numpy as np
from Orange.data import Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting, SettingProvider
from Orange.widgets.utils.plot import variables_selection
from Orange.widgets.utils.plot.owplotgui import VariableSelectionModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owradviz import RadvizVizRank
from Orange.widgets.visualize.utils.vizrank import RunState, VizRankMixin
from Orange.widgets.widget import Msg

from orangecontrib.cloud.protocol.jobs import ProjectParams
from orangecontrib.cloud.protocol.projections import Projection
from orangecontrib.cloud.widgets.base import CloudTask
from orangecontrib.cloud.widgets.projection_graph import RadvizGraph
from orangecontrib.cloud.widgets.projections import (
    Finder,
    OWCloudProjectionWidget,
    ProjectionRanking,
    run_project_job,
    two_valued,
)
from orangecontrib.cloud.widgets.vizrank import RankingViewer

__all__ = ["CloudRadvizRank", "OWCloudRadviz"]

#: The most columns, and those of new data, as in Orange.
MOST_COLUMNS, FIRST_COLUMNS = 20, 5


class CloudRadvizRank(ProjectionRanking, RadvizVizRank):
    """ "Suggest features", with the scores from the machine."""

    plot = "radviz"


class OWCloudRadviz(RankingViewer, OWCloudProjectionWidget, VizRankMixin(CloudRadvizRank)):
    """The Radviz projection of all rows of a cloud table."""

    name = "Cloud Radviz"
    description = (
        "The Radviz projection of a cloud table, in which columns on a circle pull each "
        "row: every point, or the density of all rows."
    )
    icon = "icons/CloudRadviz.svg"
    priority = 69
    keywords = "cloud, radviz, viz, projection"

    class Warning(OWCloudProjectionWidget.Warning):
        removed_vars = Msg("Categorical variables with more than two values are not shown.")
        max_vars_selected = Msg("Maximum number of selected variables reached.")

    GRAPH_CLASS = RadvizGraph
    graph = SettingProvider(RadvizGraph)
    selected_vars = ContextSetting([])
    n_attrs_vizrank = Setting(3)

    def add_feature_controls(self) -> None:
        box = gui.vBox(self.controlArea, box="Features")
        self.model_selected = VariableSelectionModel(self.selected_vars, max_vars=MOST_COLUMNS)
        variables_selection(box, self, self.model_selected)
        self.model_selected.selection_changed.connect(self.refresh)
        box.layout().addWidget(self.vizrank_button("Suggest features"))
        self.vizrankSelectionChanged.connect(self._show_columns)
        self.vizrankRunStateChanged.connect(self._ranking_changed)

    @OWCloudProjectionWidget.Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        super().set_data(data)
        self._prepare_ranking()

    def choose_variables(self, domain: Domain | None) -> None:
        columns = [] if domain is None else [*chain(domain.variables, domain.metas)]
        variables = [var for var in columns if two_valued(var)]
        self.selected_vars[:] = variables[:FIRST_COLUMNS]
        self.model_selected[:] = variables
        self.Warning.removed_vars(shown=len(variables) < sum(var.is_primitive() for var in columns))

    @property
    def effective_variables(self) -> Sequence[Variable]:
        return self.selected_vars

    # ------------------------------------------------------------------
    # The projection

    def refresh(self) -> None:
        self.Warning.max_vars_selected(shown=self.model_selected.is_full())
        super().refresh()

    def finder(self, variables: tuple[Variable, ...]) -> Finder:
        columns = [self.data.domain.index(var) for var in variables]

        def find(task: CloudTask, table_id: str) -> tuple[Projection, None]:
            params = ProjectParams(method="radviz", columns=columns)
            return run_project_job(task, table_id, params).projection, None

        return find

    def coordinate_names(self, n: int) -> list[str]:
        return ["radviz-x", "radviz-y"]

    def anchor_place(self, x: float, y: float) -> tuple[float, float]:
        angle = math.atan2(y, x)
        return math.cos(angle), math.sin(angle)

    def component_rows(self) -> tuple[np.ndarray, list[str]]:
        rows, names = super().component_rows()
        return np.vstack([rows, np.arctan2(rows[1], rows[0])]), [*names, "angle"]

    # ------------------------------------------------------------------
    # "Suggest features"

    def colors_changed(self) -> None:
        super().colors_changed()
        self._prepare_ranking()

    def _prepare_ranking(self) -> None:
        problem, variables = None, list(self.model_selected)
        if self.data is None:
            problem = "No data"
        elif len(variables) <= 3:
            problem = "Not enough variables"
        elif self.attr_color is None:
            problem = "Color is not set."
        if problem is None:
            self.init_vizrank(self.data, variables, self.attr_color, self.n_attrs_vizrank)
        else:
            self.disable_vizrank(problem)

    def _ranking_changed(self, state: int, settings: dict[str, Any]) -> None:
        if state == RunState.Running:
            self.n_attrs_vizrank = settings["n_attrs"]

    def _show_columns(self, columns: Sequence[Variable]) -> None:
        """Show the combination that the user chose in the ranking."""
        if columns:
            self.selected_vars[:] = columns
            self.model_selected.selection_changed.emit()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudRadviz).run()
