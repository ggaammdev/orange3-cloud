"""What Cloud Linear Projection, Cloud Radviz and Cloud FreeViz share.

A projection puts each row of a cloud table at a place in the plane, from its values in
some columns, whose *anchors* the plot shows. The machine finds the projection on all rows
(the ``project`` job), as a few numbers
(:class:`~orangecontrib.cloud.protocol.projections.Projection`). From these

* a table of at most :data:`~.plots.MAX_POINTS` rows is projected here, and every row is
  drawn as a point, as in Orange;
* the rows of a larger one are counted on a grid by the machine (``histogram2d``), and
  their density is drawn.

The plots are Orange's own (:mod:`.projection_graph`). Moving an anchor changes the
numbers: the points follow the mouse, and a density is counted again when it is let go.

**Outputs.** The cloud table with the coordinates as new meta columns, a step that has the
projection's numbers, and the selected rows (:mod:`.point_selection`). A rectangle on a
density has the numbers of the projection that it was drawn on, so its rows stay selected
when the plot shows another one. "Components" is a small local table: where the anchors are.

**Rankings.** :class:`ProjectionRanking` makes "Suggest Features" score on the machine.

Writing one: a subclass of :class:`OWCloudProjectionWidget` with its graph, its columns
(:meth:`~OWCloudProjectionWidget.choose_variables`, ``effective_variables``), how to find
its projection (:meth:`~OWCloudProjectionWidget.finder`), and how to scale it for the plot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from AnyQt.QtCore import QRectF, QSize, Qt
from Orange.data import Domain, StringVariable, Table, Variable
from Orange.data.util import get_unique_names
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.plot import OWPlotGUI, variables_selection
from Orange.widgets.utils.plot.owplotgui import VariableSelectionModel
from Orange.widgets.visualize.owscatterplotgraph import MAX_COLORS
from Orange.widgets.visualize.utils.vizrank import RunState
from Orange.widgets.visualize.utils.widget import OWProjectionWidgetBase
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, recorded
from orangecontrib.cloud.protocol.jobs import JobKind, ProjectParams, ProjectResult
from orangecontrib.cloud.protocol.projections import Extent, Projection, extent
from orangecontrib.cloud.protocol.recipes.projected import (
    InProjection,
    ProjectedColumns,
    column_names,
)
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest, TableInfo
from orangecontrib.cloud.widgets.plots import MAX_GROUPS, MAX_POINTS
from orangecontrib.cloud.widgets.point_selection import OWCloudPointsViewer, Rectangle
from orangecontrib.cloud.widgets.projection_graph import frequent_values
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import ViewerResult, all_rows
from orangecontrib.cloud.widgets.vizrank import JobRanking, RankingViewer

__all__ = [
    "ChosenColumns",
    "Finder",
    "OWCloudProjectionWidget",
    "ProjectionRanking",
    "ProjectionResult",
    "Question",
    "run_project_job",
    "two_valued",
]

ONLY_FOR_POINTS = f"For points: tables of at most {MAX_POINTS:,} rows, of which every one is drawn."


@dataclass
class ProjectionResult(ViewerResult):
    """What the machine found and counted."""

    variables: tuple[Variable, ...] = ()  #: the projected columns
    projection: Projection | None = None
    #: What else the widget wanted to know, or needs to go on.
    more: Any = None


@dataclass(frozen=True)
class Question:
    """What a task asks the machine for, taken from the widget when the task starts."""

    data: RemoteTable
    variables: tuple[Variable, ...]
    #: The options of the density (:class:`StatsRequest`).
    density: dict[str, Any]
    selection: dict[str, StatsRequest]
    #: The rows of a small table, if they are here.
    rows: Table | None
    #: Whether the colour has too many values for a density.
    too_many_colors: bool

    @property
    def columns(self) -> list[int]:
        """The indices of the projected columns."""
        return [self.data.domain.index(var) for var in self.variables]

    def answer(
        self, task: CloudTask, table_id: str, info: TableInfo, projection: Projection
    ) -> ProjectionResult:
        """What the plot of the table's ``projection`` needs."""
        stats = {name: task.client.stats(table_id, r) for name, r in self.selection.items()}
        rows = self.rows
        if info.n_rows > MAX_POINTS:
            if self.too_many_colors:  # the widget says so
                return ProjectionResult(info, stats, None, self.variables, projection)
            task.set_status(f"Counting {info.n_rows:,} rows on the machine")
            request = StatsRequest(
                kind=StatsKind.HISTOGRAM2D,
                columns=self.columns,
                projection=projection,
                **self.density,
            )
            stats["density"] = task.client.stats(table_id, request)
        elif rows is None:
            task.set_status("Fetching the rows")
            rows = all_rows(task, table_id, info.n_rows)
        return ProjectionResult(info, stats, rows, self.variables, projection)


#: Finds a projection of the table with this ID, in a task, and gives what goes into
#: :attr:`ProjectionResult.more`.
Finder = Callable[[CloudTask, str], tuple[Projection, Any]]


def run_project_job(
    task: CloudTask, table_id: str, params: ProjectParams, progress: float | None = None
) -> ProjectResult:
    """Run a ``project`` job. One of many leaves the progress bar at ``progress`` (0 to 1)."""
    result = task.run_job(
        JobKind.PROJECT,
        inputs={"data": table_id},
        params=params.model_dump(mode="json"),
        progress_range=(0.0, 1.0) if progress is None else (progress, progress),
    )
    return ProjectResult.model_validate(result.values)


def two_valued(var: Variable) -> bool:
    """Whether Radviz and FreeViz can project the column: it is numeric, or categorical
    with two values."""
    return var.is_continuous or (var.is_discrete and len(var.values) == 2)


class OWCloudProjectionWidget(OWCloudPointsViewer, OWProjectionWidgetBase, openclass=True):
    """Base class of the projections (see the module's documentation)."""

    class Outputs(OWCloudPointsViewer.Outputs):
        components = Output("Components", Table, dynamic=False)

    class Error(OWCloudPointsViewer.Error):
        no_valid_data = Msg("No projection due to no valid data")

    class Warning(OWCloudPointsViewer.Warning):
        too_many_labels = Msg("Too many labels to show (zoom in or label only selected)")

    #: The widget's graph, a class of :mod:`.projection_graph`. Subclasses also have it as
    #: ``graph = SettingProvider(...)``, for its settings.
    GRAPH_CLASS: Any = None
    graph_name = "graph.plot_widget.plotItem"
    buttons_area_orientation = Qt.Orientation.Vertical
    resolution = Setting(100)

    def __init__(self):
        super().__init__()
        #: The projection that is drawn: the last result's, or with moved anchors.
        self.projection: Projection | None = None
        #: Whether it isn't that of the chosen columns and options any more.
        self._outdated = True
        self.extent: Extent | None = None
        #: The points' coordinates in the plot, of the rows that have a place.
        self._points: tuple[np.ndarray, np.ndarray] | None = None
        #: What "Components" sent last.
        self._sent_components: Any = ()
        box = gui.vBox(self.mainArea, True, margin=0)
        self.graph = self.GRAPH_CLASS(self, box)
        box.layout().addWidget(self.graph.plot_widget)
        self.graph.too_many_labels.connect(
            lambda too_many: self.Warning.too_many_labels(shown=too_many)
        )
        self.graph.view_box.moved.connect(self._anchor_moved)
        self.graph.view_box.finished.connect(self._anchor_dropped)
        self.add_feature_controls()
        self._add_plot_controls()

    def _add_plot_controls(self) -> None:
        self.gui = OWPlotGUI(self)
        self.gui.point_properties_box(self.controlArea)
        self.effects_box = self.gui.effects_box(self.controlArea)
        self.gui.plot_properties_box(self.controlArea)
        gui.spin(
            self.controlArea, self, "resolution", 20, 400, step=10, label="Density grid:",
            callback=self.view_changed, keyboardTracking=False,
        )  # fmt: skip
        gui.rubber(self.controlArea)
        for name in ("attr_color", "attr_shape", "attr_size", "attr_label"):
            self._column_models[name] = getattr(self.controls, name).model()
        plot, own = self.controls.graph, self.controls
        self._point_controls = [
            own.attr_shape, own.attr_size, own.attr_label, plot.label_only_selected,
            plot.point_width, plot.alpha_value, plot.jitter_size,
        ]  # fmt: skip
        if hasattr(self, "cb_aggregate_points"):  # not in Orange 3.39
            self._point_controls.append(self.cb_aggregate_points)
        self.gui.box_zoom_select(self.buttonsArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, "No rows selected")
        self.add_send_button()

    def add_radius_slider(self) -> None:
        """Add Orange's slider that hides the anchors near the middle."""
        self.gui.add_control(
            self.effects_box, gui.hSlider, "Hide radius:", master=self.graph,
            value="hide_radius", minValue=0, maxValue=100, step=10, createLabel=False,
            callback=self.graph.update_radius,
        )  # fmt: skip

    def sizeHint(self) -> QSize:
        """Orange's, and room for the Cloud box: the controls scroll if there are more."""
        return QSize(1132, 780)

    def onDeleteWidget(self) -> None:
        self.graph.color_regions.shut_down()
        super().onDeleteWidget()

    # ------------------------------------------------------------------
    # The widget's part. Override.

    def add_feature_controls(self) -> None:
        """Add the controls for the columns, above those of the plot."""

    def choose_variables(self, domain: Domain | None) -> None:
        """Offer the columns of a new table, and choose the first ones."""

    @property
    def effective_variables(self) -> Sequence[Variable]:
        """The columns to project."""
        raise NotImplementedError

    def finder(self, variables: tuple[Variable, ...]) -> Finder:
        """How a task finds the projection of ``variables`` (taken from the widget now)."""
        raise NotImplementedError

    def coordinate_names(self, n: int) -> list[str]:
        """What Orange calls the ``n`` coordinates."""
        raise NotImplementedError

    def plot_scale(self, extent: Extent) -> tuple[Any, Any]:
        """What the plot takes off from x and y, and what it divides them by."""
        return (0.0, 0.0), (1.0, 1.0)

    def can_move_anchors(self) -> bool:
        """Whether the user can move the anchors now."""
        return not self._outdated

    def anchor_place(self, x: float, y: float) -> tuple[float, float]:
        """Where an anchor goes that the user moves to a place."""
        return x, y

    # ------------------------------------------------------------------
    # Columns

    def choose_columns(self, domain: Domain) -> None:
        self.attr_color = domain.class_var
        self.choose_variables(domain)

    def clear_view(self) -> None:
        super().clear_view()
        self.projection = None
        self.Error.no_valid_data.clear()
        self.choose_variables(None)

    # ------------------------------------------------------------------
    # From the machine

    def refresh(self) -> None:
        """Find the projection of the chosen columns, and draw it."""
        self._outdated = True
        self.ask(None)

    def on_cloud_connected(self) -> None:
        """Go on with the same projection, also one whose anchors were moved."""
        if self.waits_for_machine and self.data is not None:
            self.ask(self.projection)

    def view_changed(self) -> None:
        """Something of the density has changed: count it again, with the same projection."""
        if self.result is not None and self.result.rows is None:
            self.ask(self.projection)

    def ask(self, projection: Projection | None) -> None:
        """Ask the machine for what the plot of a ``projection`` needs. For ``None``, or if
        an answer about other columns hasn't come yet, also to find it."""
        variables = tuple(self.effective_variables) if self.data is not None else ()
        if not variables or self._too_many_colors(self.data.ref.n_rows):
            self.show_nothing()
            return
        question = self.question(variables)
        find = self.finder(variables) if projection is None or self._outdated else None

        def work(task: CloudTask) -> ProjectionResult:
            table_id = task.resolve(question.data)
            info = task.client.table_info(table_id)
            found, more = (projection, None) if find is None else find(task, table_id)
            result = question.answer(task, table_id, info, found)
            result.more = more
            return result

        self.fetch(work, self.show_result)

    def question(self, variables: tuple[Variable, ...]) -> Question:
        """What to ask the machine for with the current choices."""
        color = self.attr_color
        index = None if color is None else self.data.domain.index(color)
        name = "mean_of" if color is not None and color.is_continuous else "group_by"
        return Question(
            data=self.data,
            variables=variables,
            density={"grid": self.resolution, name: index},
            selection=self.selection_requests(),
            rows=None if self.result is None else self.result.rows,
            too_many_colors=color is not None and color.is_discrete
            and len(color.values) > MAX_GROUPS,
        )  # fmt: skip

    def _too_many_colors(self, n_rows: int | None) -> bool:
        """Whether the density of this many rows (``None``: not known yet) would have counts
        for too many colours, which an error then says. Of points, the legend shows the
        frequent values, as in Orange."""
        color = self.attr_color
        counted = n_rows is not None and n_rows > MAX_POINTS
        counted = counted and color is not None and color.is_discrete
        return self.refuse_groups(color if counted else None, MAX_GROUPS)

    def show_result(self, result: ProjectionResult) -> None:
        """Draw a new result."""
        if self._too_many_colors(result.info.n_rows):
            return
        self.projection, self._outdated = result.projection, False
        self.take_selection(result)
        self.replot()

    def show_nothing(self) -> None:
        self.projection = None
        super().show_nothing()

    # ------------------------------------------------------------------
    # Drawing

    @property
    def density(self) -> dict[str, Any] | None:
        """The machine's counts, if the density is drawn."""
        if self.result is None or self.extent is None or self.result.rows is not None:
            return None
        return self.result.stats["density"]

    def replot(self) -> None:
        """Draw the last result: every point, or the density."""
        self._place_rows()
        self.graph.reset_graph()
        if self._points is not None:
            self._show_groups()
        points = self.result is None or self.result.rows is not None
        for control in self._point_controls:
            control.setEnabled(points)
            control.setToolTip("" if points else ONLY_FOR_POINTS)
        self.cb_class_density.setEnabled(self.can_draw_density())
        self.cb_class_density.setToolTip("" if points else ONLY_FOR_POINTS)

    def _place_rows(self) -> None:
        """Project the rows that are here, and find out how far they reach."""
        self.extent = self._points = self.valid_data = None
        result = self.result
        if result is None or self.projection is None:
            return
        if result.rows is not None:
            columns = (result.rows.get_column(var) for var in result.variables)
            x, y = self.projection.plane(columns, len(result.rows))
            self.valid_data = np.isfinite(x) & np.isfinite(y)
            if self.valid_data.any():
                x, y = x[self.valid_data], y[self.valid_data]
                self.extent = extent(x, y)
                self._points = self.to_plot(x, y)
        else:
            self.extent = result.stats["density"].get("extent")
        self.Error.no_valid_data(shown=self.extent is None)

    def to_plot(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates of the projection as those of the plot."""
        shift, scale = self.plot_scale(self.extent)
        return (x - shift[0]) / scale[0], (y - shift[1]) / scale[1]

    def plot_corners(self) -> tuple[Any, Any] | None:
        """The lowest and the highest coordinates of the rows in the plot."""
        if self.extent is None:
            return None
        return self.to_plot(*self.extent.low), self.to_plot(*self.extent.high)

    def color_counts(self) -> np.ndarray:
        """The density's counts for each colour of the legend: rare values are together."""
        counts = self.density["group_counts"]
        shown = frequent_values(counts.sum(axis=(1, 2)), MAX_COLORS)
        if len(shown) == len(counts):
            return counts
        return np.stack([*counts[shown], counts.sum(axis=0) - counts[shown].sum(axis=0)])

    # What Orange's graph and OWProjectionWidgetBase ask for

    def get_coordinates_data(self) -> tuple[Any, Any]:
        """The points; none for a density."""
        return self._points or (None, None)

    def get_anchors(self) -> tuple[Any, Any]:
        """The places of the anchors and their columns' names."""
        if self.projection is None or self.result is None:
            return None, None
        return self.projection.anchors, [var.name for var in self.result.variables]

    def get_column(
        self,
        attr: Variable | None,
        filter_valid: bool = True,
        max_categories: int | None = None,
        return_labels: bool = False,
    ) -> Any:
        """A column of the drawn points, or the values of the colour that the legend shows, as
        Orange's."""
        if self._points is not None:
            drawn = SimpleNamespace(data=self.result.rows, valid_data=self.valid_data)
            return OWProjectionWidgetBase.get_column(
                drawn, attr, filter_valid, max_categories, return_labels
            )
        if not return_labels or self.density is None:
            return None
        counts = self.density["group_counts"].sum(axis=(1, 2))
        shown = frequent_values(counts, max_categories or len(counts))
        if len(shown) == len(counts):
            return attr.values
        return [*(attr.values[i] for i in shown), "Other"]

    def get_shape_labels(self) -> Any:
        """The values that the legend shows with shapes."""
        return None if self._points is None else super().get_shape_labels()

    def get_label_data(self, formatter: Callable[[Any], str] | None = None) -> Any:
        """The points' labels."""
        return None if self._points is None else super().get_label_data(formatter)

    def _point_tooltip(self, point_id: int, skip_attrs: Sequence[Variable] = ()) -> str:
        drawn = SimpleNamespace(data=self.result.rows)
        return OWProjectionWidgetBase._point_tooltip(drawn, point_id, skip_attrs)

    def can_draw_density(self) -> bool:
        """Whether "Show color regions" can colour the regions between the points."""
        return self._points is not None and len(self._points[0]) > 1 and self.attr_color is not None

    def colors_changed(self) -> None:
        """The user chose another colour."""
        if self.data is None:
            return
        if self._points is None:
            self.ask(self.projection)
            return
        self.graph.update_colors()
        self.cb_class_density.setEnabled(self.can_draw_density())

    # ------------------------------------------------------------------
    # Moving the anchors

    def _anchor_moved(self, index: int, x: float, y: float) -> None:
        anchors = self.projection.anchors
        anchors[index] = self.anchor_place(x, y)
        self.projection = self.projection.with_anchors(anchors)
        if self._points is None:
            self.graph.update_anchors()
        else:
            self._place_rows()
            self.graph.update_coordinates()

    def _anchor_dropped(self, index: int, x: float, y: float) -> None:
        self._anchor_moved(index, x, y)
        if self._points is None:
            self.ask(self.projection)
        else:
            self.commit.deferred()

    # ------------------------------------------------------------------
    # Selection (a rectangle has the names of the projected columns, the projection's
    # numbers, and the low and high ends of x and y in its coordinates)

    def select_drawn(self, points: np.ndarray) -> None:
        """Select points by their places among the drawn ones."""
        self.select_points(np.flatnonzero(self.valid_data)[points])

    def select_in_density(self, rectangle: QRectF) -> None:
        """Select the rows in a rectangle of the plot."""
        if not self.up_to_date:
            return
        shift, scale = self.plot_scale(self.extent)
        low, high = (
            (float(corner.x() * scale[0] + shift[0]), float(corner.y() * scale[1] + shift[1]))
            for corner in (rectangle.topLeft(), rectangle.bottomRight())
        )
        names = tuple(var.name for var in self.result.variables)
        self.select_rectangle(names, astuple(self.projection), low, high)

    def count_selection(self) -> None:
        self.ask(self.projection)

    def show_selection(self) -> None:
        if self._points is not None:
            self._show_groups()
        elif self.up_to_date:
            self.graph.reset_graph()

    def _show_groups(self) -> None:
        self.graph.show_groups(None if self.groups is None else self.groups[self.valid_data])

    def drawn_rectangles(self) -> list[tuple[int, QRectF]]:
        """The selected rectangles on the projection that is drawn, in the plot."""
        shown = tuple(var.name for var in self.result.variables), self.projection
        rectangles = []
        for group, names, numbers, low, high in self.rectangles:
            if (tuple(names), Projection(*numbers)) == shown:
                (x0, y0), (x1, y1) = self.to_plot(*low), self.to_plot(*high)
                rectangles.append((group, QRectF(x0, y0, x1 - x0, y1 - y0)))
        return rectangles

    def region(self, rectangle: Rectangle) -> Region:
        group, names, numbers, low, high = rectangle
        return Region(
            group=group,
            columns=[self.data.domain.index(name) for name in names],
            projection=Projection(*numbers),
            bounds=[(axis, low[axis], high[axis]) for axis in (0, 1)],
        )

    def rows_within(self, rectangle: Rectangle) -> InProjection:
        _, names, numbers, low, high = rectangle
        variables = [self.data.domain[name] for name in names]
        return InProjection(variables, Projection(*numbers), low, high)

    def has_columns_of(self, domain: Domain, rectangle: Rectangle) -> bool:
        return all(name in domain and domain[name].is_primitive() for name in rectangle[1])

    # ------------------------------------------------------------------
    # Outputs

    def _names(self) -> list[str]:
        """The names of the coordinates among the projected columns."""
        names = self.coordinate_names(len(self.projection.components))
        return get_unique_names(Domain(self.result.variables), names)

    def output_source(self) -> Table:
        """The cloud table with the coordinates."""
        used, domain = Domain(self.result.variables), self.data.domain
        names = column_names(domain, used, self.coordinate_names(len(self.projection.components)))
        recipe = ProjectedColumns(self.result.variables, self.projection, names)
        return recorded(self.data, recipe, recipe.domain(domain), self.result.info.n_rows)

    def component_rows(self) -> tuple[np.ndarray, list[str]]:
        """The rows of "Components", and their names."""
        return np.array(self.projection.components), self._names()

    def send_outputs(self) -> None:
        super().send_outputs()
        if not self.up_to_date and self.result is not None:
            return
        key = None if self.result is None else (self.result.variables, self.projection)
        if key != self._sent_components:
            self._sent_components = key
            self.Outputs.components.send(None if key is None else self._components())

    def _components(self) -> Table:
        variables = self.result.variables
        name = get_unique_names([var.name for var in variables], "component")
        values, names = self.component_rows()
        table = Table.from_numpy(
            Domain(variables, metas=[StringVariable(name)]),
            values,
            metas=np.array(names, dtype=object)[:, None],
        )
        table.name = "components"
        return table


class ChosenColumns(RankingViewer):
    """The columns that the user chooses for a projection, and a ranking of combinations of
    them: a mixin before :class:`OWCloudProjectionWidget`. The widget has the settings
    ``selected_vars`` and ``n_attrs_vizrank``."""

    def add_column_controls(self, most: int | None, ranking: str) -> None:
        """Add the list of the columns, of which at most ``most`` can be chosen, and the
        button ``ranking``."""
        self.features_box = gui.vBox(self.controlArea, box="Features")
        self.model_selected = VariableSelectionModel(self.selected_vars, max_vars=most)
        variables_selection(self.features_box, self, self.model_selected)
        self.model_selected.selection_changed.connect(self.refresh)
        self.features_box.layout().addWidget(self.vizrank_button(ranking))
        self.vizrankSelectionChanged.connect(self._show_columns)
        self.vizrankRunStateChanged.connect(self._ranking_changed)

    @property
    def effective_variables(self) -> Sequence[Variable]:
        """The columns to project."""
        return self.selected_vars

    def nothing_to_choose(self) -> list[str]:
        """Also the projected columns, if there are none."""
        return super().nothing_to_choose() + ([] if self.model_selected else ["selected_vars"])

    def prepare_ranking(self) -> None:
        """Offer the ranking for the present data and choices, or say why not. Override."""
        raise NotImplementedError

    def colors_changed(self) -> None:
        """The user chose another colour, by which the ranking scores."""
        super().colors_changed()
        self.prepare_ranking()

    def _ranking_changed(self, state: int, settings: dict[str, Any]) -> None:
        if state == RunState.Running:
            self.n_attrs_vizrank = settings["n_attrs"]

    def _show_columns(self, columns: Sequence[Variable]) -> None:
        """Show the combination that the user chose in the ranking."""
        if columns:
            self.selected_vars[:] = columns
            self.model_selected.selection_changed.emit()


class ProjectionRanking(JobRanking):
    """ "Suggest Features", with the scores from the machine: a mixin before Orange's dialog."""

    SKIPPED = "{:,} combinations have too few rows with values in all their columns."
    #: The kind of plot of :class:`~orangecontrib.cloud.protocol.jobs.PlotScoresParams`.
    plot = ""

    def bar_length(self, score: float) -> float:
        """As in Orange."""
        return max(0.0, -score)

    def least_columns(self) -> int:
        """The least number of columns in a combination; the most are ``n_attrs``."""
        return 3

    def job_params(self) -> dict[str, Any]:
        return {
            "plot": self.plot,
            "least": self.least_columns(),
            "most": self.n_attrs,
            "color": self.table.domain.index(self.attr_color),
            "sort": True,
        }
