"""Cloud Silhouette Plot: Orange's Silhouette Plot for a cloud table.

The machine computes the silhouette of every row, as a new column
(:class:`~orangecontrib.cloud.protocol.recipes.silhouette.SilhouetteColumn`, a step of the
table). The rows of a table with at most :data:`~.plots.MAX_POINTS` rows are drawn as bars,
one for each, and those of a larger one as the outline that the bars would have, from the
number of rows in narrow bins (:mod:`.silhouette`).

The outputs are the table with that column. The selected rows are picked by their
positions, or in a larger table by what the bins are: a range of silhouettes in a cluster.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from AnyQt.QtCore import QSize, Qt
from AnyQt.QtGui import QColor
from Orange.data import DiscreteVariable, Domain, StringVariable, Table, Variable
from Orange.data.filter import FilterContinuous, FilterDiscrete, Values
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.data.cloud_distances import CloudDistances
from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table
from orangecontrib.cloud.protocol.recipes.selection import Mark, RowsAt
from orangecontrib.cloud.protocol.recipes.silhouette import (
    DISTANCES,
    NEED_TWO_CLUSTERS,
    SINGLETONS,
    SilhouetteColumn,
    kind_of,
)
from orangecontrib.cloud.protocol.silhouettes import EXACT_ROWS, SILHOUETTE_NAMES, SIMPLIFIED
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets import owclouddistances  # noqa: F401 - registers the summary
from orangecontrib.cloud.widgets.base import CloudTask
from orangecontrib.cloud.widgets.plots import MAX_GROUPS, MAX_POINTS
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    count_text,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.silhouette import (
    BINS,
    EDGES,
    Profile,
    ProfilePlot,
    RowsPlot,
    SilhouetteView,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult, all_rows

__all__ = ["OWCloudSilhouettePlot"]

#: The color of the bars of all rows together, as in Orange.
ONE_COLOR = (63, 207, 207)
#: Narrower bars have no annotations, as in Orange.
ANNOTATED_WIDTH = 5


@dataclass
class SilhouetteResult(ViewerResult):
    """What a task got from the machine: the ``rows`` of a small table, or the ``stats``
    of a larger one."""

    #: The table with the silhouettes, which are its last meta column.
    scored: RemoteTable = field(kw_only=True)
    cluster: DiscreteVariable = field(kw_only=True)

    @property
    def silhouette(self) -> Variable:
        """The column with the silhouettes."""
        return self.scored.domain.metas[-1]

    @property
    def refused(self) -> str | None:
        """Why the rows have no silhouettes, if they don't."""
        messages = self.scored.messages
        return messages[0] if messages and messages[0] in (NEED_TWO_CLUSTERS, SINGLETONS) else None

    @property
    def mean(self) -> float:
        """The average silhouette."""
        if self.rows is not None:
            return float(np.nanmean(self.rows.get_column(self.silhouette)))
        return self.column("all")["groups"][0]["mean"]

    def profiles(self, grouped: bool) -> list[Profile]:
        """The silhouettes of the rows of each cluster, or of all rows, of a large table."""
        counts = self.column("counts")["counts"]
        name = "groups" if grouped else "all"
        if not grouped:
            counts = counts.sum(axis=1, keepdims=True)
        names = self.cluster.values if grouped else [""]
        colors = self.cluster.colors if grouped else [ONE_COLOR]
        return [
            Profile(
                value, QColor(*color), of_group, box.get("mean", np.nan),
                box.get("min", 0.0), box.get("max", 0.0),
            )
            for value, color, of_group, box in zip(
                names, colors, counts.T, self.column(name)["groups"], strict=True
            )
        ]  # fmt: skip


def _answer(
    task: CloudTask, scored: RemoteTable, cluster: DiscreteVariable, text: Variable | None
) -> SilhouetteResult:
    """What the plot of the table with the silhouettes needs."""
    table_id = task.resolve(scored)
    info = task.client.table_info(table_id)
    silhouette, index = scored.domain.metas[-1], scored.domain.index
    result = SilhouetteResult(info, scored=scored, cluster=cluster)
    if result.refused:
        return result
    if info.n_rows <= MAX_POINTS:
        task.set_status("Fetching the silhouettes")
        columns = [cluster, silhouette]
        if text not in (None, cluster):
            columns.append(text)
        shown = scored.transform(Domain([], metas=columns))
        result.rows = all_rows(task, task.resolve(shown), info.n_rows)
        return result
    task.set_status(f"Counting {info.n_rows:,} rows on the machine")
    of_silhouettes = {"columns": [index(silhouette)]}
    grouped = {**of_silhouettes, "group_by": index(cluster)}
    requests = {
        "counts": StatsRequest(kind=StatsKind.DISTRIBUTION, thresholds=EDGES.tolist(), **grouped),
        "groups": StatsRequest(kind=StatsKind.QUANTILES, **grouped),
        "all": StatsRequest(kind=StatsKind.QUANTILES, **of_silhouettes),
    }
    result.stats = {name: task.client.stats(table_id, r) for name, r in requests.items()}
    return result


class OWCloudSilhouettePlot(OWCloudSelectionViewer):
    """How well each row of a cloud table fits into its cluster."""

    name = "Cloud Silhouette Plot"
    description = (
        "How well each row of a cloud table fits into its cluster, computed for all rows on "
        "the cloud machine."
    )
    icon = "icons/CloudSilhouettePlot.svg"
    priority = 71
    keywords = "cloud silhouette plot, clustering, clusters"

    buttons_area_orientation = Qt.Orientation.Vertical

    class Inputs:
        data = Input(
            "Data", (Table, CloudDistances),
            doc="A cloud table, or distances between the rows of one (Cloud Distances).",
        )  # fmt: skip

    class Error(OWCloudSelectionViewer.Error):
        # As in Orange.
        input_validation_error = Msg("{}")
        no_silhouettes = Msg("{}")

    class Warning(OWCloudSelectionViewer.Warning):
        omitted = Msg("{}")

    class Information(OWCloudSelectionViewer.Information):
        simplified = Msg(
            "More than {:,} rows: these are simplified silhouettes, from the distances to the "
            "clusters' centers instead of those to their rows."
        )
        profiles = Msg(
            f"More than {MAX_POINTS:,} rows: the outline of the bars is drawn, from all rows."
        )

    # Orange's Silhouette Plot's settings, except for the selection.
    distance_idx: int = Setting(0)
    cluster_var = ContextSetting(None)
    annotation_var = ContextSetting(None)
    group_by_cluster: bool = Setting(True)
    bar_size: int = Setting(3)
    #: Up to how many rows the Euclidean silhouettes are exact.
    silhouette_rows: int = Setting(EXACT_ROWS)
    #: The number of rows of the table, to know it again, and the selected rows as ranges of
    #: positions, or in a large table the group and the range of bins of each selection;
    #: ``None`` for no selection.
    selection: tuple[int, list[tuple[int, ...]]] | None = Setting(None, schema_only=True)

    graph_name = "scene"

    Distances = ("Euclidean", "Manhattan", "Cosine")

    def __init__(self):
        super().__init__()
        #: The distances of the input, if it has some.
        self.distances: CloudDistances | None = None
        #: The rows that have a bar: those with a silhouette.
        self.drawn_rows = np.empty(0, dtype=int)
        self._saved_selection = self.selection
        self._add_controls()
        self.selection_label = gui.widgetLabel(self.buttonsArea, count_text(0))
        self.add_send_button()
        self.view = SilhouetteView(self)
        self.scene = self.view.scene()
        self.mainArea.layout().addWidget(self.view)
        self._show_average()

    def _add_controls(self) -> None:
        self.distance_box = gui.widgetBox(self.controlArea, "Distance")
        gui.comboBox(
            self.distance_box, self, "distance_idx", items=self.Distances,
            orientation=Qt.Orientation.Horizontal, callback=self._compute_again,
        )  # fmt: skip
        self.rows_spin = gui.spin(
            self.distance_box, self, "silhouette_rows", 0, 1_000_000, 10_000,
            label="Exact silhouettes up to (rows):", keyboardTracking=False,
            callback=self._compute_again,
        )  # fmt: skip

        box = gui.vBox(self.controlArea, "Grouping")
        self.cluster_model = DomainModel(order=([],))
        self.add_column_choice(box, "cluster_var", self.cluster_model, callback=self._compute_again)
        gui.checkBox(box, self, "group_by_cluster", "Show in groups", callback=self._show_in_groups)

        box = gui.vBox(self.controlArea, "Bars")
        gui.widgetLabel(box, "Bar width:")
        gui.hSlider(
            box, self, "bar_size", minValue=1, maxValue=10, step=1, callback=self._set_bar_width
        )
        gui.widgetLabel(box, "Annotations:")
        self.annotation_model = DomainModel(order=(None, []), placeholder="(None)")
        self.add_column_choice(
            box, "annotation_var", self.annotation_model, callback=self._annotate_again
        )
        self.annotation_note = gui.widgetLabel(gui.indentedBox(box, 5), "")
        gui.rubber(self.controlArea)
        self.average_label = gui.widgetLabel(gui.vBox(self.controlArea, "Info"), "")

    def sizeHint(self) -> QSize:
        """Large enough for the plot with the texts beside it."""
        return super().sizeHint().expandedTo(QSize(940, 800))

    # ------------------------------------------------------------------
    # The data

    @Inputs.data
    def set_data(self, data: Table | CloudDistances | None) -> None:
        """Receive the Data input: a cloud table, or distances between the rows of one."""
        self.Error.input_validation_error.clear()
        self.distances = None
        if isinstance(data, CloudDistances):
            if data.axis == "rows":
                self.distances = data
                data = data.table
            else:
                self.Error.input_validation_error("Input matrix does not have associated data")
                data = None
        self.distance_box.setEnabled(self.distances is None)
        domain = data.domain if is_cloud_table(data) else Domain([])
        columns = [*domain.variables, *domain.metas]
        # In Orange's order, which begins with the features.
        clusters = [var for var in columns if var.is_discrete and len(var.values) >= 2]
        self.cluster_model.order = (clusters,)
        texts = [var for var in columns if isinstance(var, (DiscreteVariable, StringVariable))]
        self.annotation_model.order = (None, texts)
        super().set_data(data)

    def clear_view(self) -> None:
        super().clear_view()
        saved = self._saved_selection
        self._clear_selection()
        self.selection = saved

    def choose_columns(self, domain: Domain) -> None:
        clusters, texts = self.cluster_model.order[0], self.annotation_model.order[1]
        if not clusters:
            self.Error.input_validation_error("Input does not have any suitable labels")
            return
        self.cluster_var = domain.class_var if domain.class_var in clusters else clusters[0]
        self.annotation_var = texts[0] if texts else None

    def _recipe(self) -> SilhouetteColumn:
        """The step that adds the silhouettes."""
        matrix = None if self.distances is None else self.distances.object_id
        distance = DISTANCES[self.distance_idx]
        return SilhouetteColumn(self.cluster_var.name, distance, self.silhouette_rows, matrix)

    def refresh(self, on_done: Callable[[ViewerResult], None] | None = None) -> None:
        """Have the machine compute the silhouettes, and get what is drawn of them."""
        self.rows_spin.setEnabled(DISTANCES[self.distance_idx] == "euclidean")
        self._show_annotation_note()
        if self.data is None or self.cluster_var is None:
            return
        if self.refuse_groups(self.cluster_var, MAX_GROUPS):
            return
        data, distances, recipe = self.data, self.distances, self._recipe()
        cluster, text = self.cluster_var, self.annotation_var

        def work(task: CloudTask) -> SilhouetteResult:
            if distances is not None:
                distances.resolve(task.machine_id)
            scored = task.preprocessed(data, recipe)
            return _answer(task, scored, cluster, text)

        self.fetch(work, on_done or self._show)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        # What was drawn is of other choices than those that are shown now.
        self.result = None
        self.replot()
        self.send_results()

    def _compute_again(self) -> None:
        """Other silhouettes: as in Orange, nothing stays selected."""
        self._clear_selection()
        self._draw_selection()
        self.refresh()

    def _annotate_again(self) -> None:
        if self.up_to_date and self.is_large:
            self._show_annotation_note()  # it has no annotations
        else:
            self.refresh(self._show_annotations if self.up_to_date else self._show)

    def _show(self, result: SilhouetteResult) -> None:
        """Draw a new result, with the workflow's selection if it is of the same rows."""
        saved, self._saved_selection = self._saved_selection or self.selection, None
        self._clear_selection()
        self.replot()
        if saved is not None and self.view.plot is not None and saved[0] == result.info.n_rows:
            self.selection = saved
            self._draw_selection()
            self._keep_selection()

    # ------------------------------------------------------------------
    # Drawing

    @property
    def is_large(self) -> bool:
        """Whether the table has too many rows to draw a bar for each."""
        return self.result is not None and bool(self.result.stats)

    def redraw(self) -> None:
        super().redraw()
        self._show_annotation_note()

    def replot(self) -> None:
        """Draw the last result."""
        result = self.result
        self.view.show_plot(None)
        self._show_messages(result)
        self._show_average()
        self._show_annotation_note()
        if result is None or result.refused or not result.info.n_rows:
            return
        plot = self._profile_plot() if self.is_large else self._rows_plot()
        plot.picked.connect(self._picked)
        self.view.show_plot(plot)

    def _title(self) -> str:
        return SILHOUETTE_NAMES[kind_of(self.result.silhouette)]

    def _rows_plot(self) -> RowsPlot:
        """A bar for each row that has a silhouette."""
        silhouettes = self.result.rows.get_column(self.result.silhouette).astype(float)
        self.drawn_rows = np.flatnonzero(~np.isnan(silhouettes))
        silhouettes = silhouettes[self.drawn_rows]
        plot, cluster = RowsPlot(), self.result.cluster
        plot.setBarHeight(self.bar_size)
        plot.setRowNamesVisible(self.bar_size >= ANNOTATED_WIDTH)
        if self.group_by_cluster:
            labels, names = self._drawn(cluster).astype(int), cluster.values
            plot.setScores(silhouettes, labels, names, cluster.colors)
        else:
            names, labels = [""], np.zeros(len(silhouettes), dtype=int)
            plot.setScores(silhouettes, labels, names, np.array([ONE_COLOR]))
        plot.set_title(self._title(), len(names))
        plot.setRowNames(self._annotations())
        return plot

    def _profile_plot(self) -> ProfilePlot:
        plot = ProfilePlot(self.result.profiles(self.group_by_cluster), self._title())
        plot.set_bar_width(self.bar_size)
        return plot

    def _drawn(self, var: Variable) -> np.ndarray:
        """The values of the rows that have a bar."""
        return self.result.rows.get_column(var)[self.drawn_rows]

    def _annotations(self) -> list[str] | None:
        var = self.annotation_var
        return None if var is None else [var.str_val(value) for value in self._drawn(var)]

    def _show_annotations(self, _: SilhouetteResult) -> None:
        """Change only the annotations of what is drawn."""
        if isinstance(self.view.plot, RowsPlot):
            self.view.plot.setRowNames(self._annotations())

    def _set_bar_width(self) -> None:
        plot = self.view.plot
        if isinstance(plot, ProfilePlot):
            plot.set_bar_width(self.bar_size)
        elif plot is not None:
            plot.setBarHeight(self.bar_size)
            plot.setRowNamesVisible(self.bar_size >= ANNOTATED_WIDTH)
        self._show_annotation_note()

    def _show_in_groups(self) -> None:
        self._clear_selection()
        self.redraw()
        self.commit.deferred()

    def _show_annotation_note(self) -> None:
        """Say why there are no annotations."""
        note = ""
        if self.annotation_var is not None:
            if self.is_large:
                note = f"(only up to {MAX_POINTS:,} rows)"
            elif self.bar_size < ANNOTATED_WIDTH:
                note = "(increase the width to show)"
        self.annotation_note.setText(note)

    def _show_messages(self, result: SilhouetteResult | None) -> None:
        """Say what the machine left out, and what is drawn."""
        refused = None if result is None else result.refused
        self.Error.no_silhouettes(refused, shown=refused is not None)
        omitted = () if result is None or refused else result.scored.messages
        self.Warning.omitted("\n".join(omitted), shown=bool(omitted))
        simplified = result is not None and kind_of(result.silhouette) == SIMPLIFIED
        self.Information.simplified(self.silhouette_rows, shown=simplified and not refused)
        self.Information.profiles(shown=self.is_large)

    def _show_average(self) -> None:
        name, value = "Silhouette", "N/A"  # as in Orange
        if self.result is not None and not self.result.refused and self.result.info.n_rows:
            value = f"{self.result.mean:.4f}"
            if kind_of(self.result.silhouette) == SIMPLIFIED:
                name = "simplified silhouette"
        self.average_label.setText(f"Average {name}: {value}")

    # ------------------------------------------------------------------
    # Selection

    def _clear_selection(self) -> None:
        self.selection = None
        self.selection_label.setText(count_text(0))

    def _picked(self) -> None:
        """The user changed the selection."""
        if self.up_to_date:
            self._keep_selection()
            self.commit.deferred()
        else:  # the machine computes other silhouettes than these
            self._draw_selection()

    def _keep_selection(self) -> None:
        """Keep the selection as plain values, and say how many rows it has."""
        plot = self.view.plot
        if isinstance(plot, ProfilePlot):
            ranges = [
                (group, *of_group)
                for group, bins in enumerate(plot.selected)
                for of_group in to_ranges(np.flatnonzero(bins))
            ]
        else:
            ranges = to_ranges(self.drawn_rows[plot.selection()])
        self.selection = (self.result.info.n_rows, ranges) if ranges else None
        self.selection_label.setText(count_text(self.n_selected))

    def _draw_selection(self) -> None:
        """Show the selection in the plot."""
        plot, ranges = self.view.plot, [] if self.selection is None else self.selection[1]
        if isinstance(plot, ProfilePlot):
            selected = np.zeros_like(plot.selected)
            for group, start, stop in ranges:
                selected[group, start:stop] = True
            plot.select(selected)
        elif plot is not None:
            rows = np.concatenate([np.arange(0), *(np.arange(*bounds) for bounds in ranges)])
            plot.setSelection(np.flatnonzero(np.isin(self.drawn_rows, rows)))

    @property
    def n_selected(self) -> int:
        """The number of selected rows."""
        if self.selection is None:
            return 0
        if self.is_large:
            profiles = [item.profile for item in self.view.plot.items]
            return sum(
                int(profiles[group].counts[start:stop].sum())
                for group, start, stop in self.selection[1]
            )
        return sum(stop - start for start, stop in self.selection[1])

    # ------------------------------------------------------------------
    # Outputs

    def _marks(self) -> list[Mark]:
        """The selected rows: at their positions, or in a cluster by their silhouettes."""
        if self.selection is None:
            return []
        if not self.is_large:
            return [(1, RowsAt(self.selection[1]))]
        return [(1, self._in_bins(*selected)) for selected in self.selection[1]]

    def _in_bins(self, group: int, start: int, stop: int) -> Values:
        """The rows of a group whose silhouettes are in the bins ``start`` to before
        ``stop``: exactly those that the machine counted there."""
        high = EDGES[stop] if stop == BINS else np.nextafter(EDGES[stop], -1)
        between = FilterContinuous.Between
        silhouettes = FilterContinuous(
            self.result.silhouette, between, float(EDGES[start]), float(high)
        )
        if not self.group_by_cluster:
            return Values([silhouettes])
        return Values([FilterDiscrete(self.result.cluster, (group,)), silhouettes])

    def selected_table(self) -> Table | None:
        if self.result is None or self.selection is None:
            return None
        return selected_rows(self.result.scored, self._marks(), n_rows=self.n_selected)

    def annotated_table(self) -> Table | None:
        if self.result is None:
            return None
        return annotated_rows(self.result.scored, [annotation(self._marks())])

    def send_report(self) -> None:
        """Report the plot, as Orange's Silhouette Plot does."""
        if self.result is None:
            return
        self.report_plot()
        distance = self.Distances[self.distance_idx]
        if self.distances is not None:
            distance = self.distances.metric
        caption = (
            f"{self._title()} plot ({distance} distance), clustered by '{self.result.cluster.name}'"
        )
        plot, annotated = self.view.plot, self.annotation_var is not None
        if annotated and isinstance(plot, RowsPlot) and plot.rowNamesVisible():
            caption += f", annotated with '{self.annotation_var.name}'"
        self.report_caption(caption)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudSilhouettePlot).run()
