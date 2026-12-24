"""Cloud Heat Map: Orange's Heat Map for a cloud table.

A small table is drawn row by row. Of a larger one the machine merges the rows by k-means,
from all of them, so that each drawn row is the mean of a cluster, and the widget says how
many rows it stands for. The machine also orders the rows and columns by clustering, and
gives everything that is drawn in one answer (the ``heat_map`` job). What only changes how
it looks (colours, legends, labels, averages) is done here.

The rows of what is selected go on as cloud tables: "Selected Data", in the order in which
they are drawn, and "Data" with the column "Selected".
"""

from __future__ import annotations

import contextlib
from html import escape
from typing import Any

import numpy as np
from AnyQt.QtCore import QSize, Qt
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils import colorpalettes
from Orange.widgets.utils.colorgradientselection import ColorGradientSelection
from Orange.widgets.utils.itemmodels import ContinuousPalettesModel, DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.visualize.owheatmap import color_annotation_data, colorize, split_domain
from Orange.widgets.visualize.utils.heatmap import GradientColorMap, HeatmapGridWidget
from Orange.widgets.widget import Msg

from orangecontrib.cloud.client.errors import CloudError
from orangecontrib.cloud.protocol.heat_map import HeatMap
from orangecontrib.cloud.protocol.jobs import HeatMapParams, JobKind
from orangecontrib.cloud.protocol.pickles import stable_digest
from orangecontrib.cloud.protocol.recipes.row_clusters import InClusters
from orangecontrib.cloud.protocol.recipes.selection import RowsAt, RowsFilter, RowsInOrder
from orangecontrib.cloud.widgets.base import CloudTask
from orangecontrib.cloud.widgets.heat_map import MISSING_NAME, HeatMapView, grid_parts
from orangecontrib.cloud.widgets.plots import MAX_GROUPS, MAX_POINTS
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    count_text,
    recorded,
    to_ranges,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult, column_index

__all__ = ["MAX_PARTS", "MAX_VALUES", "OWCloudHeatMap"]

#: Tables with more values are merged too: 40 MB to fetch and to draw.
MAX_VALUES = 5_000_000
#: At most this many heat maps, one for each group of rows and of columns.
MAX_PARTS = 1000

CLUSTERING = ("None", "Clustering", "Clustering (opt. ordering)")
NONE = "(None)"
#: Where the columns' names are, in Orange's order.
POSITIONS = (
    ("None", HeatmapGridWidget.NoPosition),
    ("Top", HeatmapGridWidget.PositionTop),
    ("Bottom", HeatmapGridWidget.PositionBottom),
    ("Top and Bottom", HeatmapGridWidget.PositionTop | HeatmapGridWidget.PositionBottom),
)


def _key(var: Variable | None) -> tuple[str, str] | None:
    """How a workflow names a label of the columns, as Orange's Heat Map does."""
    return None if var is None else (type(var).__name__, var.name)


def _number(value: float) -> str:
    return "missing" if np.isnan(value) else f"{value:.6g}"


class OWCloudHeatMap(OWCloudSelectionViewer):
    """The values of all numeric features of a cloud table, as colours."""

    name = "Cloud Heat Map"
    description = (
        "The numeric features of a cloud table as colors, a line for each row, or for each "
        "cluster of rows of a large table, found by k-means from all rows."
    )
    icon = "icons/CloudHeatMap.svg"
    priority = 68
    keywords = "cloud, heat map, clustering, k-means, dendrogram"

    class Error(OWCloudSelectionViewer.Error):
        no_continuous = Msg("No numeric features")
        not_enough_features = Msg("Not enough features for column clustering")

    class Warning(OWCloudSelectionViewer.Warning):
        empty_clusters = Msg("Empty clusters were removed")

    class Information(OWCloudSelectionViewer.Information):
        merged = Msg(
            "{:,} rows of {:,} columns are too many to draw them one by one, so they are "
            "merged by k-means."
        )
        discrete_ignored = Msg("Categorical features are ignored.")
        no_values = Msg("The numeric features have no values.")
        columns_left_out = Msg("Columns without any value aren't drawn: {}")
        row_clust = Msg("{}")
        col_clust = Msg("{}")

    # Orange's Heat Map's settings, except for the methods of clustering, which are the
    # place in the list here, and the selection.
    threshold_low: float = Setting(0.0)
    threshold_high: float = Setting(1.0)
    color_center: float = Setting(0)
    palette_name: str = Setting(colorpalettes.DefaultContinuousPaletteName)
    merge_kmeans: bool = Setting(False)
    merge_kmeans_k: int = Setting(50)
    row_clustering: int = Setting(0)
    col_clustering: int = Setting(0)
    split_by_var = ContextSetting(None)
    split_columns_key: tuple[str, str] | None = ContextSetting(None)
    legend: bool = Setting(True)
    averages: bool = Setting(True)
    annotation_var = ContextSetting(None)
    annotation_color_var = ContextSetting(None)
    column_annotation_color_key: tuple[str, str] | None = ContextSetting(None)
    column_label_pos: int = Setting(1)
    #: What is drawn (:meth:`_picture_key`) and the selected rows of it, as ranges;
    #: ``None`` for no selection.
    selection: tuple[tuple, list[tuple[int, int]]] | None = Setting(None, schema_only=True)

    graph_name = "scene"

    def __init__(self):
        super().__init__()
        #: The features that are drawn: all numeric ones that aren't hidden.
        self.columns: list[Variable] = []
        #: A row for each of ``columns``, with their labels as columns.
        self.labels: Table | None = None
        #: The labels that split and that colour the columns.
        self.split_columns_var: Variable | None = None
        self.column_annotation_color_var: Variable | None = None
        #: The selected rows of what is drawn, from the top.
        self.selected_rows = np.empty(0, dtype=int)
        self._saved_selection = self.selection
        self.keep_aspect = False

        self.view = HeatMapView(self._cell_text)
        self.view.rows_selected.connect(self._select)
        self.view.aspect_chosen.connect(self._keep_aspect)
        self.scene = self.view.scene()
        self.mainArea.layout().addWidget(self.view)
        self._add_color_box()
        self._add_arranging_boxes()
        self._add_annotation_boxes()
        gui.checkBox(
            self.controlArea, self, "keep_aspect", "Keep aspect ratio", box="Resize",
            callback=lambda: self._keep_aspect(self.keep_aspect),
        )  # fmt: skip
        gui.rubber(self.controlArea)
        self.selection_label = gui.widgetLabel(self.buttonsArea, count_text(0))
        self.add_send_button()

    # ------------------------------------------------------------------
    # Controls

    def _add_color_box(self) -> None:
        box = gui.vBox(self.controlArea, "Color")
        self.color_choice = choice = ColorGradientSelection(
            thresholds=(self.threshold_low, self.threshold_high), center=self.color_center
        )
        model = ContinuousPalettesModel(parent=self)
        choice.setModel(model)
        choice.setCurrentIndex(max(0, choice.findData(self.palette_name, model.KeyRole)))
        choice.activated.connect(self._color_changed)
        choice.thresholdsChanged.connect(self._color_changed)
        choice.centerChanged.connect(self._color_changed)
        box.layout().addWidget(choice)

    def _add_arranging_boxes(self) -> None:
        box = gui.vBox(self.controlArea, "Merge")
        gui.checkBox(box, self, "merge_kmeans", "Merge by k-means", callback=self._arrange_again)
        gui.spin(
            gui.indentedBox(box), self, "merge_kmeans_k", 5, 500, label="Clusters:",
            keyboardTracking=False, callback=self._clusters_changed,
        )  # fmt: skip
        self.merge_label = gui.widgetLabel(box, "")
        self.merge_label.hide()

        box = gui.vBox(self.controlArea, "Clustering")
        for name, label in (("row_clustering", "Rows:"), ("col_clustering", "Columns:")):
            gui.comboBox(
                box, self, name, label=label, items=CLUSTERING, callback=self._arrange_again,
                orientation=Qt.Orientation.Horizontal,
            )  # fmt: skip

        box = gui.vBox(self.controlArea, "Split By")
        self.add_group_choice(box, "split_by_var", "Rows:", NONE, self._arrange_again)
        self.split_columns_model = DomainModel(
            placeholder=NONE, order=DomainModel.MIXED, valid_types=DiscreteVariable
        )
        self._add_label_choice(box, "split_columns_var", "Columns:", self.split_columns_model)

    def _add_annotation_boxes(self) -> None:
        outer = gui.vBox(self.controlArea, "Annotation && Legends")
        gui.checkBox(outer, self, "legend", "Show legend", callback=self._show_options)
        gui.checkBox(outer, self, "averages", "Stripes with averages", callback=self._show_options)
        box = gui.vBox(outer, "Row Annotations")
        model = DomainModel(placeholder=NONE)
        self.add_column_choice(box, "annotation_var", model, "Text:", self._annotate_again)
        model = DomainModel(placeholder=NONE, valid_types=DomainModel.PRIMITIVE)
        self.add_column_choice(box, "annotation_color_var", model, "Color:", self._annotate_again)
        box = gui.vBox(outer, "Column Annotations")
        gui.comboBox(
            box, self, "column_label_pos", label="Position:", items=[name for name, _ in POSITIONS],
            orientation=Qt.Orientation.Horizontal, callback=self._show_options,
        )  # fmt: skip
        self.column_colors_model = DomainModel(
            placeholder=NONE, valid_types=(DiscreteVariable, ContinuousVariable)
        )
        self._add_label_choice(
            box, "column_annotation_color_var", "Color:", self.column_colors_model
        )

    def _add_label_choice(self, box: Any, name: str, label: str, model: DomainModel) -> None:
        """Add a combo box for a label of the columns (``Variable.attributes``)."""
        gui.comboBox(
            box, self, name, label=label, orientation=Qt.Orientation.Horizontal, model=model,
            callback=self._label_chosen,
        )  # fmt: skip

    def sizeHint(self) -> QSize:
        """Large enough for some columns next to the controls."""
        return super().sizeHint().expandedTo(QSize(900, 700))

    # ------------------------------------------------------------------
    # The data

    def clear_view(self) -> None:
        super().clear_view()
        self.columns, self.labels = [], None
        self.split_columns_var = self.column_annotation_color_var = None
        self.split_columns_key = self.column_annotation_color_key = None
        self.split_columns_model.set_domain(None)
        self.column_colors_model.set_domain(None)
        self.Error.no_continuous.clear()
        self.Error.not_enough_features.clear()
        self.Warning.clear()
        self.Information.clear()
        saved = self._saved_selection
        self._clear_selection()
        self.selection = saved

    def choose_columns(self, domain: Domain) -> None:
        self.columns = [
            var
            for var in domain.attributes
            if var.is_continuous and not var.attributes.get("hidden", False)
        ]
        self.Error.no_continuous(shown=not self.columns)
        discrete = any(var.is_discrete for var in domain.attributes)
        self.Information.discrete_ignored(shown=discrete and bool(self.columns))
        if self.columns:
            self.labels = Table.transpose(Table.from_domain(Domain(self.columns)))
            self.split_columns_model.set_domain(self.labels.domain)
            self.column_colors_model.set_domain(self.labels.domain)

    def openContext(self, *args: Any) -> None:
        """Restore the user's choices for these columns, also of their labels."""
        super().openContext(*args)

        def chosen(key: tuple | None, model: DomainModel) -> Variable | None:
            variables = (var for var in model if isinstance(var, Variable))
            return next((var for var in variables if _key(var) == key), None)

        self.split_columns_var = chosen(self.split_columns_key, self.split_columns_model)
        self.column_annotation_color_var = chosen(
            self.column_annotation_color_key, self.column_colors_model
        )

    def _label_chosen(self) -> None:
        split, color = _key(self.split_columns_var), _key(self.column_annotation_color_var)
        arrange = split != self.split_columns_key
        self.split_columns_key, self.column_annotation_color_key = split, color
        if arrange:
            self._arrange_again()
        elif self.up_to_date:
            self._color_columns()

    def _arrange_again(self) -> None:
        """Other rows, or in another order: as in Orange, nothing stays selected."""
        self._clear_selection()
        self.refresh(self._show)

    def _clusters_changed(self) -> None:
        if self.merge_kmeans or self.drawn is None or self.drawn.clusters is not None:
            self._arrange_again()

    def _annotate_again(self) -> None:
        self.refresh(self._show_annotations if self.up_to_date else self._show)

    @property
    def drawn(self) -> HeatMap | None:
        """What the machine computed last."""
        return None if self.result is None else self.result.stats["heat_map"]

    def _column_groups(self) -> tuple[list[str], list[list[int]]] | tuple[None, None]:
        """The names of the groups of columns, and the columns of each."""
        if self.split_columns_var is None:
            return None, None
        groups = split_domain(Domain(self.columns), self.split_columns_var.name)
        index = self.data.domain.index
        return [str(name) for name, _ in groups], [[index(v) for v in group] for _, group in groups]

    def refresh(self, on_done: Any = None) -> None:
        """Have the machine compute what is drawn."""
        few = bool(self.col_clustering) and len(self.columns) == 1
        self.Error.not_enough_features(shown=few)
        if self.data is None or not self.columns:
            return
        if few:
            self.show_nothing()
            return
        color = self.annotation_color_var
        if self.refuse_groups(color if color and color.is_discrete else None, MAX_GROUPS):
            return
        data, domain = self.data, self.data.domain
        params = HeatMapParams(
            columns=[domain.index(var) for var in self.columns],
            merge=self.merge_kmeans,
            clusters=self.merge_kmeans_k,
            max_rows=MAX_POINTS,
            max_values=MAX_VALUES,
            max_parts=MAX_PARTS,
            split_by=column_index(domain, self.split_by_var),
            column_groups=self._column_groups()[1],
            row_clustering=self.row_clustering,
            column_clustering=self.col_clustering,
            text=column_index(domain, self.annotation_var),
            color=column_index(domain, self.annotation_color_var),
        ).model_dump(mode="json")

        def work(task: CloudTask) -> ViewerResult:
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            result = task.run_job(
                JobKind.HEAT_MAP, {"data": table_id}, params, progress_range=(0, 0.95)
            )
            object_id = result.objects["heat_map"].id
            try:
                drawn = task.get_object(object_id, progress_range=(0.95, 1))
            finally:
                with contextlib.suppress(CloudError):  # gone with the machine at the latest
                    task.client.delete_object(object_id)
            return ViewerResult(info, {"heat_map": drawn})

        self.fetch(work, on_done or self._show)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        # What was drawn is of other choices than those that are shown now.
        self.result = None
        self.replot()
        self.send_results()

    # ------------------------------------------------------------------
    # Drawing

    def _show(self, _: ViewerResult) -> None:
        """Draw a new result, with the workflow's selection if it is of the same rows."""
        saved, self._saved_selection = self._saved_selection or self.selection, None
        self._clear_selection()
        self.replot()
        if saved is not None and self.view.grid is not None and saved[0] == self._picture_key():
            rows = np.concatenate([np.arange(start, stop) for start, stop in saved[1]])
            self.view.grid.selectRows(rows)
            self._keep_selection()

    def _show_annotations(self, result: ViewerResult) -> None:
        """Change only the annotations, if the rest is what is drawn."""
        parts, new = None if self.view.grid is None else self.view.grid.parts, self.drawn
        if parts is None or not np.array_equal(parts.data, new.values, equal_nan=True):
            self._show(result)
        else:
            self._annotate_rows()

    def replot(self) -> None:
        """Draw the last result."""
        drawn = self.drawn
        self.view.clear()
        self._show_messages(drawn)
        if drawn is None or not len(drawn.values):
            return
        # As in Orange, a limit changes the choice.
        self.row_clustering, self.col_clustering = drawn.row_clustering, drawn.column_clustering
        variables = [self.data.domain[index] for index in drawn.columns]
        split = None if drawn.clusters is not None else self.split_by_var
        parts = grid_parts(
            drawn,
            [var.name for var in variables],
            None if split is None else split.values,
            self._column_groups()[0],
        )
        self.view.draw(parts, self.color_map())
        self._annotate_rows()
        self._color_columns()
        self._show_options()
        self.view.show_grid()

    def _show_messages(self, drawn: HeatMap | None) -> None:
        """Say what the picture can't show by itself."""
        merged = drawn is not None and drawn.clusters is not None
        self.controls.split_by_var.setEnabled(not (merged or self.merge_kmeans))
        self.merge_label.setVisible(merged)
        self.Information.merged(
            drawn.n_rows if merged else 0, len(self.columns),
            shown=merged and not self.merge_kmeans,
        )  # fmt: skip
        self.Warning.empty_clusters(shown=merged and drawn.empty_clusters > 0)
        self.Information.no_values(shown=drawn is not None and not len(drawn.values))
        left_out = [] if drawn is None or not len(drawn.values) else self._left_out(drawn)
        self.Information.columns_left_out(", ".join(left_out), shown=bool(left_out))
        if merged:
            rows = "row stands" if len(drawn.values) == 1 else "rows stand"
            self.merge_label.setText(
                f"{len(drawn.values):,} drawn {rows} for all {drawn.n_rows:,} rows, "
                f"each for {drawn.counts.min():,} to {drawn.counts.max():,}."
            )
        for name, what, message in (
            ("row", "Row", self.Information.row_clust),
            ("col", "Column", self.Information.col_clust),
        ):
            self._limit_clustering(drawn, name, what, message)

    def _left_out(self, drawn: HeatMap) -> list[str]:
        """The names of the columns that aren't drawn."""
        shown = {drawn.columns[i] for part in drawn.column_parts for i in part.items}
        return [var.name for var in self.columns if self.data.domain.index(var) not in shown]

    def _limit_clustering(self, drawn: HeatMap | None, name: str, what: str, message: Msg) -> None:
        """Offer only the clustering that takes no longer than Orange allows."""
        most, asked, done = 2, 0, 0
        if drawn is not None and len(drawn.values):
            most, asked, done = (
                (drawn.most_row_clustering, self.row_clustering, drawn.row_clustering)
                if name == "row"
                else (drawn.most_column_clustering, self.col_clustering, drawn.column_clustering)
            )
        model = getattr(self.controls, f"{name}_clustering").model()
        for i in range(1, len(CLUSTERING)):
            model.item(i).setEnabled(i <= most)
        how = "clustering" if done == 0 else "cluster ordering"
        message(f"{what} {how} was disabled: it would take too long.", shown=done < asked)

    def color_map(self) -> GradientColorMap:
        """The chosen colours, as Orange's Heat Map makes them."""
        palette = self.color_choice.currentData()
        center = self.color_choice.center() if palette.flags & palette.Diverging else None
        return GradientColorMap(
            palette.lookup_table(), (self.threshold_low, self.threshold_high), center
        )

    def _color_changed(self, *_: Any) -> None:
        choice = self.color_choice
        self.threshold_low, self.threshold_high = choice.thresholds()
        self.color_center = choice.center()
        self.palette_name = choice.currentData().name
        if self.view.grid is not None:
            self.view.grid.setColorMap(self.color_map())

    def _annotate_rows(self) -> None:
        """Show the texts and the colours of the rows."""
        grid, drawn = self.view.grid, self.drawn
        grid.setRowLabels(drawn.text)
        grid.setRowLabelsVisible(drawn.text is not None)
        if drawn.color is None:
            grid.setRowSideColorAnnotations(None)
        else:
            values, colors = colorize(self.annotation_color_var, drawn.color)
            grid.setRowSideColorAnnotations(values, colors, self.annotation_color_var.name)

    def _color_columns(self) -> None:
        """Show the colours of the columns' label."""
        grid, var = self.view.grid, self.column_annotation_color_var
        if grid is None:
            return
        if var is None:
            grid.setColumnSideColorAnnotations(None)
            return
        values, colors, var = color_annotation_data(self.labels, var)
        places = {self.data.domain.index(v): i for i, v in enumerate(self.columns)}
        shown = [places[index] for index in self.drawn.columns]
        grid.setColumnSideColorAnnotations(values[shown], colors, var.name)

    def _show_options(self) -> None:
        """Show or hide the legends, the averages and the columns' names."""
        grid = self.view.grid
        if grid is not None:
            grid.setColumnLabelsPosition(POSITIONS[self.column_label_pos][1])
            grid.setShowAverages(self.averages)
            grid.setLegendVisible(self.legend)

    def _keep_aspect(self, keep: bool) -> None:
        self.keep_aspect = keep
        self.view.set_keep_aspect(keep)

    def _cell_text(self, row: int, column: int) -> str:
        """The tooltip of a cell: the value, and the row, or how many it stands for."""
        drawn = self.drawn
        if drawn is None or not self.up_to_date:  # the choices aren't those of the picture
            return ""
        var = self.data.domain[drawn.columns[column]]
        value = float(drawn.values[row, column])
        if drawn.clusters is not None:
            text, count = f"Mean {var.name}: {_number(value)}", int(drawn.counts[row])
            about = f"{count:,} rows" if count > 1 else "1 row"
        else:
            text = f"{var.name}: {'missing' if np.isnan(value) else var.str_val(value)}"
            about = f"Row {row + 1:,}"
        lines = [f"<b>{escape(text)}</b>", about]
        for annotation_var, values in (
            (self.annotation_var, drawn.text), (self.annotation_color_var, drawn.color),
        ):  # fmt: skip
            if annotation_var is not None and values is not None:
                shown = values[row]
                if not isinstance(shown, str):
                    shown = MISSING_NAME if np.isnan(shown) else annotation_var.str_val(shown)
                lines.append(escape(f"{annotation_var.name}: {shown}"))
        return "<br/>".join(lines)

    # ------------------------------------------------------------------
    # Selection

    def _picture_key(self) -> tuple:
        """Says what the drawn rows are: the table's, or clusters with these numbers of
        rows. K-means gives the same ones again for the same table and options."""
        drawn = self.drawn
        if drawn.clusters is None:
            return ("rows", drawn.n_rows)
        return ("clusters", drawn.n_rows, stable_digest(drawn.counts.tolist()))

    def _select(self) -> None:
        """The user selected rows of the picture."""
        if self.up_to_date:
            self._keep_selection()
            self.commit.deferred()

    def _clear_selection(self) -> None:
        self.selected_rows, self.selection = np.empty(0, dtype=int), None
        self.selection_label.setText(count_text(0))

    def _keep_selection(self) -> None:
        """Keep the drawn selection, and say how many rows it has."""
        rows = np.array(self.view.grid.selectedRows(), dtype=int)
        self.selected_rows = rows
        ranges = to_ranges(np.sort(rows))
        self.selection = (self._picture_key(), ranges) if ranges else None
        self.selection_label.setText(count_text(self._n_selected()))

    def _n_selected(self) -> int:
        """How many rows of the table are selected."""
        counts = self.drawn.counts
        return len(self.selected_rows) if counts is None else int(counts[self.selected_rows].sum())

    # ------------------------------------------------------------------
    # Outputs

    def _picked(self) -> RowsFilter:
        """The table's rows that are selected, in the order in which they are drawn."""
        if self.drawn.clusters is None:
            return RowsAt(to_ranges(self.selected_rows))
        return InClusters(self.drawn.clusters, self.selected_rows)

    def selected_table(self) -> Table | None:
        if self.result is None or not len(self.selected_rows):
            return None
        n_rows = self._n_selected()
        recipe = RowsInOrder(self._picked(), n_rows)
        return recorded(self.data, recipe, self.data.domain, n_rows)

    def annotated_table(self) -> Table | None:
        if self.result is None:
            return None
        marks = [(1, self._picked())] if len(self.selected_rows) else []
        return annotated_rows(self.data, [annotation(marks)])

    def send_report(self) -> None:
        """Report the options and the picture, as Orange's Heat Map does."""
        if self.data is None:
            return
        merged = self.drawn is not None and self.drawn.clusters is not None
        self.report_items(
            (
                ("Columns", CLUSTERING[self.col_clustering]),
                ("Rows", CLUSTERING[self.row_clustering]),
                ("Merged by k-means", merged and self.merge_label.text()),
                ("Split", not merged and self.split_by_var and self.split_by_var.name),
                ("Row annotation", self.annotation_var and self.annotation_var.name),
            )
        )
        self.report_plot()

    def onDeleteWidget(self) -> None:
        self.view.clear()
        super().onDeleteWidget()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudHeatMap).run()
