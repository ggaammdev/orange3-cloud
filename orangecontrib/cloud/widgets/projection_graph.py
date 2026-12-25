"""The plots of Cloud Linear Projection, Cloud Radviz and Cloud FreeViz: Orange's own, with
their anchors, colours, shapes, sizes, labels and legends, which can also draw the density
of the rows of a large table.

The widget (:mod:`.projections`) gives them its points as Orange's widgets do. For a
density it has none: the plot then has Orange's empty layer of points, so that everything
that Orange draws around them is there, and below it the machine's counts.

"Show color regions" colours the plot between the points from all of them, where Orange
takes at most 1,000 (:mod:`.color_regions`). The regions follow the points as soon as they
are computed; those of earlier points or colours go at once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QRectF
from Orange.widgets.settings import Setting
from Orange.widgets.utils import colorpalettes
from Orange.widgets.visualize.owfreeviz import OWFreeVizGraph
from Orange.widgets.visualize.owlinearprojection import OWLinProjGraph
from Orange.widgets.visualize.owradviz import OWRadvizGraph
from Orange.widgets.visualize.owscatterplotgraph import (
    MAX_COLORS,
    DiscretizedScale,
    ScatterPlotItem,
)
from pyqtgraph import ImageItem

from orangecontrib.cloud.widgets.color_regions import ColorRegions, Regions
from orangecontrib.cloud.widgets.plots import (
    MISSING_COLOR,
    ROWS_COLOR,
    colored_density,
    draw_image,
    draw_selected_rectangles,
)

#: A density is drawn at least this wide and high, on a plot from about -1 to 1.
LEAST_WIDTH = 0.02

__all__ = ["FreeVizGraph", "LinearProjectionGraph", "RadvizGraph", "frequent_values"]


def frequent_values(counts: np.ndarray, most: int) -> list[int]:
    """The values of a column that keep their own colour when only ``most`` are shown, the
    last of them for all others, as Orange's projections choose them."""
    if len(counts) <= most:
        return list(range(len(counts)))
    return sorted(np.argsort(counts)[-(most - 1) :].tolist())


def _visible(edges: np.ndarray) -> np.ndarray:
    """The edges of a density's cells, apart enough to see them. All rows may be at one
    place, for example at the anchor of a column with very large values."""
    middle, width = (edges[0] + edges[-1]) / 2, edges[-1] - edges[0]
    if width >= LEAST_WIDTH:
        return edges
    return middle + LEAST_WIDTH * np.linspace(-0.5, 0.5, len(edges))


class DensityGraph:
    """A mixin before one of Orange's graphs with anchors (see the module's documentation).
    Its master is an :class:`~.projections.OWCloudProjectionWidget`."""

    #: Computes the regions between the points (``None`` until Orange's graph is made).
    color_regions: ColorRegions | None = None
    #: The last ones that it computed, and their image.
    _last_regions: tuple[Regions, np.ndarray] | None = None

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.color_regions = ColorRegions(self)
        self.color_regions.ready.connect(self._regions_ready)

    # What the user does goes to the widget, which knows the rows.

    def select_by_rectangle(self, rectangle: QRectF) -> None:
        """The user dragged a rectangle, in the plot's coordinates."""
        if self.master.density is None:
            super().select_by_rectangle(rectangle)
        else:
            self.master.select_in_density(rectangle.normalized())

    def select_by_indices(self, indices: Any) -> None:
        """The user selected points, by their places among those that are drawn."""
        self.master.select_drawn(np.asarray(indices, dtype=int))

    def unselect_all(self) -> None:
        """The user clicked beside the points."""
        self.master.select_nothing()

    def closest_draggable_item(self, position: Any) -> int | None:
        """The anchor near the mouse, which the user can move."""
        if self.master.projection is None or not self.master.can_move_anchors():
            return None
        return super().closest_draggable_item(position)

    # ------------------------------------------------------------------

    def show_groups(self, groups: np.ndarray | None) -> None:
        """Mark the drawn points of a selection's ``groups`` (0: none)."""
        self.selection = groups if groups is not None and groups.any() else None
        self.update_selection_colors()
        if self.label_only_selected:
            self.update_labels()
        if hasattr(self, "set_aggregation"):  # not in Orange 3.39
            self.set_aggregation()

    def clear(self) -> None:
        """Draw nothing."""
        super().clear()
        if self.color_regions is not None:
            self.color_regions.cancel()

    def update_density(self) -> None:
        """Colour the regions between the points, or not, after a change of the points, of
        their colours or of the part of the plot that is shown."""
        if self.color_regions is None:
            return
        regions, last = self._regions_to_draw(), self._last_regions
        if regions is None or last is None or not last[0].same_points(regions):
            self._remove_regions()
        if regions is None:
            self.color_regions.cancel()
        elif last is not None and last[0].same_points(regions) and last[0].same_view(regions):
            self._regions_ready(*last)
        else:
            asked = self.color_regions.asked
            if asked is None or not (asked.same_points(regions) and asked.same_view(regions)):
                self.color_regions.ask(regions)

    def _regions_to_draw(self) -> Regions | None:
        """What the regions are made of, as in Orange: the points with a colour of their
        own, if there are at least two colours."""
        points = self.scatterplot_item
        if not self.class_density or points is None or self.master.density is not None:
            return None
        values = self.master.get_color_data()
        if values is None:
            return None
        values = self._filter_visible(values)
        colored = np.isfinite(values)
        if not self.master.is_continuous_color():
            colored &= values < MAX_COLORS - 1
        rgb = [
            pen.color().getRgb()[:3] if pen is not None else (255, 255, 255)
            for pen in points.data["pen"][colored]
        ]
        if len(set(rgb)) <= 1:
            return None
        x, y = (coordinates[colored] for coordinates in points.getData())
        view = tuple(map(tuple, self.view_box.viewRange()))
        return Regions(x, y, np.array(rgb), view, self.resolution)

    def _remove_regions(self) -> None:
        if self.density_img is not None:
            self.plot_widget.removeItem(self.density_img)
            self.density_img = None

    def _regions_ready(self, regions: Regions, image: np.ndarray) -> None:
        self.color_regions.cancel()
        self._last_regions = regions, image
        self._remove_regions()
        self.density_img = ImageItem(image, autoLevels=False)
        self.density_img.setRect(regions.rectangle)
        self.density_img.setZValue(-1)
        self.plot_widget.addItem(self.density_img, ignoreBounds=True)

    def update_coordinates(self) -> None:
        """Draw the points, or the density, with the anchors."""
        if self.master.density is not None and self.scatterplot_item is None:
            self.scatterplot_item, self.scatterplot_item_sel = ScatterPlotItem(), ScatterPlotItem()
            self.plot_widget.addItem(self.scatterplot_item_sel)
            self.plot_widget.addItem(self.scatterplot_item)
            self._draw_density(self.master.density)
        super().update_coordinates()

    def get_colors(self) -> tuple[Any, Any]:
        """The colours of the points. The legend of a density shows those of its image."""
        return super().get_colors() if self.master.density is None else ([], [])

    def _draw_density(self, density: dict[str, Any]) -> None:
        self.palette, rgb = self._density_colors(density)
        x, y = map(_visible, self.master.to_plot(density["x_edges"], density["y_edges"]))
        draw_image(self.plot_widget, colored_density(density["counts"], rgb), x, y)
        draw_selected_rectangles(
            self.plot_widget, self.master.drawn_rectangles(), len(self.master.group_sizes)
        )

    def _density_colors(self, density: dict[str, Any]) -> tuple[Any, np.ndarray]:
        """The palette, and the colour of each cell: of its most frequent value, or for a
        numeric column, of its rows' mean."""
        gray, palette = np.array(MISSING_COLOR.getRgb()[:3]), self.master.get_palette()
        if "means" in density:
            means = density["means"]
            if np.isnan(means).all():
                return palette, gray
            self.scale = DiscretizedScale(np.nanmin(means), np.nanmax(means))
            palette = colorpalettes.BinnedContinuousPalette.from_palette(
                palette, self.scale.get_bins()
            )
            rgb = palette.values_to_colors(means.ravel()).reshape(*means.shape, 3)
            return palette, np.where(np.isnan(means)[..., None], gray, rgb)
        if "group_counts" not in density:
            return None, np.array(ROWS_COLOR.getRgb()[:3])
        counts = self.master.color_counts()
        if not len(counts):
            return palette, gray
        rgb = palette.values_to_colors(np.arange(len(counts)))[np.argmax(counts, axis=0)]
        return palette, np.where((counts.sum(axis=0) == 0)[..., None], gray, rgb)


class LinearProjectionGraph(DensityGraph, OWLinProjGraph):
    """Orange's plot of a Linear Projection, also of a density."""

    aggregate_dense_regions = Setting(False)  # Orange offers it only where the class has it

    def set_view_box_range(self) -> None:
        """Show all rows and anchors, as Orange does."""
        corners = self.master.plot_corners()
        if corners is None:
            return
        shown = np.vstack([*corners, self.master.projection.anchors, (-1.05, -1.05), (1.05, 1.05)])
        (x0, y0), (x1, y1) = shown.min(axis=0), shown.max(axis=0)
        self.view_box.setRange(QRectF(x0, y0, x1 - x0, y1 - y0), padding=0.025)


class RadvizGraph(DensityGraph, OWRadvizGraph):
    """Orange's plot of a Radviz projection, also of a density."""

    aggregate_dense_regions = Setting(False)


class FreeVizGraph(DensityGraph, OWFreeVizGraph):
    """Orange's plot of a FreeViz projection, also of a density."""

    aggregate_dense_regions = Setting(False)
