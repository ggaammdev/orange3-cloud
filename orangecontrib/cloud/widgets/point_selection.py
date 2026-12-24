"""The selection of the viewers that draw every row of a small table as a point, and the
density of a larger one: Cloud Scatter Plot and the projections (:mod:`.projections`).

Rows are selected as in Orange's Scatter Plot, in groups: points by their position in the
table, and on a density all rows within the rectangles that the user drew, which the
machine counts (``regions``). They stay selected when the plot shows other columns.

A viewer subclasses :class:`OWCloudPointsViewer`. A rectangle is a tuple of plain values
that begins with its group (0: it takes rows out of the selection); what else is in it, the
viewer decides, and says what it means with :meth:`~OWCloudPointsViewer.region`,
:meth:`~OWCloudPointsViewer.rows_within` and :meth:`~OWCloudPointsViewer.has_columns_of`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtWidgets import QApplication
from Orange.data import Domain, Table
from Orange.widgets.settings import Setting

from orangecontrib.cloud.protocol.recipes.selection import Mark, RowsAt
from orangecontrib.cloud.protocol.tables import Region, StatsKind, StatsRequest
from orangecontrib.cloud.widgets.selection import (
    OWCloudSelectionViewer,
    annotated_rows,
    annotation,
    compressed,
    count_text,
    group_change,
    group_names,
    selected_rows,
    to_ranges,
)
from orangecontrib.cloud.widgets.viewer import ViewerResult

__all__ = ["OWCloudPointsViewer", "Rectangle"]

#: A rectangle's group, and the viewer's own plain values.
Rectangle = tuple


class OWCloudPointsViewer(OWCloudSelectionViewer, openclass=True):
    """Base class of the viewers of points or a density (see the module's documentation)."""

    #: ``None``, or ``rows`` (the number of rows of the table, to know it
    #: again) with ``points`` (per group, ranges of positions) or ``rectangles``.
    selection: dict[str, Any] | None = Setting(None, schema_only=True)

    def __init__(self):
        super().__init__()
        #: The workflow's selection, until the first data's result arrives.
        self._saved_selection = self.selection
        #: The selection of points: each row's group, 0 for none.
        self.groups: np.ndarray | None = None
        #: The selection of a density, applied in order, and each group's rows.
        self.rectangles: list[Rectangle] = []
        self.group_sizes: list[int] = []
        #: The changed rectangles, until the machine has counted their rows.
        self._new_rectangles: list[Rectangle] | None = None

    # ------------------------------------------------------------------
    # The viewer's part. Override.

    def region(self, rectangle: Rectangle) -> Region:
        """The rows within a rectangle, as the machine counts them."""
        raise NotImplementedError

    def rows_within(self, rectangle: Rectangle) -> Any:
        """The rows within a rectangle, as a mark of the recipes has them."""
        raise NotImplementedError

    def has_columns_of(self, domain: Domain, rectangle: Rectangle) -> bool:
        """Whether a table with ``domain`` has the columns of a workflow's rectangle."""
        raise NotImplementedError

    def show_selection(self) -> None:
        """Draw the changed selection."""
        raise NotImplementedError

    def count_selection(self) -> None:
        """Have the machine count the rows of the new rectangles; then they are sent."""
        self.refresh()

    def output_source(self) -> Table:
        """The cloud table whose rows go on, with the last result."""
        return self.data

    # ------------------------------------------------------------------

    def clear_view(self) -> None:
        super().clear_view()
        self._forget_selection()
        self.selection_label.setText(count_text(0))
        if self._saved_selection is None:
            self.selection = None

    def selection_requests(self) -> dict[str, StatsRequest]:
        """What to ask the machine about the selection, with the viewer's own requests."""
        if self._saved_selection is not None:
            self._new_rectangles = self._saved_rectangles(self.data.domain)
        if not self._latest_rectangles():
            return {}
        regions = [self.region(rectangle) for rectangle in self._latest_rectangles()]
        return {"selection": StatsRequest(kind=StatsKind.REGIONS, regions=regions)}

    def take_selection(self, result: ViewerResult) -> None:
        """The selection of a new result, as the machine counted it."""
        rectangles, self._new_rectangles = self._latest_rectangles(), None
        saved, self._saved_selection = self._saved_selection, None
        if saved is not None and saved["rows"] != result.info.n_rows:
            rectangles = []  # not the workflow's table
        elif saved is not None and result.rows is not None:
            self._restore_points(saved)
        counts = result.stats["selection"]["counts"] if rectangles else [0]
        self.rectangles = compressed(rectangles, counts) if result.rows is None else []
        self.group_sizes = [int(n) for n in counts[1:] if n]
        self._save()

    def _latest_rectangles(self) -> list[Rectangle]:
        """The rectangles, also those the machine hasn't counted yet."""
        return self.rectangles if self._new_rectangles is None else self._new_rectangles

    def _forget_selection(self) -> None:
        self.groups, self.rectangles, self.group_sizes = None, [], []
        self._new_rectangles = None

    def select_rectangle(self, *where: Any) -> None:
        """Select the rows of a density within a new rectangle, whose values besides the
        group are ``where``."""
        group, keep = group_change(QApplication.keyboardModifiers(), self.n_groups)
        self._new_rectangles = [*(self._latest_rectangles() if keep else ()), (group, *where)]
        self.count_selection()

    def select_points(self, rows: Any) -> None:
        """Select the points that show ``rows`` of the table."""
        group, keep = group_change(QApplication.keyboardModifiers(), self.n_groups)
        n_rows = self.result.info.n_rows
        groups = self.groups.copy() if keep and self.groups is not None else np.zeros(n_rows, int)
        groups[rows] = group
        # Without the groups that lost all their points; 0 stays 0.
        self.groups = np.unique(np.append(0, groups), return_inverse=True)[1][1:]
        self._selection_changed()

    def select_nothing(self) -> None:
        """The user clicked beside the points."""
        if self.result is None or self.n_groups == 0:
            return
        self._forget_selection()
        self._selection_changed()

    def _selection_changed(self) -> None:
        self._save()
        self.show_selection()
        self.commit.deferred()

    @property
    def n_groups(self) -> int:
        """The number of groups in the selection."""
        if self.groups is not None:
            return int(self.groups.max(initial=0))
        return max((rectangle[0] for rectangle in self._latest_rectangles()), default=0)

    def _save(self) -> None:
        """Keep the selection as plain values, and say how many rows it has."""
        n_rows = self.result.info.n_rows
        if self.n_groups == 0:
            self.selection = None
        elif self.groups is not None:
            points = [self._positions(group) for group in range(1, self.n_groups + 1)]
            self.selection = {"rows": n_rows, "points": points}
        else:
            self.selection = {"rows": n_rows, "rectangles": list(self.rectangles)}
        self.selection_label.setText(count_text(sum(self._sizes())))

    def _saved_rectangles(self, domain: Domain) -> list[Rectangle]:
        """The workflow's rectangles, if ``domain`` has their columns."""
        rectangles = [tuple(r) for r in self._saved_selection.get("rectangles", ())]
        return rectangles if all(self.has_columns_of(domain, r) for r in rectangles) else []

    def _restore_points(self, saved: dict[str, Any]) -> None:
        """Select the workflow's points."""
        self.groups = np.zeros(saved["rows"], int)
        for group, ranges in enumerate(saved.get("points", ()), start=1):
            for start, stop in ranges:
                self.groups[start:stop] = group

    # ------------------------------------------------------------------
    # Outputs

    def _positions(self, group: int) -> list[tuple[int, int]]:
        """The rows of a group of points, as ranges of positions."""
        return to_ranges(np.flatnonzero(self.groups == group))

    def _sizes(self) -> list[int]:
        """The number of rows in each group."""
        if self.groups is not None:
            return np.bincount(self.groups)[1:].tolist()
        return self.group_sizes

    def _marks(self) -> list[Mark]:
        if self.groups is not None:
            return [(g, RowsAt(self._positions(g))) for g in range(1, self.n_groups + 1)]
        return [(rectangle[0], self.rows_within(rectangle)) for rectangle in self.rectangles]

    def selected_table(self) -> Table | None:
        sizes = self._sizes()
        if self.result is None or not sizes:
            return None
        groups = ("Group", group_names(len(sizes)))
        return selected_rows(self.output_source(), self._marks(), groups=groups, n_rows=sum(sizes))

    def annotated_table(self) -> Table | None:
        if self.result is None:
            return None
        columns = [annotation(self._marks(), len(self._sizes()))]
        return annotated_rows(self.output_source(), columns)
