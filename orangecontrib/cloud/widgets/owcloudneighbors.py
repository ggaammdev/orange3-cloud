"""Cloud Neighbors: the rows of a cloud table that are nearest to the rows of another one, found
on the machine among all its rows.

The options and the messages are those of Orange's Neighbors
(``Orange/widgets/data/owneighbors.py``, Orange 3.41, GPL-3.0-or-later), and so are the
distances, but for the cases that the help page names. A ``neighbors`` job finds the distance
of each row to the nearest reference row and keeps them on the machine. The output is a
recorded step that picks the nearest rows
(:mod:`~orangecontrib.cloud.protocol.recipes.neighbors`), so another number of neighbors needs
no new job.

Both inputs are cloud tables. The rows to look for are often a selection in a Cloud viewer:
then they are rows of the table itself, and are left out as in Orange. Rows from this computer
come through Cloud Upload.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from AnyQt.QtCore import Qt
from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, other_table, recorded
from orangecontrib.cloud.protocol.jobs import JobKind, NeighborsParams
from orangecontrib.cloud.protocol.recipes.neighbors import NeighborRows
from orangecontrib.cloud.protocol.recipes.other_tables import OtherTable
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.finding import OWCloudFindingWidget
from orangecontrib.cloud.widgets.owclouddistances import EUCLIDEAN_NORMALIZED, METRICS
from orangecontrib.cloud.widgets.task import CloudTask, free

__all__ = ["OWCloudNeighbors"]

#: The most neighbors that can be asked for; without a limit, all rows are.
MOST_NEIGHBORS = 1_000_000
#: At most so many names of features in a message.
MOST_NAMES = 10


class _Found(NamedTuple):
    """The distances that a job left on the machine, and its values."""

    object_id: str
    machine_id: str | None
    metric_id: int
    values: dict[str, Any]


class _Request(NamedTuple):
    """What the machine has to do."""

    metric_id: int
    #: How many rows; ``None`` for all.
    limit: int | None
    reference: RemoteTable
    #: The same for the step, if the reference rows are to follow the neighbors.
    included: OtherTable | None
    #: The distances, if they are on the machine already.
    found: _Found | None
    #: Objects of earlier runs on the machine that nothing uses any more.
    unused: list[str]


class _Result(NamedTuple):
    """The output, and the distances that it comes from: both ``None`` if all rows are
    reference rows."""

    table: RemoteTable | None
    found: _Found | None


def _names(names: list[str]) -> str:
    more = f" and {len(names) - MOST_NAMES:,} more" if len(names) > MOST_NAMES else ""
    return ", ".join(names[:MOST_NAMES]) + more


class OWCloudNeighbors(OWCloudFindingWidget):
    """Finds the rows of a cloud table that are nearest to reference rows."""

    name = "Cloud Neighbors"
    description = (
        "Find the nearest neighbors of reference rows among all rows of a cloud table, on the "
        "cloud machine."
    )
    icon = "icons/CloudNeighbors.svg"
    category = sections.UNSUPERVISED
    priority = 3100
    keywords = "cloud neighbors, knn, nearest neighbors, distance, similarity"
    working_text = "Comparing the rows"

    class Inputs:
        data = Input("Data", Table, doc="A cloud table.")
        reference = Input(
            "Reference", Table, doc="A cloud table with the rows whose neighbors to find."
        )

    class Outputs:
        data = Output("Neighbors", Table, doc="The nearest rows, a cloud table.")

    class Warning(OWCloudFindingWidget.Warning):
        removed_references = Msg(
            "Input data includes reference instance(s).\n"
            "Reference instances are not considered as neighbours."
        )
        all_data_as_reference = Msg("Every data instance is same as some reference")
        imputing_data = Msg("Missing values were imputed")

    class Information(OWCloudFindingWidget.Information):
        as_numbers = Msg(
            "This distance takes categorical features as numbers, as in Orange: 0 for the first "
            "value, 1 for the second. That concerns {}."
        )
        left_out = Msg(
            "Not normalized, and so left out as in Orange, because more than half of the rows "
            "have the same value: {}."
        )
        undefined = Msg(
            "{:,} rows have no distance to the reference rows, because all their features are "
            "0 or have the same value. They come last."
        )

    class Error(OWCloudBaseWidget.Error):
        diff_domains = Msg("Data and reference have different features")

    # Orange's settings, with its names.
    n_neighbors: int = Setting(10)
    limit_neighbors: bool = Setting(True)
    metric_id: int = Setting(EUCLIDEAN_NORMALIZED)
    include_reference: bool = Setting(False)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.reference: Table | None = None
        self._metric_index = list(METRICS).index(self.metric_id)
        box = gui.vBox(self.controlArea, box=True)
        gui.comboBox(
            box, self, "_metric_index", orientation=Qt.Orientation.Horizontal,
            label="Distance metric: ", items=[metric.name for metric in METRICS.values()],
            tooltips=[metric.tooltip for metric in METRICS.values()],
            callback=self._metric_changed,
        )  # fmt: skip
        gui.spin(
            box, self, "n_neighbors", label="Limit number of neighbors to:", spinType=int,
            minv=0, maxv=MOST_NEIGHBORS, checked="limit_neighbors",
            checkCallback=self.commit.deferred, callback=self.commit.deferred,
        )  # fmt: skip
        gui.checkBox(
            box, self, "include_reference", label="Include reference example",
            callback=self.commit.deferred,
        )  # fmt: skip
        self.add_run_button(box)
        gui.auto_apply(self.buttonsArea, self)

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    @Inputs.reference
    def set_reference(self, data: Table | None) -> None:
        """Receive the Reference input."""
        self.reference = data

    def data_changed(self) -> None:
        super().data_changed()
        self.forget_found()

    def _metric_changed(self) -> None:
        self.metric_id = list(METRICS)[self._metric_index]
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The run

    def check(self) -> bool:
        """Whether there are two tables with the same features, in any order."""
        super().check()
        if self.reference is None:
            return False
        ours, theirs = (set(t.domain.attributes) for t in (self.data, self.reference))
        self.Error.diff_domains(shown=ours != theirs)
        return ours == theirs

    def recipe(self) -> _Request:
        """What to ask the machine for."""
        reference = other_table(self.reference, "Reference")  # refuses a table of this computer
        if self.found is not None and self.found[1:3] != (self.machine_id, self.metric_id):
            self.forget_found()
        return _Request(
            self.metric_id,
            self.n_neighbors if self.limit_neighbors else None,
            self.reference,
            reference if self.include_reference else None,
            self.found,
            self.unused_objects(),
        )

    def compute(self, task: CloudTask, data: RemoteTable, recipe: _Request) -> _Result:
        """Find the distances, if they aren't known, and record the step that uses them."""
        free(task.client, recipe.unused)
        found = recipe.found
        if found is None or not task.has_object(found.object_id):
            found = self._distances(task, data, recipe)
        if found is None:
            return _Result(None, None)
        n_rows = found.values["rows"] - found.values["excluded"]
        if recipe.limit is not None:
            n_rows = min(n_rows, recipe.limit)
        if recipe.included is not None:
            n_rows += found.values["references"]
        step = NeighborRows(found.object_id, recipe.limit, recipe.included)
        return _Result(recorded(data, step, step.domain(data.domain), n_rows), found)

    def _distances(self, task: CloudTask, data: RemoteTable, recipe: _Request) -> _Found | None:
        """The distances of all rows, or ``None`` if they are all reference rows."""

        def takes(duration: str, values: dict[str, Any]) -> str:
            rows, references = values["rows"], values["references"]
            return f"Comparing {rows:,} rows with {references:,} reference rows takes {duration}"

        metric = METRICS[recipe.metric_id]
        params = NeighborsParams(metric=metric.key, normalize=metric.normalize)
        inputs = {
            "data": task.resolve(data, "Data of Cloud Neighbors"),
            "reference": task.resolve(recipe.reference, "Reference of Cloud Neighbors"),
        }
        result = self.find(task, JobKind.NEIGHBORS, inputs, params, takes)
        if "distances" not in result.objects:
            return None
        object_id = result.objects["distances"].id
        return _Found(object_id, task.machine_id, recipe.metric_id, result.values)

    # ------------------------------------------------------------------
    # The result

    def show_result(self, result: _Result) -> None:
        """Send the neighbors, and say what the user should know about them."""
        self.run_ended()
        self.found = result.found
        if result.found is None:
            self.Warning.all_data_as_reference()
        else:
            self._describe(result.found.values)
        self.send_output(result.table)

    def _describe(self, values: dict[str, Any]) -> None:
        self.Warning.removed_references(shown=values["excluded"] > 0)
        self.Warning.imputing_data(shown=values["imputed"])
        self.Information.undefined(values["undefined"], shown=values["undefined"] > 0)
        for message, names in (
            (self.Information.as_numbers, values["as_numbers"]),
            (self.Information.left_out, values["left_out"]),
        ):
            message(_names(names), shown=bool(names))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudNeighbors).run()
