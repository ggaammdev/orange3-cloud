"""The base of Cloud DBSCAN and Cloud Louvain Clustering, which find the clusters of a cloud
table's rows in two jobs.

The first job compares the rows, which takes most of the time, and leaves what the second one
needs on the machine (:class:`Compared`). The second job finds the clusters. So the settings that
matter only for it, such as the distance that the user chooses in Cloud DBSCAN's plot, take a
small part of the time. The output is a recorded step that adds the clusters to the table
(:mod:`~orangecontrib.cloud.protocol.recipes.clusters`).
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Any, NamedTuple

from Orange.data import Table
from Orange.widgets.utils.annotated_data import ANNOTATED_DATA_SIGNAL_NAME
from Orange.widgets.widget import Msg, Output
from pydantic import BaseModel

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table, recorded
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.widgets.finding import OWCloudFindingWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["ClusteredTable", "Compared", "OWCloudClusteringWidget", "Request"]

log = logging.getLogger(__name__)


class Compared(NamedTuple):
    """What the first job left on the machine, and its values."""

    object_id: str
    machine_id: str | None
    params: BaseModel
    values: dict[str, Any]


class Request(NamedTuple):
    """What the machine has to do."""

    params: BaseModel
    #: What the rows were compared for already, if that is of use.
    compared: Compared | None
    #: What a subclass needs in the worker thread for the second job.
    settings: Any


class ClusteredTable(NamedTuple):
    """The output, and the second job's object and values."""

    table: RemoteTable
    object_id: str
    machine_id: str | None
    values: dict[str, Any]


class OWCloudClusteringWidget(OWCloudFindingWidget, openclass=True):
    """Base class of these widgets (see the module's documentation)."""

    class Outputs:
        annotated_data = Output(
            ANNOTATED_DATA_SIGNAL_NAME, Table, doc="The cloud table with the cluster of each row."
        )

    class Error(OWCloudFindingWidget.Error):
        no_features = Msg("The data does not contain any features.")

    #: The two jobs, and the name of what the first one leaves for the second one.
    compare_kind: JobKind
    cluster_kind: JobKind
    left_as: str
    #: The step that adds the clusters: a class of
    #: :mod:`~orangecontrib.cloud.protocol.recipes.clusters`.
    recipe_class: type

    def __init__(self):
        super().__init__()
        self.compared: Compared | None = None
        #: Whether the last run was only to compare the rows (:meth:`compare_only`).
        self._only_compares = False

    # ------------------------------------------------------------------
    # What a widget says about its jobs

    @abstractmethod
    def compare_params(self) -> BaseModel:
        """The params of the first job, for the widget's settings."""

    @abstractmethod
    def cluster_settings(self) -> Any:
        """The settings for the second job."""

    @abstractmethod
    def cluster_params(self, settings: Any, compared: Compared) -> BaseModel:
        """The params of the second job. It runs in the worker thread."""

    def on_compared(self, compared: Compared) -> None:
        """The rows are compared: the first job has ended."""

    # ------------------------------------------------------------------
    # The run

    def data_changed(self) -> None:
        super().data_changed()
        self.compared = None

    def still_used(self) -> set[str]:
        used = super().still_used()
        return used if self.compared is None else used | {self.compared.object_id}

    def check(self) -> bool:
        has_features = bool(self.data.domain.attributes)
        self.Error.no_features(shown=not has_features)
        return super().check() and has_features

    def recipe(self) -> Request:
        """What to ask the machine for."""
        self._only_compares = False
        params = self.compare_params()
        if self.compared is not None and self.compared[1:3] != (self.machine_id, params):
            self.compared = None
        return Request(params, self.compared, self.cluster_settings())

    def compute(self, task: CloudTask, data: RemoteTable, recipe: Request) -> ClusteredTable:
        """Compare the rows if necessary, find the clusters, and record the output's step."""
        if recipe.compared is not None:
            try:
                return self._find_clusters(task, data, recipe, recipe.compared)
            except CloudNotFoundError as exc:  # e.g. the machine's worker restarted
                log.info("What the rows were compared for is gone, comparing again: %s", exc)
                task.begin_here()
        return self._find_clusters(task, data, recipe, self._compare(task, data, recipe))

    def _find_clusters(
        self, task: CloudTask, data: RemoteTable, recipe: Request, compared: Compared
    ) -> ClusteredTable:
        """Run the second job."""

        def takes(duration: str, values: dict[str, Any]) -> str:
            return f"Finding the clusters of {values['rows']:,} rows takes {duration}"

        inputs = {self.left_as: compared.object_id}
        params = self.cluster_params(recipe.settings, compared)
        result = self.find(task, self.cluster_kind, inputs, params, takes)
        object_id, values = result.objects["clusters"].id, result.values
        step = self.recipe_class(object_id, values["clusters"])
        table = recorded(data, step, step.domain(data.domain), values["rows"])
        return ClusteredTable(table, object_id, task.machine_id, values)

    def _compare(self, task: CloudTask, data: RemoteTable, recipe: Request) -> Compared:
        """Run the first job, and tell the widget at once: its result is of use also if the
        user changes something before the second one ends."""

        def takes(duration: str, values: dict[str, Any]) -> str:
            return f"Comparing {values['rows']:,} rows with each other takes {duration}"

        inputs = {"data": task.resolve(data)}
        result = self.find(task, self.compare_kind, inputs, recipe.params, takes)
        object_id = result.objects[self.left_as].id
        compared = Compared(object_id, task.machine_id, recipe.params, result.values)
        task.send_partial(compared)
        return compared

    def compare_only(self) -> None:
        """Compare the rows with the present settings, and wait for Apply with the clusters.
        The output stays as it is, also if this fails."""
        if not self.can_compute() or not self.check():
            return
        data, recipe = self.data, self.recipe()
        self._only_compares = True
        self.run_cloud(
            lambda task: self._compare(task, data, recipe), on_done=lambda compared: None
        )

    def run_again(self) -> None:
        if self._only_compares:
            self.compare_only()
        else:
            super().run_again()

    def drop_results(self) -> None:
        if not self._only_compares:
            super().drop_results()

    def sends_found(self) -> bool:
        """A plot isn't worth the clusters that are sent."""
        return not self._only_compares and super().sends_found()

    def can_compute(self) -> bool:
        """Whether there is a cloud table to compute with."""
        return self.data is not None and is_cloud_table(self.data)

    def on_partial_result(self, result: str | Compared) -> None:
        """How long the run will take, or what the rows were compared for."""
        if isinstance(result, str):
            super().on_partial_result(result)
            return
        self.run_ended()
        self.compared = result
        self.on_compared(result)

    # ------------------------------------------------------------------
    # The result

    def show_result(self, result: ClusteredTable) -> None:
        """Send the table with the clusters."""
        self.run_ended()
        self.send_output(result.table, result)

    def send_output(self, table: Table | None, found: ClusteredTable | None = None) -> None:
        """Send the clusters that a job ``found``, or nothing."""
        self.output, self.found = table, found
        self.Outputs.annotated_data.send(table)
        self.clusters_changed()

    def clusters_changed(self) -> None:
        """Say what was found (:attr:`found`), or that there is nothing."""
