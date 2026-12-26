"""The base of the widgets that make a distance matrix, which stays on the machine: Cloud
Distances, Cloud Distance Transformation and Cloud Distance File. It also says what the status
bar shows of one.

A subclass calls :meth:`~OWCloudDistancesOutput.clear_output` before a run, which then deletes the
matrix that the widget sent before, and :meth:`~OWCloudDistancesOutput.send_distances` after it.
"""

from __future__ import annotations

from Orange.widgets.widget import Output
from orangewidget.utils.signals import PartialSummary, summarize

from orangecontrib.cloud.client.providers.sizes import DISK_DEFAULT_GB
from orangecontrib.cloud.data.cloud_distances import CloudDistances, DistancesTooLargeError
from orangecontrib.cloud.gui.machine_size import SizeNeed, size_hints
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget

__all__ = ["OWCloudDistancesOutput", "matrix_size", "summarize_cloud_distances"]


@summarize.register
def summarize_cloud_distances(distances: CloudDistances) -> PartialSummary:
    """The summary of an input or output in Orange's canvas."""
    return PartialSummary(f"{distances.n_items:,}×{distances.n_items:,}", str(distances))


def matrix_size(n_items: int) -> str:
    """The memory of the distances between ``n_items``, in words."""
    n_bytes = 8 * n_items**2
    gb = n_bytes / 1024**3
    return f"{gb:.1f} GB" if gb >= 0.1 else f"{n_bytes / 1024**2:.1f} MB"


class OWCloudDistancesOutput(OWCloudBaseWidget, openclass=True):
    """Base class of these widgets (see the module's documentation)."""

    class Outputs:
        distances = Output(
            "Distances",
            CloudDistances,
            dynamic=False,
            doc="The distance matrix, kept on the cloud machine.",
        )

    def __init__(self):
        super().__init__()
        #: What the widget has sent.
        self.output: CloudDistances | None = None

    def still_used(self) -> set[str]:
        return set() if self.output is None else {self.output.object_id}

    def clear_output(self) -> None:
        """Send nothing, and take the messages back. The matrix that the widget made is
        deleted at the next run."""
        self.output = None
        self.Outputs.distances.send(None)
        self._clear_cloud_messages()
        size_hints().set(self, None)

    def send_distances(self, distances: CloudDistances) -> None:
        """Send the ``distances``."""
        self.output = distances
        self.Outputs.distances.send(distances)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        if isinstance(ex, DistancesTooLargeError):
            # The Cloud settings' size picker suggests a machine that fits.
            need = SizeNeed(ex.needed_bytes, ex.needed_bytes, DISK_DEFAULT_GB, self.name)
            size_hints().set(self, need)
