"""The base of the widgets that make a distance matrix, which stays on the machine: Cloud
Distances, Cloud Distance Transformation and Cloud Distance File. It also says what the status
bar shows of one.

A subclass calls :meth:`~OWCloudDistancesOutput.clear_output` before a run, whose work deletes
:meth:`~OWCloudDistancesOutput.take_stale`, and :meth:`~OWCloudDistancesOutput.send_distances`
after it.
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
        #: What the widget has sent, and whether it is its own matrix: the one that it got
        #: may also go on as it is.
        self.output: CloudDistances | None = None
        self._is_own = False
        #: Matrices on the machine to delete at the next run: (machine ID, ID).
        self._stale: list[tuple[str | None, str]] = []

    def clear_output(self) -> None:
        """Send nothing, and take the messages back. The matrix that the widget made is
        deleted at the next run."""
        if self.output is not None and self._is_own:
            self._stale.append((self.output.machine_id, self.output.object_id))
        self.output = None
        self.Outputs.distances.send(None)
        self._clear_cloud_messages()
        size_hints().set(self, None)

    def take_stale(self) -> list[str]:
        """The IDs of the matrices on this machine that can go now."""
        handle = self.session.handle
        machine_id = handle.machine_id if handle is not None else None
        stale = [i for m, i in self._stale if m == machine_id]
        self._stale = []
        return stale

    def send_distances(self, distances: CloudDistances, is_own: bool = True) -> None:
        """Send the ``distances``. ``is_own``: whether they were made for this widget."""
        self.output, self._is_own = distances, is_own
        self.Outputs.distances.send(distances)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        if isinstance(ex, DistancesTooLargeError):
            # The Cloud settings' size picker suggests a machine that fits.
            need = SizeNeed(ex.needed_bytes, ex.needed_bytes, DISK_DEFAULT_GB, self.name)
            size_hints().set(self, need)
