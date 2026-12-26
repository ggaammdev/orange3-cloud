"""Distance matrices that stay on the cloud machine.

A :class:`CloudDistances` is what Cloud Distances outputs: a reference to
Orange's ``DistMatrix`` computed and kept on the machine (an object ID),
with small metadata for the laptop: its shape, metric and axis, the table
it was computed from and, between columns, the column names. It holds no
values and no secrets, so it can be copied and pickled safely. Cloud
widgets pass its object ID to their jobs; :meth:`CloudDistances.download`
brings the matrix to this computer, for small ones.

:func:`check_memory` refuses, before the job runs, distances that don't fit
in the machine's free memory, :func:`check_linkage_memory` a clustering of
them, :func:`check_transformation_memory` a second matrix, :func:`check_file_memory` the
matrix in a file, and :func:`check_embedding_memory` the methods of Cloud Manifold Learning,
which compare all rows too; the machine checks again itself.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.client.providers.base import MachineType
from orangecontrib.cloud.client.providers.sizes import largest_memory_gb, smallest_machine_type
from orangecontrib.cloud.data.remote_table import RemoteTable, RemoteTableError
from orangecontrib.cloud.protocol.distance_files import file_too_large_message
from orangecontrib.cloud.protocol.distances import second_matrix_too_large_message
from orangecontrib.cloud.protocol.jobs import ManifoldParams
from orangecontrib.cloud.protocol.machine import InfoResponse
from orangecontrib.cloud.protocol.memory import (
    distances_memory_bytes,
    distances_too_large_message,
    embedding_memory_bytes,
    embedding_too_large_message,
    linkage_memory_bytes,
    linkage_too_large_message,
    mds_memory_bytes,
    mds_too_large_message,
    prepared_columns,
)

if TYPE_CHECKING:
    from Orange.data import Domain

    from orangecontrib.cloud.client.api import CloudClient

__all__ = [
    "CloudDistances",
    "DistancesTooLargeError",
    "DistancesUnavailableError",
    "check_embedding_memory",
    "check_file_memory",
    "check_linkage_memory",
    "check_mds_memory",
    "check_memory",
    "check_transformation_memory",
    "reading_matrix",
]

DISTANCES_UNAVAILABLE = (
    "These cloud distances are no longer available. Compute them again (Cloud Distances), or load "
    "their file again (Cloud Distance File)."
)
#: Share of the machine's free memory that a job may use (the machine stops
#: its worker at 95% of the worker's memory limit and lets jobs fill 90%).
FREE_SHARE = 0.9
#: Share of a machine size's memory that work can use (the rest: the system,
#: the API server, the worker's own memory and the table).
USABLE_SHARE = 0.85


class DistancesUnavailableError(RemoteTableError):
    """The machine that held the distances is gone, or it no longer has them."""

    def __init__(self, message: str = DISTANCES_UNAVAILABLE):
        super().__init__(message)


class DistancesTooLargeError(RemoteTableError):
    """The distances, or work that compares all rows, need more memory than the machine has
    free."""

    def __init__(self, message: str, needed_bytes: int):
        super().__init__(message)
        self.needed_bytes = needed_bytes


@contextlib.contextmanager
def reading_matrix() -> Iterator[None]:
    """In this block, an unknown ID means that the distances are no longer on the machine."""
    try:
        yield
    except CloudNotFoundError as exc:
        raise DistancesUnavailableError() from exc


@dataclass(frozen=True)
class CloudDistances:
    """A distance matrix stored on the machine (see the module's documentation)."""

    object_id: str  #: the ``DistMatrix``'s object ID on the machine
    n_items: int  #: rows (and columns) of the matrix
    metric: str  #: the metric's name as Orange shows it, e.g. "Euclidean (normalized)"
    axis: str  #: what was compared: "rows" or "columns"
    #: The table the distances were computed from. Get its ID with
    #: :func:`~.remote_table.resolve` each time: the machine may have dropped
    #: a derived table meanwhile, and then makes it again.
    table: RemoteTable = field(repr=False, compare=False)
    labels: tuple[str, ...] | None = None  #: the column names, between columns
    machine_id: str | None = None  #: the machine's ``MachineHandle.machine_id``
    size_bytes: int | None = None  #: size of the download (the pickle)

    def __str__(self) -> str:
        return f"{self.metric} distances between {self.n_items:,} {self.axis} (in the cloud)"

    @property
    def shape(self) -> tuple[int, int]:
        """The matrix's shape."""
        return self.n_items, self.n_items

    def resolve(self, machine_id: str | None = None) -> str:
        """The matrix's object ID, for jobs on the machine ``machine_id``.
        Raises :class:`DistancesUnavailableError` if it's on another machine."""
        if machine_id is not None and self.machine_id is not None and machine_id != self.machine_id:
            raise DistancesUnavailableError()
        return self.object_id

    def download(self, client: CloudClient, machine_id: str | None = None) -> Any:
        """Download Orange's ``DistMatrix`` (``GET /v1/objects/{id}``); only
        for small matrices."""
        object_id = self.resolve(machine_id)
        with reading_matrix():
            return client.get_object(object_id)


def check_memory(
    n_items: int,
    axis: str,
    metric: str,
    data_bytes: int,
    info: InfoResponse,
    sizes: Sequence[MachineType] = (),
) -> int:
    """The memory the distances need; raises :class:`DistancesTooLargeError`
    if that's more than the machine (``info``) can give a job. The message
    names the smallest of ``sizes`` (the provider's machine sizes) that would
    fit."""
    needed = distances_memory_bytes(n_items, metric, data_bytes)
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        message = distances_too_large_message(n_items, axis, needed, free)
        _too_large(message, needed, info, sizes)
    return needed


def check_mds_memory(
    n_items: int,
    axis: str,
    data_bytes: int | None,
    info: InfoResponse,
    sizes: Sequence[MachineType] = (),
) -> int:
    """The memory MDS of ``n_items`` needs (from data of ``data_bytes``, or
    from distances if ``None``); raises :class:`DistancesTooLargeError` as
    :func:`check_memory` does."""
    needed = mds_memory_bytes(n_items, data_bytes)
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        _too_large(mds_too_large_message(n_items, axis, needed, free), needed, info, sizes)
    return needed


def check_linkage_memory(
    distances: CloudDistances, linkage: str, info: InfoResponse, sizes: Sequence[MachineType] = ()
) -> int:
    """The memory that clustering the ``distances`` needs next to them; raises
    :class:`DistancesTooLargeError` as :func:`check_memory` does. The machine it names has
    room for the distances too, which have to be computed again there."""
    n_items = distances.n_items
    needed = linkage_memory_bytes(n_items, linkage)
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        message = linkage_too_large_message(n_items, linkage, distances.axis, needed, free)
        _too_large(message, needed + 8 * n_items**2, info, sizes)
    return needed


def check_transformation_memory(
    distances: CloudDistances, info: InfoResponse, sizes: Sequence[MachineType] = ()
) -> int:
    """The memory of a second matrix as large as the ``distances``; raises
    :class:`DistancesTooLargeError` as :func:`check_memory` does. The machine it names has
    room for both."""
    needed = 8 * distances.n_items**2
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        message = second_matrix_too_large_message(distances.n_items, distances.axis, needed, free)
        _too_large(message, 2 * needed, info, sizes)
    return needed


def check_file_memory(n_items: int, info: InfoResponse, sizes: Sequence[MachineType] = ()) -> int:
    """The memory of the distances between ``n_items`` that a file has; raises
    :class:`DistancesTooLargeError` as :func:`check_memory` does."""
    needed = 8 * n_items**2
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        _too_large(file_too_large_message(n_items, needed, free), needed, info, sizes)
    return needed


def check_embedding_memory(
    params: ManifoldParams,
    name: str,
    table: tuple[int, Domain],
    info: InfoResponse,
    sizes: Sequence[MachineType] = (),
) -> int:
    """The memory that embedding a ``table`` (its rows and columns) with the method called
    ``name`` needs; raises :class:`DistancesTooLargeError` as :func:`check_memory` does."""
    n_rows, domain = table
    needed = embedding_memory_bytes(params, n_rows, prepared_columns(domain))
    free = int(FREE_SHARE * info.memory_free_bytes)
    if needed > free:
        _too_large(embedding_too_large_message(name, n_rows, needed, free), needed, info, sizes)
    return needed


def _too_large(message: str, needed: int, info: InfoResponse, sizes: Sequence[MachineType]) -> None:
    """Raise :class:`DistancesTooLargeError`, naming one of ``sizes`` that fits."""
    size = smallest_machine_type(needed / USABLE_SHARE + info.memory_tables_bytes, sizes)
    if size is not None:
        message += f" The smallest that fits: {size.label} ({size.memory_gb:g} GB)."
    elif sizes:
        message += f" The largest machine has {largest_memory_gb(sizes):g} GB."
    raise DistancesTooLargeError(message, needed)
