"""Distance matrices from and to files (Cloud Distance File, Cloud Save Distance Matrix):

* ``POST /v1/distances`` starts a ``load_distances`` job, which reads a file
  (:mod:`~orangecontrib.cloud.server.distance_reader`) that was uploaded, or that is at a URL or
  in storage.
* ``POST /v1/distances/{id}/export`` starts an ``export_distances`` job, which writes one
  (:mod:`~orangecontrib.cloud.server.distance_writer`). The add-on gets it as it gets a table
  that was saved (:mod:`.exports`).

Distances always come with the table of what they are between, because the widgets that use them
label and select its rows or columns. Those of a file get a small one: with a row for each item
and its label as a meta column, as in Orange, or, between columns, with a column for each item
and no rows.
"""

from __future__ import annotations

import os
import time
import zipfile
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
from fastapi import APIRouter, Request

from orangecontrib.cloud.protocol.distance_files import (
    DistanceFormat,
    ExportDistancesRequest,
    LoadDistancesRequest,
    file_too_large_message,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobInfo, JobKind, ObjectKind
from orangecontrib.cloud.server.distance_reader import FileDistances, read_distances
from orangecontrib.cloud.server.distance_writer import write_distances
from orangecontrib.cloud.server.downloads import downloads_folder, new_file
from orangecontrib.cloud.server.errors import ApiError
from orangecontrib.cloud.server.jobs import get_jobs
from orangecontrib.cloud.server.ops.distance_cells import distances_manager
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.sources import (
    copy_to_disk,
    display_location,
    file_name,
    is_remote,
    local_path,
)
from orangecontrib.cloud.server.tables import check_location, data_dir, upload_path
from orangecontrib.cloud.server.worker import (
    JobContext,
    LoadedFrom,
    OperationError,
    operation,
)

__all__ = ["export_distances_operation", "load_distances_operation", "router"]

#: Share of a load's progress bar for copying the file to the machine.
COPY_SHARE = 0.4
#: What the readers, also Python's of archives, raise for a file that isn't what its name says.
UNREADABLE = (
    ValueError,
    zipfile.BadZipFile,
    zlib.error,
    LookupError,
    TypeError,
    AttributeError,
    ArithmeticError,
    EOFError,
    NotImplementedError,
    RuntimeError,
    SyntaxError,  # of XML
    OSError,  # of the archive, or no answer from where the file is
)


# --------------------------------------------------------------------------
# Loading


def items_table(found: FileDistances) -> Any:
    """The table of what the distances are between (see the module's documentation)."""
    from Orange.data import ContinuousVariable, Domain, StringVariable, Table
    from Orange.data.util import get_unique_names_duplicates

    n, labels = len(found.matrix), found.labels
    if found.axis == 0:
        names = [label or "?" for label in labels or map(str, range(1, n + 1))]
        names = get_unique_names_duplicates(names)
        return Table.from_domain(Domain([ContinuousVariable(name) for name in names]))
    if labels is None:
        return Table.from_numpy(Domain([]), np.empty((n, 0)))
    metas = np.array(labels, dtype=object)[:, None]
    return Table.from_numpy(
        Domain([], metas=[StringVariable("label")]), np.empty((n, 0)), metas=metas
    )


def _room(ctx: JobContext) -> Callable[[int, int], None]:
    def room(needed: int, n_items: int) -> None:
        budget = make_room(ctx, needed)
        if needed > budget:
            message = file_too_large_message(n_items, needed, budget)
            raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)

    return room


def _read(ctx: JobContext) -> FileDistances:
    """The distances in the job's file, which is on the disk or is copied there first."""
    p = ctx.params
    remote = is_remote(p["location"])
    path, start = local_path(p["location"]), COPY_SHARE if remote else 0.0

    def progress(share: float) -> None:
        ctx.check_cancelled()
        ctx.progress(start + (1 - start) * share, "Reading the distances")

    try:
        if remote:
            path = copy_to_disk(
                p["location"],
                p["tmp_dir"],
                lambda share, text: ctx.progress(COPY_SHARE * share, text),
                ctx.check_cancelled,
            )
        return read_distances(path, p["format"], p["auto_symmetric"], _room(ctx), progress)
    except FileNotFoundError as exc:
        raise OperationError(ErrorCode.NOT_FOUND, f"File not found: {p['source']}") from exc
    except UNREADABLE as exc:
        reason = exc if isinstance(exc, ValueError) else f"the file is damaged ({exc})"
        message = f"Can't read distances from {p['name']}: {reason}"
        raise OperationError(ErrorCode.BAD_REQUEST, message) from exc
    finally:
        if remote and os.path.exists(path):
            os.unlink(path)


@operation(JobKind.LOAD_DISTANCES, public=False)
def load_distances_operation(ctx: JobContext) -> dict[str, Any]:
    """Read a distance matrix from a file. Params: ``location``, ``source``, ``name``,
    ``format``, ``auto_symmetric``, ``tmp_dir``.

    Result: object ``distances``, a ``DistMatrix``, table ``items``, what the distances are
    between, and values ``items``, ``axis``, ``labels`` (between columns, their names),
    ``missing`` (how many distances the file doesn't have), ``notes`` and ``seconds``.
    """
    from Orange.misc import DistMatrix

    started = time.perf_counter()
    found = _read(ctx)
    items, name = items_table(found), ctx.params["name"]
    ctx.add_table(
        "items", items, table_name=name, loaded_from=LoadedFrom(ctx.params["source"], None)
    )
    matrix = DistMatrix(found.matrix, items, None, found.axis)
    ctx.add_object("distances", matrix, ObjectKind.DISTANCES, f"Distances from {name}")
    names = [var.name for var in items.domain.attributes] if found.axis == 0 else None
    return {
        "items": len(matrix),
        "axis": "rows" if found.axis else "columns",
        "labels": names,
        "missing": found.missing,
        "notes": found.notes,
        "seconds": time.perf_counter() - started,
    }


# --------------------------------------------------------------------------
# Writing


@operation(JobKind.EXPORT_DISTANCES, public=False)
def export_distances_operation(ctx: JobContext) -> dict[str, Any]:
    """Write the distances ``inputs["distances"]`` to a file in ``params["folder"]``, in the
    format ``params["format"]``. Values: ``download_id``, ``size_bytes`` and ``warnings``: what
    the file can't keep."""
    matrix, fmt = ctx.object("distances"), ctx.params["format"]

    def progress(share: float) -> None:
        ctx.check_cancelled()
        ctx.progress(share, "Writing the file")

    with new_file(ctx.params["folder"], f".{fmt.value}", ctx.files) as (file_id, path):
        warnings = write_distances(matrix, str(path), fmt, progress)
        size = path.stat().st_size
    return {"download_id": file_id, "size_bytes": size, "warnings": warnings}


# --------------------------------------------------------------------------
# Routes

router = APIRouter()


def _format(location: str, fmt: DistanceFormat | None) -> DistanceFormat:
    """The file's format: from its name unless given."""
    extension = file_name(location).lower().rpartition(".")[2]
    try:
        return fmt or DistanceFormat(extension)
    except ValueError:
        message = f"Unknown file type: '{file_name(location)}'. The formats are .dst and .xlsx."
        raise ApiError(ErrorCode.BAD_REQUEST, message) from None


@router.post("/distances", status_code=202, response_model=JobInfo)
def load_distances(body: LoadDistancesRequest, request: Request) -> JobInfo:
    """Start a job that reads a distance matrix from a file."""
    manager = get_jobs(request)
    if body.upload_id is not None:
        location, source = str(upload_path(request, body.upload_id)), f"upload:{body.upload_id}"
    else:
        check_location(body.uri)
        location, source = body.uri, display_location(body.uri)
    tmp_dir = data_dir(request) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "location": location,
        "source": source,
        "name": body.name or file_name(location),
        "format": _format(location, body.format),
        "auto_symmetric": body.auto_symmetric,
        "tmp_dir": str(tmp_dir),
    }
    return manager.submit(JobKind.LOAD_DISTANCES.value, params=params)


@router.post("/distances/{object_id}/export", status_code=202, response_model=JobInfo)
def export_distances(object_id: str, body: ExportDistancesRequest, request: Request) -> JobInfo:
    """Start a job that writes a distance matrix to a file."""
    manager = distances_manager(request, object_id)
    params = {"folder": str(downloads_folder(request)), "format": body.format}
    return manager.submit(JobKind.EXPORT_DISTANCES.value, {"distances": object_id}, params)
