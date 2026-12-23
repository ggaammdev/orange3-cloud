"""Whole tables to and from the add-on's computer, as files of their values
(:mod:`orangecontrib.cloud.protocol.table_file`).

* ``POST /v1/tables/file`` starts a ``load_table_file`` job: the file, uploaded
  as the files that Cloud File loads are, becomes a table with the columns that
  come in the request (Cloud Upload), without the formulas that this machine
  can't use.
* ``POST /v1/tables/{id}/file`` starts a ``write_table_file`` job, which writes
  all rows of a table to a file in ``<data dir>/downloads``
  (Cloud Download). ``GET /v1/downloads/{id}`` serves it with ``Range``
  support, so that a download that broke off continues. The add-on deletes the
  file when it has it; of those left behind, the newest :data:`KEEP_FILES` stay.
"""

from __future__ import annotations

import os
import re
import zipfile
import zlib
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.jobs import JobInfo, JobKind
from orangecontrib.cloud.protocol.machine import DeleteResponse
from orangecontrib.cloud.protocol.memory import table_memory
from orangecontrib.cloud.protocol.table_file import SUFFIX, loaded_bytes, read_table, write_table
from orangecontrib.cloud.protocol.tables import TableFileRequest
from orangecontrib.cloud.server.errors import ApiError
from orangecontrib.cloud.server.jobs import get_jobs, read_multipart
from orangecontrib.cloud.server.resources import PeakMemory
from orangecontrib.cloud.server.room import make_room
from orangecontrib.cloud.server.sources import (
    check_disk_space,
    copy_to_disk,
    display_location,
    is_remote,
    local_path,
)
from orangecontrib.cloud.server.tables import check_location, data_dir, upload_path
from orangecontrib.cloud.server.worker import (
    JobContext,
    LoadedFrom,
    OperationError,
    new_id,
    operation,
)

__all__ = [
    "KEEP_FILES",
    "load_table_file_operation",
    "router",
    "write_table_file_operation",
]

#: Files for downloads that are kept until the add-on deletes them.
KEEP_FILES = 4
_DOWNLOAD_ID = re.compile(r"^d-[0-9a-f]{12}$")

#: Share of a load's progress bar for copying the file from the storage.
COPY_SHARE = 0.4

TOO_LARGE_MESSAGE = (
    "The table needs about {needed:.1f} GB of memory, but the machine has {free:.1f} GB "
    "free. Choose a larger machine size in Cloud settings, or upload less data."
)


# --------------------------------------------------------------------------
# Loading


def _read(ctx: JobContext, path: str, domain: Any, start: float) -> Any:
    """The table in the file at ``path``, if it fits in the memory."""
    needed = loaded_bytes(path)
    budget = make_room(ctx, needed)
    if needed > budget:
        message = TOO_LARGE_MESSAGE.format(needed=needed / 1024**3, free=budget / 1024**3)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)

    def progress(share: float) -> None:
        ctx.check_cancelled()
        ctx.progress(start + (1.0 - start) * share, "Loading the table")

    return read_table(path, domain, progress)


@operation(JobKind.LOAD_TABLE_FILE, public=False)
def load_table_file_operation(ctx: JobContext) -> dict[str, Any]:
    """Load the table ``table`` from its file and ``parts["columns"]``. Params:
    ``location``, ``source``, ``name``, ``content_key``, ``tmp_dir``."""
    p = ctx.params
    domain = ctx.parts["columns"].restored()
    path, start = local_path(p["location"]), 0.0
    with PeakMemory() as peak:
        try:
            if is_remote(p["location"]):
                start = COPY_SHARE
                path = copy_to_disk(
                    p["location"],
                    p["tmp_dir"],
                    lambda share, text: ctx.progress(COPY_SHARE * share, text),
                    ctx.check_cancelled,
                )
            table = _read(ctx, path, domain, start)
        except FileNotFoundError as exc:
            raise OperationError(ErrorCode.NOT_FOUND, f"File not found: {p['source']}") from exc
        except (ValueError, zipfile.BadZipFile, zlib.error, KeyError) as exc:
            message = f"Can't read the table from {p['source']}: {exc}"
            raise OperationError(ErrorCode.BAD_REQUEST, message) from exc
        finally:
            if is_remote(p["location"]) and os.path.exists(path):
                os.unlink(path)
    table.attributes = ctx.parts["columns"].table_attributes()
    # What the values themselves take isn't on top of the table.
    extra = max(0, peak.extra_bytes - table_memory(table))
    loaded_from = LoadedFrom(p["source"], None, extra)
    info = ctx.add_table("table", table, table_name=p["name"], loaded_from=loaded_from)
    info.content_key = p["content_key"]
    return {"rows": len(table)}


# --------------------------------------------------------------------------
# Writing


def _prune(folder: Path) -> None:
    """Delete all but the newest files, to make place for one more."""
    files = sorted(folder.glob(f"*{SUFFIX}"), key=lambda path: path.stat().st_mtime, reverse=True)
    for old in files[KEEP_FILES - 1 :]:
        old.unlink(missing_ok=True)


@operation(JobKind.WRITE_TABLE_FILE, public=False)
def write_table_file_operation(ctx: JobContext) -> dict[str, Any]:
    """Write all rows of the table ``inputs["data"]`` to a file in
    ``params["folder"]``. Values: ``download_id`` and ``size_bytes``."""
    table, folder = ctx.table("data"), Path(ctx.params["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    _prune(folder)
    check_disk_space([table_memory(table)], str(folder))
    download_id = new_id("d")
    path = folder / f"{download_id}{SUFFIX}"

    def progress(share: float) -> None:
        ctx.check_cancelled()
        ctx.progress(share, "Writing the table to a file")

    unfinished = path.with_suffix(".tmp")
    try:
        write_table(table, unfinished, progress)
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)
    return {"download_id": download_id, "size_bytes": path.stat().st_size}


# --------------------------------------------------------------------------
# Routes

router = APIRouter()


@router.post("/tables/file", status_code=202, response_model=JobInfo)
async def load_table_file(request: Request) -> JobInfo:
    """Start a job that loads a table from the add-on's computer."""
    manager = get_jobs(request)
    spec, parts = await read_multipart(request, TableFileRequest, ("columns",))
    if spec.upload_id is not None:
        location, source = str(upload_path(request, spec.upload_id)), f"upload:{spec.upload_id}"
    else:
        check_location(spec.uri)
        location, source = spec.uri, display_location(spec.uri)
    tmp_dir = data_dir(request) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "location": location,
        "source": source,
        "name": spec.name,
        "content_key": spec.content_key,
        "tmp_dir": str(tmp_dir),
    }
    return await run_in_threadpool(manager.submit, JobKind.LOAD_TABLE_FILE.value, {}, params, parts)


@router.post("/tables/{table_id}/file", status_code=202, response_model=JobInfo)
def write_table_file(table_id: str, request: Request) -> JobInfo:
    """Start a job that writes all rows of a table to a file to download."""
    manager = get_jobs(request)
    manager.table_info(table_id)
    params = {"folder": str(_downloads(request))}
    return manager.submit(JobKind.WRITE_TABLE_FILE.value, {"data": table_id}, params)


def _downloads(request: Request) -> Path:
    return data_dir(request) / "downloads"


def _download_path(request: Request, download_id: str) -> Path:
    path = _downloads(request) / f"{download_id}{SUFFIX}"
    if not _DOWNLOAD_ID.match(download_id) or not path.is_file():
        raise ApiError(ErrorCode.NOT_FOUND, f"No download with ID '{download_id}'.")
    return path


@router.get("/downloads/{download_id}")
def download_file(download_id: str, request: Request) -> FileResponse:
    """A file that a job wrote; ``Range`` requests continue a download."""
    return FileResponse(_download_path(request, download_id))


@router.delete("/downloads/{download_id}", response_model=DeleteResponse)
def delete_download(download_id: str, request: Request) -> DeleteResponse:
    """Delete a file that a job wrote."""
    _download_path(request, download_id).unlink(missing_ok=True)
    return DeleteResponse(id=download_id)
