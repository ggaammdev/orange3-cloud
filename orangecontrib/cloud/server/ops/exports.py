"""Tables saved for other programs (Cloud Save Data):

* ``POST /v1/tables/{id}/export`` starts an ``export_table`` job, which writes all rows
  of a table to a file on the machine (:mod:`~orangecontrib.cloud.server.table_writer`).
  The add-on downloads it as it does any file (:mod:`~orangecontrib.cloud.server.downloads`), or
* ``POST /v1/downloads/{id}/send`` starts a ``send_file`` job, which sends it, or some
  parts of it, to the links in the request (:mod:`~orangecontrib.cloud.server.links`).
"""

from __future__ import annotations

import base64
import os
from typing import Any

from fastapi import APIRouter, Request

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.exports import ExportRequest, SendFileRequest
from orangecontrib.cloud.protocol.jobs import JobInfo, JobKind
from orangecontrib.cloud.server.downloads import (
    downloads_folder,
    existing_file,
    file_path,
    new_file,
)
from orangecontrib.cloud.server.jobs import get_jobs
from orangecontrib.cloud.server.links import send_parts, send_to_session
from orangecontrib.cloud.server.table_writer import write_table
from orangecontrib.cloud.server.worker import JobContext, OperationError, operation

__all__ = ["export_table_operation", "router", "send_file_operation"]


@operation(JobKind.EXPORT_TABLE, public=False)
def export_table_operation(ctx: JobContext) -> dict[str, Any]:
    """Write all rows of the table ``inputs["data"]`` to a file in ``params["folder"]``,
    as ``params["request"]`` says. Values: ``download_id``, ``size_bytes`` and
    ``warnings``: what the file can't keep."""
    request: ExportRequest = ctx.params["request"]

    def progress(share: float) -> None:
        ctx.check_cancelled()
        ctx.progress(share, "Writing the file")

    suffix = f".{request.format.value}{'.gz' if request.gzip else ''}"
    with new_file(ctx.params["folder"], suffix, ctx.files) as (file_id, path):
        warnings = write_table(ctx.table("data"), str(path), request, progress)
        size = path.stat().st_size
    return {"download_id": file_id, "size_bytes": size, "warnings": warnings}


@operation(JobKind.SEND_FILE, public=False)
def send_file_operation(ctx: JobContext) -> dict[str, Any]:
    """Send the file ``params["file_id"]`` in ``params["folder"]`` as
    ``params["request"]`` says. Values: ``etags``, ``refused`` and, for a session,
    ``rest``: the bytes that the add-on sends, in base64."""
    request: SendFileRequest = ctx.params["request"]
    path = file_path(ctx.params["folder"], ctx.params["file_id"])
    if path is None:
        raise OperationError(ErrorCode.NOT_FOUND, "The file to send isn't there anymore.")
    size = path.stat().st_size
    session = request.session
    to_send = session.stop if session else sum(part.length for part in request.parts or ())

    def report(sent: int) -> None:
        os.utime(path)  # in use
        ctx.progress(sent / to_send if to_send else 1.0, "Sending the file")

    with open(path, "rb") as file:
        if session is None:
            sent = send_parts(file, request.parts or (), report, ctx.check_cancelled)
            return {"etags": sent.etags, "refused": sent.refused}
        sent = send_to_session(file, size, session, report, ctx.check_cancelled)
        file.seek(session.stop)
        rest = base64.b64encode(file.read()).decode()
    return {"etags": [], "refused": sent.refused, "rest": rest}


router = APIRouter()


@router.post("/tables/{table_id}/export", status_code=202, response_model=JobInfo)
def export_table(table_id: str, spec: ExportRequest, request: Request) -> JobInfo:
    """Start a job that writes all rows of a table to a file for other programs."""
    manager = get_jobs(request)
    manager.table_info(table_id)
    params = {"folder": str(downloads_folder(request)), "request": spec}
    return manager.submit(JobKind.EXPORT_TABLE.value, {"data": table_id}, params)


@router.post("/downloads/{download_id}/send", status_code=202, response_model=JobInfo)
def send_file(download_id: str, spec: SendFileRequest, request: Request) -> JobInfo:
    """Start a job that sends a file that a job wrote to storage."""
    existing_file(request, download_id)
    # The request itself, whose repr() leaves the links out: Dask logs a failed task's.
    params = {
        "folder": str(downloads_folder(request)),
        "file_id": download_id,
        "request": spec,
    }
    return get_jobs(request).submit(JobKind.SEND_FILE.value, {}, params)
