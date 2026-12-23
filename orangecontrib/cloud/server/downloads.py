"""The files that jobs write for the add-on, in ``<data dir>/downloads``: whole tables
(Cloud Download) and tables saved for other programs (Cloud Save Data).

A job writes its file with :func:`new_file`. ``GET /v1/downloads/{id}`` serves it with
``Range`` support, so that a download that broke off continues, and Cloud Save Data can
have it sent to storage instead (:mod:`.ops.exports`). The add-on deletes the file when
it is done with it. Of those left behind, the newest :data:`KEEP_FILES` stay, and any
that was used in the last :data:`KEEP_SECONDS`: several widgets may write files at once.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.machine import DeleteResponse
from orangecontrib.cloud.server.errors import ApiError
from orangecontrib.cloud.server.tables import data_dir
from orangecontrib.cloud.server.worker import new_id

__all__ = [
    "KEEP_FILES",
    "KEEP_SECONDS",
    "downloads_folder",
    "existing_file",
    "file_path",
    "new_file",
    "router",
]

KEEP_FILES = 4
KEEP_SECONDS = 600

_ID = re.compile(r"^d-[0-9a-f]{12}$")
#: What the names of files end with while they are written.
_UNFINISHED = ".unfinished"
#: Seconds without a new byte after which nobody writes such a file anymore: its job was
#: killed with the worker.
UNFINISHED_SECONDS = 3600


def downloads_folder(request: Request) -> Path:
    """The folder for the files."""
    return data_dir(request) / "downloads"


def _modified(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:  # deleted meanwhile
        return 0.0


def _prune(folder: Path) -> None:
    """Delete the files left behind, to make place for one more."""
    files = []
    for path in folder.iterdir():
        if not path.name.endswith(_UNFINISHED):
            files.append(path)
        elif time.time() - _modified(path) > UNFINISHED_SECONDS:
            path.unlink(missing_ok=True)
    times = sorted(((_modified(path), path) for path in files), reverse=True)
    for modified, path in times[KEEP_FILES - 1 :]:
        if time.time() - modified > KEEP_SECONDS:
            path.unlink(missing_ok=True)


@contextmanager
def new_file(folder: str | Path, suffix: str, files: list[Path]) -> Iterator[tuple[str, Path]]:
    """The ID of a new file whose name ends with ``suffix``, and the path where the
    block writes it. It gets its place when the block ends, and goes if that fails.
    ``files`` (the job's, :attr:`.JobContext.files`) gets the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _prune(folder)
    file_id = new_id("d")
    path = folder / f"{file_id}{suffix}"
    unfinished = folder / f"{path.name}{_UNFINISHED}"
    try:
        yield file_id, unfinished
        os.replace(unfinished, path)
        files.append(path)
    finally:
        unfinished.unlink(missing_ok=True)


def file_path(folder: str | Path, file_id: str) -> Path | None:
    """Where the file is (``None``: there is none); it counts as used now."""
    found = list(Path(folder).glob(f"{file_id}.*")) if _ID.match(file_id) else []
    for path in found:
        if not path.name.endswith(_UNFINISHED):
            os.utime(path)
            return path
    return None


def existing_file(request: Request, file_id: str) -> Path:
    """Where the file is; ``404`` if there is none."""
    path = file_path(downloads_folder(request), file_id)
    if path is None:
        raise ApiError(ErrorCode.NOT_FOUND, f"No download with ID '{file_id}'.")
    return path


router = APIRouter()


@router.get("/downloads/{download_id}")
def download_file(download_id: str, request: Request) -> FileResponse:
    """A file that a job wrote; ``Range`` requests continue a download."""
    path = existing_file(request, download_id)
    # The file never changes. By default its ETag would have the time of its last use.
    return FileResponse(path, headers={"ETag": f'"{download_id}"'})


@router.delete("/downloads/{download_id}", response_model=DeleteResponse)
def delete_download(download_id: str, request: Request) -> DeleteResponse:
    """Delete a file that a job wrote."""
    existing_file(request, download_id).unlink(missing_ok=True)
    return DeleteResponse(id=download_id)
