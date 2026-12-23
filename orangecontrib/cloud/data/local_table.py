"""A table from this computer on its way to the machine (Cloud Upload).

:func:`prepare` finds out what is sent, without sending anything: the columns, with
the formulas and the table's notes (``attributes``) that can go along
(:mod:`~orangecontrib.cloud.protocol.local_columns`), and two names by content.
``key`` names the table, columns and values: the machine keeps it with the table, so
the same table is found there again whatever it is called and wherever it comes from,
also after Orange was restarted. ``content`` names only the values, and so their file
(:meth:`LocalTable.file`): the providers name an upload after the file's path, size
and time, which are always the same for the same values, so a file that is in the
user's storage already isn't uploaded again.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from Orange.data import Domain, Table

from orangecontrib.cloud.client.providers.base import state_dir
from orangecontrib.cloud.data.remote_table import CloudRef, RemoteTable
from orangecontrib.cloud.protocol.local_columns import (
    LocalColumns,
    different_columns,
    without_formulas,
)
from orangecontrib.cloud.protocol.table_file import (
    SUFFIX,
    content_key,
    other_objects,
    write_table,
)
from orangecontrib.cloud.protocol.tables import TableInfo

__all__ = ["LocalTable", "prepare"]

#: The folder for the files, in the add-on's private folder.
FILES_FOLDER = "table-files"
#: Files left behind (Orange crashed) go after this many seconds.
LEFTOVER_SECONDS = 24 * 3600

#: One lock per file being written and uploaded: the same table in two widgets
#: is one file.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_LOCK = threading.Lock()

#: ``progress(share)`` of the work done, from 0 to 1. It may raise to stop.
Progress = Callable[[float], None]


@dataclass
class LocalTable:
    """A table from this computer, ready to be sent."""

    table: Table
    columns: LocalColumns
    #: Text columns with values that aren't text, which are sent as text.
    as_text: list[str]
    content: str  #: names the values
    key: str  #: names the table: columns and values

    @property
    def file_name(self) -> str:
        """The file's name, which the user sees in the list of uploaded files."""
        columns = len(self.table.domain.variables) + len(self.table.domain.metas)
        return f"table-{len(self.table)}x{columns}-{self.content[:12]}{SUFFIX}"

    @contextmanager
    def file(self, progress: Progress) -> Iterator[Path]:
        """The table's file, which exists while the block runs."""
        folder = state_dir() / FILES_FOLDER
        folder.mkdir(mode=0o700, exist_ok=True)
        path = folder / self.file_name
        with _LOCKS_LOCK:
            lock = _LOCKS.setdefault(path.name, threading.Lock())
        while not lock.acquire(timeout=0.2):
            progress(0.0)  # stops when the task is cancelled
        try:
            _delete_leftovers(folder)
            write_table(self.table, path, progress)
            os.utime(path, (0, 0))  # part of the upload's name
            yield path
        finally:
            path.unlink(missing_ok=True)
            lock.release()

    def cloud_table(
        self, info: TableInfo, domain: Domain, machine_id: str
    ) -> tuple[RemoteTable, list[str]]:
        """The cloud table for the machine's ``info`` and ``domain``, and the
        names of the columns that lost their formula on the way. It has the
        local table's own columns, except these."""
        local = self.table.domain
        lost = different_columns(local, domain)
        ref = CloudRef(info.id, self.table.name, info.n_rows, machine_id)
        table = RemoteTable.placeholder(without_formulas(local, lost), ref, self.table.attributes)
        columns = (*local.variables, *local.metas)
        return table, [columns[i].name for i in lost]


def _delete_leftovers(folder: Path) -> None:
    for path in folder.iterdir():
        with contextlib.suppress(FileNotFoundError):  # another upload has just ended
            # Not the modification time, which is part of the uploads' names.
            if time.time() - path.stat().st_ctime > LEFTOVER_SECONDS:
                path.unlink()


def prepare(table: Table, progress: Progress | None = None) -> LocalTable:
    """What is sent for ``table``."""
    columns = LocalColumns.of(table.domain, table.attributes)
    content = content_key(table, progress)
    return LocalTable(table, columns, other_objects(table), content, columns.digest(content))
