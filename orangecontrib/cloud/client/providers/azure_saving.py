"""Saving files in Azure Blob Storage (:mod:`~orangecontrib.cloud.client.providers.saving`).

A file goes up as the blocks of one blob. The machine gets a link with a user delegation
SAS for each: signed with a key that the user's sign-in gets, for this one blob, only to
write, for a quarter of an hour. The add-on then puts the blocks together (commits them),
which makes the file. So a file can have 50,000 blocks, whatever its size; a single link
for all of it couldn't take more than 5,000 MiB.

Azure commits only if the file at the place is still the one that was there when the save
began, or if there is none (``If-Match``, ``If-None-Match``).

Blocks that are never committed cost storage, and Azure deletes them only after a week.
Azure has no request that drops them, but it takes a blob with nothing else for one that
can be deleted, and they go with it. Those next to a file that a save was to replace stay
until the file is next written, or for the week: dropping them would change the file.
"""

from __future__ import annotations

import base64
import datetime
import secrets
import time
from functools import partial
from typing import Any
from urllib.parse import quote

from orangecontrib.cloud.client.providers.azure_storage import (
    CLOCK_SKEW,
    CONTAINER,
    AzBlob,
    AzureStorage,
    NotFoundError,
    UploadGoneError,
    block_id,
    block_size,
    parse_az_uri,
)
from orangecontrib.cloud.client.providers.base import StatusCallback, StoredFile
from orangecontrib.cloud.client.providers.saving import (
    LINKS_AT_ONCE,
    PART_BYTES,
    SAVED_FOLDER,
    FileSave,
    PlaceChangedError,
    StoragePlaces,
    part_ranges,
    retried,
)
from orangecontrib.cloud.client.providers.uploads import ConditionError
from orangecontrib.cloud.protocol.exports import FilePart, SendFileRequest

__all__ = ["LINK_SECONDS", "AzurePlaces", "AzureSave"]

#: Seconds that a link lives.
LINK_SECONDS = 15 * 60
#: After a cancel, blocks are looked for again after so many seconds, until none came.
LATE_SECONDS, LATE_TRIES = 1.0, 5
#: The ETag of no file. Azure compares it only if there is one.
_NO_FILE = '"0x0"'


class AzurePlaces(StoragePlaces):
    """The places in Blob Storage that the signed-in user can write to."""

    def __init__(self, storage: AzureStorage):
        self.storage = storage

    def folder(self, create: str | None = None, on_status: StatusCallback | None = None) -> str:
        account = self.storage.prepare(create, on_status)
        folder = AzBlob(account, CONTAINER, SAVED_FOLDER)
        self.storage.wait_for_role(folder, on_status)
        return folder.uri

    def find(self, uri: str) -> StoredFile | None:
        try:
            head = self.storage.head(uri)
        except NotFoundError:
            return None
        updated = head.last_modified
        return StoredFile(
            uri=uri,
            name=uri.rsplit("/", 1)[-1],
            size_bytes=int(head.size or 0),
            updated=updated.isoformat(timespec="seconds") if updated else "",
            version=head.etag,
        )

    def start(self, uri: str, size: int, replaces: StoredFile | None = None) -> AzureSave:
        return AzureSave(self.storage, parse_az_uri(uri), size, replaces)


class AzureSave(FileSave):
    """The blocks of one blob."""

    def __init__(
        self, storage: AzureStorage, target: AzBlob, size: int, replaces: StoredFile | None
    ):
        super().__init__(target.uri, size)
        self.storage = storage
        self.target = target
        self.replaces = replaces
        self.parts = part_ranges(size, block_size(size, PART_BYTES))
        self.session = secrets.token_hex(4)  # the start of its blocks' names
        self.done = 0  #: blocks that Azure has, the first ones

    def _links(self, numbers: range) -> list[str]:
        """Links that each take the block with one of the ``numbers`` (from 1)."""
        from azure.storage.blob import BlobSasPermissions, generate_blob_sas

        target = self.target
        now = datetime.datetime.now(datetime.timezone.utc)
        sas = generate_blob_sas(
            target.account,
            target.container,
            target.name,
            user_delegation_key=self.storage.delegation_key(target.account, now),
            permission=BlobSasPermissions(write=True),
            start=now - CLOCK_SKEW,
            expiry=now + datetime.timedelta(seconds=LINK_SECONDS),
            protocol="https",
        )
        url = self.storage.blob(target).url
        names = [base64.b64encode(block_id(self.session, n).encode()).decode() for n in numbers]
        return [f"{url}?{sas}&comp=block&blockid={quote(name, safe='')}" for name in names]

    def next_request(self) -> SendFileRequest | None:
        ranges = self.parts[self.done : self.done + LINKS_AT_ONCE]
        if not ranges:
            return None
        links = self._links(range(self.done + 1, self.done + len(ranges) + 1))
        return SendFileRequest(
            parts=[
                FilePart(url=url, offset=offset, length=length, with_md5=True)
                for url, (offset, length) in zip(links, ranges, strict=True)
            ]
        )

    def sent(self, values: dict[str, Any]) -> int:
        before, self.done = self.done, self.done + len(values["etags"])
        return sum(length for _, length in self.parts[before : self.done])

    def finish(self) -> None:
        from azure.core import MatchConditions
        from azure.storage.blob import BlobBlock, ContentSettings

        condition: dict[str, Any] = {"match_condition": MatchConditions.IfMissing}
        if self.replaces is not None:
            condition = {
                "match_condition": MatchConditions.IfNotModified,
                "etag": self.replaces.version,
            }
        commit = partial(
            self.storage.blob(self.target).commit_block_list,
            [BlobBlock(block_id(self.session, n + 1)) for n in range(len(self.parts))],
            content_settings=ContentSettings(content_type="application/octet-stream"),
            **condition,
        )
        call = partial(self.storage.call, "finish the save", self.target.account, commit)
        try:
            retried(call, self.storage.retry_delays, "Azure")
        except (ConditionError, UploadGoneError) as exc:
            # So Azure also answers when it is asked a second time, because its answer
            # that the blocks were committed got lost.
            if self._is_there():
                return
            if isinstance(exc, ConditionError):
                raise PlaceChangedError(self.uri) from None
            raise

    def _is_there(self) -> bool:
        """Whether the file at the place has this save's blocks."""
        blob = self.storage.blob(self.target)
        try:
            committed, _ = self.storage.call(
                "check the save", self.target.account, partial(blob.get_block_list, "committed")
            )
        except NotFoundError:
            return False
        return bool(committed) and all(b.id.startswith(self.session) for b in committed)

    def abort(self) -> None:
        """Drop the blocks, unless there is a file at the place: that stays as it is.
        One that was on its way when the machine was told to stop may still arrive."""
        self._drop_blocks()
        if self.done == len(self.parts):  # nothing was on its way
            return
        for _ in range(LATE_TRIES):
            time.sleep(LATE_SECONDS)
            if not self._drop_blocks():
                return

    def _drop_blocks(self) -> bool:
        """Drop the blocks that are there now; ``False`` if there are none, or a file."""
        from azure.core import MatchConditions

        delete = partial(
            self.storage.blob(self.target).delete_blob,
            etag=_NO_FILE,
            match_condition=MatchConditions.IfNotModified,
        )
        call = partial(self.storage.call, "drop the unfinished save", self.target.account, delete)
        try:
            retried(call, self.storage.retry_delays, "Azure")
        except (ConditionError, NotFoundError):
            return False
        return True
