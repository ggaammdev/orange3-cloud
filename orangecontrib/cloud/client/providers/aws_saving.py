"""Saving files in S3 (:mod:`~orangecontrib.cloud.client.providers.saving`).

A file goes up as a multipart upload that the add-on starts, finishes and, if anything
goes wrong, aborts. The machine gets a presigned link for each part. A link signed with
temporary credentials (``aws login``, IAM Identity Center) works only as long as they do,
5 to 15 minutes, but it is checked only when its request starts. So the machine gets a
few at a time, and new ones for the parts that were refused. In that way a file can be as
large as S3 allows, 5 TB; a single link for all of it couldn't take more than 5 GB.

S3 finishes the upload only if the file at the place is still the one that was there
when the save began, or if there is none (a conditional write).
"""

from __future__ import annotations

import contextlib
import secrets
from functools import partial
from typing import Any

from orangecontrib.cloud.client.providers.aws_storage import (
    NotFoundError,
    S3Object,
    S3Storage,
    UploadGoneError,
    iso_time,
    part_size,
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
from orangecontrib.cloud.client.providers.uploads import ConditionError, keep_out_of_log
from orangecontrib.cloud.protocol.exports import FilePart, SendFileRequest

__all__ = ["LINK_SECONDS", "S3Places", "S3Save"]

#: Seconds a link lives at most (temporary credentials end it earlier).
LINK_SECONDS = 15 * 60
#: The file's metadata with which a save knows its own file again.
_MARK = "orange3-cloud-save"

keep_out_of_log("botocore.auth", "Signature:")


class S3Places(StoragePlaces):
    """The places in S3 that the user of ``storage``'s profile can write to."""

    def __init__(self, storage: S3Storage):
        self.storage = storage

    def folder(self, create: str | None = None, on_status: StatusCallback | None = None) -> str:
        return f"s3://{self.storage.ready_bucket(create, on_status)}/{SAVED_FOLDER}"

    def find(self, uri: str) -> StoredFile | None:
        try:
            head = self.storage.head(uri)
        except NotFoundError:
            return None
        return StoredFile(
            uri=uri,
            name=uri.rsplit("/", 1)[-1],
            size_bytes=int(head.get("ContentLength", 0)),
            updated=iso_time(head.get("LastModified")),
            version=head.get("ETag", ""),
        )

    def start(self, uri: str, size: int, replaces: StoredFile | None = None) -> S3Save:
        return S3Save(self.storage, self.storage.locate(uri), size, replaces)


class S3Save(FileSave):
    """One multipart upload."""

    def __init__(
        self, storage: S3Storage, target: S3Object, size: int, replaces: StoredFile | None
    ):
        super().__init__(target.uri, size)
        self.storage = storage
        self.target = target
        self.replaces = replaces
        self.parts = part_ranges(size, part_size(size, PART_BYTES))
        #: S3's names of the parts that it has, the first ones.
        self.etags: list[str] = []
        self.mark = secrets.token_hex(8)
        reply = self._call(
            "create_multipart_upload", "start the save", ContentType="application/octet-stream",
            Metadata={_MARK: self.mark},
        )  # fmt: skip
        self.upload_id = reply["UploadId"]

    def _call(self, operation: str, what: str, **kwargs: Any) -> Any:
        target = self.target
        call = partial(
            self.storage.call, target.region, operation, what, Bucket=target.bucket,
            Key=target.key, **kwargs,
        )  # fmt: skip
        return retried(call, self.storage.retry_delays, "AWS")

    def _link(self, number: int) -> str:
        """A link that takes the part ``number`` (from 1) and nothing else."""
        target = self.target
        return self.storage.call(
            target.region,
            "generate_presigned_url",
            f"sign a link to {self.uri}",
            ClientMethod="upload_part",
            Params={
                "Bucket": target.bucket,
                "Key": target.key,
                "UploadId": self.upload_id,
                "PartNumber": number,
            },
            ExpiresIn=LINK_SECONDS,
        )

    def next_request(self) -> SendFileRequest | None:
        done = len(self.etags)
        parts = [
            FilePart(url=self._link(done + i), offset=offset, length=length)
            for i, (offset, length) in enumerate(self.parts[done : done + LINKS_AT_ONCE], 1)
        ]
        return SendFileRequest(parts=parts) if parts else None

    def sent(self, values: dict[str, Any]) -> int:
        done = len(self.etags)
        self.etags += values["etags"]
        return sum(length for _, length in self.parts[done : len(self.etags)])

    def finish(self) -> None:
        condition = {"IfMatch": self.replaces.version} if self.replaces else {"IfNoneMatch": "*"}
        listed = [{"PartNumber": n, "ETag": etag} for n, etag in enumerate(self.etags, 1)]
        try:
            self._call(
                "complete_multipart_upload", "finish the save", UploadId=self.upload_id,
                MultipartUpload={"Parts": listed}, **condition,
            )  # fmt: skip
        except (ConditionError, UploadGoneError) as exc:
            # So S3 also answers when it asks a second time, because the answer that
            # the upload was finished got lost.
            if self._is_there():
                return
            if isinstance(exc, ConditionError):
                raise PlaceChangedError(self.uri) from None
            raise

    def _is_there(self) -> bool:
        """Whether the file at the place is this one."""
        try:
            found = self.storage.head(self.uri)
        except NotFoundError:
            return False
        return found.get("Metadata", {}).get(_MARK) == self.mark

    def abort(self) -> None:
        with contextlib.suppress(UploadGoneError):  # finished or aborted already
            self.storage.call(
                self.target.region, "abort_multipart_upload", "drop the unfinished save",
                Bucket=self.target.bucket, Key=self.target.key, UploadId=self.upload_id,
            )  # fmt: skip
