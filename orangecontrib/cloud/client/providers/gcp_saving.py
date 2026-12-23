"""Saving files in Google Cloud Storage (:mod:`~orangecontrib.cloud.client.providers.saving`).

A user's own sign-in can't sign links (that takes a service account's key). But an upload
session that it opens (a resumable upload) has an address that takes one file, of one
size, for one place, without any other permission. The machine sends the file there from
its start, and the add-on sends the last bytes, which finishes the file. A session lives
for a week, so the add-on ends it when the save failed or was cancelled.

Google finishes the file only if the one at the place is still the one that was there
when the save began, or if there is none (``ifGenerationMatch``).
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from functools import partial
from typing import Any

from orangecontrib.cloud.client.providers.base import ProviderError, StatusCallback, StoredFile
from orangecontrib.cloud.client.providers.gcp_storage import ProjectStorage, parse_gs_uri
from orangecontrib.cloud.client.providers.gcp_storage_api import NotFoundError, UploadExpiredError
from orangecontrib.cloud.client.providers.saving import (
    SAVED_FOLDER,
    FileSave,
    PlaceChangedError,
    StoragePlaces,
    retried,
)
from orangecontrib.cloud.client.providers.uploads import ConditionError
from orangecontrib.cloud.protocol.exports import SESSION_UNIT, SendFileRequest, UploadSession

__all__ = ["GcsPlaces", "GcsSave"]

#: Times that the end of the file is sent when Google answers that it hasn't got it.
END_TRIES = 3


class GcsPlaces(StoragePlaces):
    """The places in Cloud Storage that the signed-in user can write to.

    :param region: where a new bucket of the add-on goes.
    """

    def __init__(self, storage: ProjectStorage, region: str):
        self.storage = storage
        self.region = region

    def folder(self, create: str | None = None, on_status: StatusCallback | None = None) -> str:
        return f"gs://{self.storage.ready_bucket(self.region, create, on_status)}/{SAVED_FOLDER}"

    def find(self, uri: str) -> StoredFile | None:
        bucket, name = _place(uri)
        try:
            found = self.storage.api.get_object(bucket, name)
        except NotFoundError:
            return None
        return StoredFile(
            uri=uri,
            name=name.rsplit("/", 1)[-1],
            size_bytes=int(found.get("size", 0)),
            updated=found.get("updated", ""),
            version=str(found["generation"]),
        )

    def start(self, uri: str, size: int, replaces: StoredFile | None = None) -> GcsSave:
        return GcsSave(self.storage, uri, size, replaces)


def _place(uri: str) -> tuple[str, str]:
    try:
        return parse_gs_uri(uri)
    except ValueError as exc:
        raise ProviderError(str(exc)) from None


class GcsSave(FileSave):
    """One upload session."""

    def __init__(self, storage: ProjectStorage, uri: str, size: int, replaces: StoredFile | None):
        super().__init__(uri, size)
        self.api = storage.api
        self._delays = storage.retry_delays
        #: The add-on sends the rest from here: at least one byte.
        self.stop = (size - 1) // SESSION_UNIT * SESSION_UNIT
        self.rest: bytes | None = None
        bucket, name = _place(uri)
        generation = int(replaces.version) if replaces else 0  # 0: there is none
        self._session_url = self._checked(
            partial(self.api.start_upload, bucket, name, size, generation)
        )

    def _checked(self, call: Callable[[], Any], check: Callable[[], Any] | None = None) -> Any:
        """``call()``, retried, with the errors of a save."""
        try:
            return retried(call, self._delays, "Google Cloud", check)
        except ConditionError:
            raise PlaceChangedError(self.uri) from None
        except UploadExpiredError:
            raise ProviderError(
                f"Google Cloud ended the upload of {self.uri}, so nothing was saved. Save again."
            ) from None

    def next_request(self) -> SendFileRequest | None:
        if self.rest is not None:
            return None
        session = UploadSession(url=self._session_url, stop=self.stop)
        return SendFileRequest(session=session)

    def sent(self, values: dict[str, Any]) -> int:
        if values["refused"]:
            return 0
        self.rest = base64.b64decode(values["rest"])
        return self.stop

    def finish(self) -> None:
        state: int | dict = self.stop
        for _ in range(END_TRIES):
            if state != self.stop:
                break
            state = self._checked(
                partial(self.api.upload_chunk, self._session_url, self.rest, self.stop, self.size),
                partial(self.api.upload_offset, self._session_url, self.size),
            )
        if not isinstance(state, dict) or int(state.get("size", -1)) != self.size:
            raise ProviderError(f"Google Cloud didn't take the end of {self.uri}. Save again.")

    def abort(self) -> None:
        self.api.cancel_upload(self._session_url)
