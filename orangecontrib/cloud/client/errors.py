"""The errors that :class:`~.api.CloudClient` raises: :class:`CloudError`, with
the protocol's error code, and a subclass for each code that callers handle."""

from __future__ import annotations

from orangecontrib.cloud.protocol.errors import ErrorCode, ErrorResponse

__all__ = [
    "CloudAuthError",
    "CloudCancelled",
    "CloudConnectionError",
    "CloudError",
    "CloudNotFoundError",
    "CloudOutOfMemoryError",
    "CloudUnsupportedStepError",
    "CloudWorkerCrashedError",
    "error_class",
]


class CloudError(Exception):
    """An error from the machine, or from talking to it.

    ``code`` is the protocol's :class:`ErrorCode`, or ``None`` when the
    machine didn't send one (network failures, unexpected answers).
    ``remote_traceback`` is the formatted Python traceback from the machine,
    when there is one. ``status_code`` is the HTTP status, if any.
    """

    def __init__(
        self,
        code: ErrorCode | None,
        message: str,
        remote_traceback: str | None = None,
        status_code: int | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.remote_traceback = remote_traceback
        self.status_code = status_code

    def __str__(self) -> str:
        return self.message

    @classmethod
    def from_response(cls, error: ErrorResponse, status_code: int | None = None) -> CloudError:
        """The right subclass for a protocol error."""
        return error_class(error.code)(
            error.code, error.message, error.remote_traceback, status_code
        )


class CloudConnectionError(CloudError):
    """The machine couldn't be reached, or the connection broke."""

    def __init__(self, message: str):
        super().__init__(None, message)


class CloudAuthError(CloudError):
    """The machine refused the token (``unauthorized``)."""


class CloudNotFoundError(CloudError):
    """Unknown table, job, object or upload (``not_found``), e.g. after the
    machine restarted."""


class CloudOutOfMemoryError(CloudError):
    """The machine ran out of memory (``out_of_memory``)."""


class CloudWorkerCrashedError(CloudError):
    """The job's worker process on the machine crashed (``worker_crashed``);
    tables and objects in its memory are lost."""


class CloudCancelled(CloudError):
    """The job was cancelled (``cancelled``), by this client or another."""


class CloudUnsupportedStepError(CloudError):
    """A recorded step can't be replayed on all rows (``unsupported_step``);
    the message names the column and what to do."""


_ERROR_CLASSES: dict[ErrorCode, type[CloudError]] = {
    ErrorCode.UNAUTHORIZED: CloudAuthError,
    ErrorCode.NOT_FOUND: CloudNotFoundError,
    ErrorCode.OUT_OF_MEMORY: CloudOutOfMemoryError,
    ErrorCode.WORKER_CRASHED: CloudWorkerCrashedError,
    ErrorCode.CANCELLED: CloudCancelled,
    ErrorCode.UNSUPPORTED_STEP: CloudUnsupportedStepError,
}


def error_class(code: ErrorCode | None) -> type[CloudError]:
    """The class for an error ``code``: :class:`CloudError` for one without its own."""
    return _ERROR_CLASSES.get(code, CloudError)
