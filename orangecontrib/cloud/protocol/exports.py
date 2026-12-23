"""Saving a table as a file for others to read (Cloud Save Data).

``POST /v1/tables/{id}/export`` starts a job that writes all rows of a table to a
file on the machine. The add-on then downloads it (``GET /v1/downloads/{id}``), or
has the machine send it to storage in the user's cloud account
(``POST /v1/downloads/{id}/send``). For that the add-on makes links with the
user's sign-in, for this one file only: a link per part of the file
(:class:`FilePart`: S3, Azure Blob Storage), or the address of an upload session
(:class:`UploadSession`: Google Cloud Storage).

The links let anyone who has them write to the file, so neither side logs them or
puts them into a message. And they don't let the machine finish the file: the
add-on does that itself, when all of it has arrived. So a file never appears
where the user wants it before it is complete.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

__all__ = [
    "MAX_FILE_PARTS",
    "SESSION_UNIT",
    "ExportFormat",
    "ExportRequest",
    "FilePart",
    "SendFileRequest",
    "UploadSession",
]

#: Most parts that one ``POST /v1/downloads/{id}/send`` sends.
MAX_FILE_PARTS = 100
#: What an upload session takes at a time is a multiple of this, but for its end.
SESSION_UNIT = 256 * 1024

_LINK = r"^https?://"


class ExportFormat(str, Enum):
    """The formats that a table can be saved in; a value is the file's extension."""

    TAB = "tab"
    CSV = "csv"
    PARQUET = "parquet"

    @property
    def has_header_rows(self) -> bool:
        """Whether Orange's header rows can say what the columns are."""
        return self is not ExportFormat.PARQUET


class ExportRequest(BaseModel):
    """``POST /v1/tables/{id}/export``: write a table to a file."""

    format: ExportFormat
    #: Compress the file (``.gz``).
    gzip: bool = False
    #: ``tab`` and ``csv``: Orange's second and third header row, with each
    #: column's type and role. Without them, whoever reads the file guesses.
    type_annotations: bool = True


class FilePart(BaseModel):
    """Some of the file's bytes, and the link that takes them (``PUT``)."""

    url: str = Field(pattern=_LINK, repr=False)
    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    #: Send the part's MD5 too (``Content-MD5``), for the storage to check. S3 refuses
    #: it: a header must be signed with the link, and the add-on doesn't know the bytes.
    with_md5: bool = False


class UploadSession(BaseModel):
    """An address that takes the file from its start, in pieces of any number of
    :data:`SESSION_UNIT` bytes, and says how much it has (Google's resumable uploads)."""

    url: str = Field(pattern=_LINK, repr=False)
    #: The machine sends the bytes before this one, and returns the rest.
    stop: int = Field(ge=0, multiple_of=SESSION_UNIT)


class SendFileRequest(BaseModel):
    """``POST /v1/downloads/{id}/send``: send a file that a job wrote, or some
    parts of it, to storage. Exactly one of ``parts`` and ``session`` is set."""

    parts: list[FilePart] | None = Field(default=None, min_length=1, max_length=MAX_FILE_PARTS)
    session: UploadSession | None = None

    @model_validator(mode="after")
    def _one_way(self) -> SendFileRequest:
        if (self.parts is None) == (self.session is None):
            raise ValueError("set exactly one of 'parts' and 'session'")
        return self
