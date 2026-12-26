"""Distance matrices as files (Cloud Save Distance Matrix, Cloud Distance File), in the two
formats of Orange's widgets.

* **Distance File** (``.dst``): a text file. Its first line has the number of items and what
  else is in the file (:class:`DstHeader`), and then each line has the distances of one item,
  between tabs. Numbers have as many digits as it takes to read the same number again.
* **Excel** (``.xlsx``): the distances in a sheet, with the items' names in the first column.

``POST /v1/distances/{id}/export`` (:class:`ExportDistancesRequest`) starts a job that writes a
file, which the add-on then gets as it gets a saved table (:mod:`.exports`). ``POST
/v1/distances`` (:class:`LoadDistancesRequest`) starts one that reads a file.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from pydantic import BaseModel, model_validator

__all__ = [
    "EXCEL_COLUMNS",
    "HEADER_BYTES",
    "DistanceFormat",
    "DstHeader",
    "ExportDistancesRequest",
    "LoadDistancesRequest",
    "excel_too_large_message",
    "file_too_large_message",
    "n_excel_items",
    "parse_header",
]

#: The most columns of a sheet. It can have many more rows.
EXCEL_COLUMNS = 16_384
#: The first line of a ``.dst`` file isn't longer than this.
HEADER_BYTES = 1000
#: Flags of the first line that say the same, as Orange reads them.
_ROW_LABELS = ("row_labels", "labelled", "labeled")
#: More digits than this aren't a number of items.
_MOST_DIGITS = 9


class DistanceFormat(str, Enum):
    """The formats that distances are saved in; a value is the file's extension."""

    DST = "dst"
    XLSX = "xlsx"


class ExportDistancesRequest(BaseModel):
    """``POST /v1/distances/{id}/export``: write a distance matrix to a file."""

    format: DistanceFormat


class LoadDistancesRequest(BaseModel):
    """``POST /v1/distances``: read a distance matrix from a file. Exactly one of ``uri`` and
    ``upload_id`` is set."""

    #: A URL with one of :data:`~.tables.URI_SCHEMES`, or an absolute path on the machine's
    #: disk.
    uri: str | None = None
    #: ID from ``POST /v1/uploads``.
    upload_id: str | None = None
    #: ``None``: from the file's extension.
    format: DistanceFormat | None = None
    name: str | None = None
    #: Whether a matrix of which only one triangle is filled becomes symmetric.
    auto_symmetric: bool = True

    @model_validator(mode="after")
    def _one_source(self) -> LoadDistancesRequest:
        if (self.uri is None) == (self.upload_id is None):
            raise ValueError("set exactly one of 'uri' and 'upload_id'")
        return self


@dataclass(frozen=True)
class DstHeader:
    """The first line of a ``.dst`` file."""

    n_items: int
    axis: int = 1  #: 1: the distances are between rows, 0: between columns
    row_labels: bool = False  #: each line starts with the item's name
    column_labels: bool = False  #: the second line has the names of the columns
    #: The lines have the distances up to the diagonal only.
    symmetric: bool = True

    def line(self) -> str:
        """The header as text, as Orange writes it."""
        flags = (
            (self.column_labels, "col_labels"),
            (self.row_labels, "row_labels"),
            (not self.symmetric, "asymmetric"),
        )
        words = [str(self.n_items), f"axis={self.axis}", *(flag for on, flag in flags if on)]
        return "\t".join(words)


def _axis(flag: str) -> int:
    """The axis that ``flag`` gives."""
    name, _, value = flag.partition("=")
    if name != "axis" or value not in ("0", "1"):
        raise ValueError(f"invalid flag '{flag}' in the first line")
    return int(value)


def parse_header(line: str) -> DstHeader:
    """What the first ``line`` of a ``.dst`` file says; raises :class:`ValueError` if it isn't
    one, with the messages of Orange where it has them."""
    words = line.split()
    if not words:
        raise ValueError("empty file")
    count, *flags = words
    if not (count.isascii() and count.isdigit()) or len(count) > _MOST_DIGITS:
        raise ValueError("distance file must begin with dimension")
    axis, row_labels, column_labels, symmetric = 1, False, False, True
    for flag in flags:
        if flag in _ROW_LABELS:
            row_labels = True
        elif flag == "col_labels":
            column_labels = True
        elif flag in ("symmetric", "asymmetric"):
            symmetric = flag == "symmetric"
        else:
            axis = _axis(flag)
    return DstHeader(int(count), axis, row_labels, column_labels, symmetric)


def n_excel_items(labels: bool) -> int:
    """How many items' distances fit into a sheet, with or without a column of ``labels``."""
    return EXCEL_COLUMNS - labels


def excel_too_large_message(n_items: int, axis: str, labels: bool) -> str:
    """Why the distances between ``n_items`` rows or columns (``axis``) aren't saved in Excel's
    format."""
    column = ", and one is needed for the labels" if labels else ""
    return (
        f"An Excel sheet has at most {EXCEL_COLUMNS:,} columns{column}, so it can't hold the "
        f"distances between {n_items:,} {axis}. Save them as a Distance File (.dst)."
    )


def file_too_large_message(n_items: int, needed: int, free: int) -> str:
    """Why the machine won't read a file with the distances between ``n_items`` (0: it's the
    texts of an Excel file that are too large)."""
    gb = 1024**3
    has = f"the distances between {n_items:,} items" if n_items else "many texts"
    return (
        f"The file has {has}, which need about {needed / gb:.1f} GB of memory, but the cloud "
        f"machine can give them {free / gb:.1f} GB. Use a machine with more memory (Cloud "
        "settings…)."
    )
