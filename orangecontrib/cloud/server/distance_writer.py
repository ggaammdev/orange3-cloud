"""Distance matrices as files, in the formats of Orange's Save Distance Matrix
(:mod:`~orangecontrib.cloud.protocol.distance_files`).

A matrix can have as many numbers as a file has bytes to hold, so they are written block by
block: threads turn blocks of rows into text, and one after the other goes to the file. A
number gets the fewest digits from which the same number is read again.

**What Orange reads wrong**, of the files that it writes itself, is written in another way that
Orange reads right: Excel files have the whole matrix, not the triangle below the diagonal
(which Orange reads as one row or column less), an empty label is "?" (else the first distance
becomes the label), and the labels of columns are their names.
"""

from __future__ import annotations

import codecs
import os
import re
import zipfile
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import IO, Any
from xml.sax.saxutils import escape

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from orangecontrib.cloud.protocol.distance_files import (
    DistanceFormat,
    DstHeader,
    excel_too_large_message,
    n_excel_items,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server.resources import worker_threads
from orangecontrib.cloud.server.sources import check_disk_space
from orangecontrib.cloud.server.worker import OperationError

__all__ = ["file_labels", "write_distances"]

#: Gets the share that is done, and may raise an error to stop.
Progress = Callable[[float], None]

#: About how many distances a thread writes at a time.
CELLS_AT_ONCE = 2**18
#: What a missing label is called, as in Orange's own Excel files.
NO_LABEL = "?"
#: The longest text of a cell in Excel.
EXCEL_TEXT = 32_767
#: The most bytes of a distance in a sheet, and of a file without ZIP's extension for
#: larger ones, which some programs can't read.
CELL_BYTES, PLAIN_ZIP_BYTES = 45, 2**31 - 2**20

MISSING_MESSAGE = (
    "{:,} distances are missing. Cloud Distance File and Orange's Distance File read them as 0."
)
LABELS_MESSAGE = "Tabs and line breaks in the labels, and spaces at their ends, aren't in the file."
CUT_MESSAGE = "Labels with more than {:,} characters were cut."
COLUMNS_MESSAGE = (
    "An Excel file doesn't say that these are distances between columns. Whoever reads it takes "
    "them for distances between rows with these labels."
)
NO_LABELS_MESSAGE = (
    "The file has only the distances, not what they are between: labels come from a text column "
    "among the metas, if there is exactly one."
)
ONLY_LABELS_MESSAGE = "Of the rows, the file has only the labels, from the column {}."


def file_labels(matrix: Any) -> tuple[list[str] | None, str | None]:
    """The labels of the items that a file gets, as Orange chooses them, and what it doesn't
    keep of the items: columns are labelled with their names, and rows with the only text column
    among the metas."""
    from Orange.data import StringVariable

    items = matrix.row_items
    if items is None:
        return None, None
    if matrix.axis == 0:
        return [var.name for var in items.domain.attributes], None
    texts = [var for var in items.domain.metas if isinstance(var, StringVariable)]
    n_columns = len(items.domain.variables) + len(items.domain.metas)
    if len(texts) != 1:
        return None, NO_LABELS_MESSAGE if n_columns else None
    labels = [texts[0].str_val(value) for value in items.get_column(texts[0])]
    return labels, ONLY_LABELS_MESSAGE.format(texts[0].name) if n_columns > 1 else None


def _is_mirrored(values: np.ndarray) -> bool:
    """Whether the triangles of a square matrix have exactly the same numbers."""
    size = 1024
    starts = range(0, len(values), size)
    return all(
        np.array_equal(
            values[i : i + size, j : j + size], values[j : j + size, i : i + size].T, equal_nan=True
        )
        for i in starts
        for j in range(i, len(values), size)
    )


class _Writer(ABC):
    """Writes the distances in one format."""

    #: The size of a distance in the file, about, if the numbers need the most digits.
    FILE_BYTES: int

    def __init__(self, matrix: Any, labels: list[str] | None):
        self.values = np.asarray(matrix, dtype=float)
        self.axis = matrix.axis
        self.labels = labels
        self.warnings: list[str] = []

    @property
    def size(self) -> int:
        """The file's size, about, for the check of the disk."""
        return self.FILE_BYTES * self.values.size

    @abstractmethod
    def text(self, start: int, stop: int) -> bytes:
        """The lines of the items from ``start`` to before ``stop`` (in a thread)."""

    def blocks(self) -> list[tuple[int, int]]:
        """The items of each block."""
        n = len(self.values)
        size = max(1, CELLS_AT_ONCE // max(n, 1))
        return [(start, min(start + size, n)) for start in range(0, n, size)]

    def texts(self, progress: Progress) -> Iterator[bytes]:
        """The text of all blocks, in order. Only a few are kept in memory."""
        threads, blocks = worker_threads(), self.blocks()
        pool = ThreadPoolExecutor(threads)
        try:
            waiting: deque = deque()
            for done, block in enumerate(blocks):
                waiting.append(pool.submit(self.text, *block))
                if len(waiting) > 2 * threads:
                    yield waiting.popleft().result()
                    progress(done / len(blocks))
            while waiting:
                yield waiting.popleft().result()
                progress(1 - len(waiting) / len(blocks))
        finally:
            pool.shutdown(cancel_futures=True)

    def _clean_labels(self, pattern: str, longest: int | None = None) -> None:
        """Give the empty labels a text, and leave out what the format can't have."""
        if self.labels is None:
            return
        cleaned = [re.sub(pattern, " ", label).strip() for label in self.labels]
        if cleaned != self.labels:
            self.warnings.append(LABELS_MESSAGE)
        if longest is not None and any(len(label) > longest for label in cleaned):
            self.warnings.append(CUT_MESSAGE.format(longest))
        self.labels = [label[:longest] or NO_LABEL for label in cleaned]

    @abstractmethod
    def write(self, path: str, progress: Progress) -> None:
        """Write the file."""


def _lines(cells: pa.Array, lengths: np.ndarray, separator: str) -> pa.Array:
    """The texts of ``cells``, joined to lines of these ``lengths``."""
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    return pc.binary_join(pa.ListArray.from_arrays(pa.array(offsets), cells), separator)


class _DistanceFile(_Writer):
    """Orange's ``.dst``."""

    FILE_BYTES = 20

    def __init__(self, matrix: Any, labels: list[str] | None):
        super().__init__(matrix, labels)
        # All white space at the end of a line, and all tabs, belong to the format.
        self._clean_labels(r"[\t\n\r\v\f\x1c-\x1e\x85\u2028\u2029\ud800-\udfff]")
        self.is_triangle = _is_mirrored(self.values)

    @property
    def size(self) -> int:
        return super().size // (2 if self.is_triangle else 1)

    def text(self, start: int, stop: int) -> bytes:
        block = self.values[start:stop]
        lengths = np.full(stop - start, block.shape[1])
        if self.is_triangle:
            block = block[:, :stop]
            block = block[np.tri(stop - start, stop, k=start, dtype=bool)]
            lengths = np.arange(start, stop) + 1
        lines = _lines(pc.cast(pa.array(block.ravel()), pa.string()), lengths, "\t")
        if self.labels is not None:
            lines = pc.binary_join_element_wise(pa.array(self.labels[start:stop]), lines, "\t")
        return ("\n".join(lines.to_pylist()) + "\n").encode()

    def write(self, path: str, progress: Progress) -> None:
        has_labels = self.labels is not None
        header = DstHeader(len(self.values), self.axis, has_labels, symmetric=self.is_triangle)
        # Orange finds out the encoding from the start of the file, where this mark tells it.
        is_ascii = all(label.isascii() for label in self.labels or ())
        with open(path, "wb") as file:
            file.write(b"" if is_ascii else codecs.BOM_UTF8)
            file.write(f"{header.line()}\n".encode())
            for text in self.texts(progress):
                file.write(text)


_XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
_PACKAGE = "http://schemas.openxmlformats.org/package/2006"
_OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_SHEET = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml"
#: The parts of an Excel file besides its sheet.
_PARTS = {
    "[Content_Types].xml": (
        f'<Types xmlns="{_PACKAGE}/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{_TYPE}.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        f'ContentType="{_TYPE}.worksheet+xml"/></Types>'
    ),
    "_rels/.rels": (
        f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="rId1" '
        f'Type="{_OFFICE}/officeDocument" Target="xl/workbook.xml"/></Relationships>'
    ),
    "xl/workbook.xml": (
        f'<workbook xmlns="{_SHEET}" xmlns:r="{_OFFICE}"><sheets>'
        '<sheet name="Distances" sheetId="1" r:id="rId1"/></sheets></workbook>'
    ),
    "xl/_rels/workbook.xml.rels": (
        f'<Relationships xmlns="{_PACKAGE}/relationships"><Relationship Id="rId1" '
        f'Type="{_OFFICE}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
    ),
}


def _text_cell(text: str) -> str:
    return f'<c t="inlineStr"><is><t xml:space="preserve">{escape(text)}</t></is></c>'


class _Excel(_Writer):
    """A sheet with all distances. openpyxl would keep every cell in memory, and write 16 digits
    of a number, which aren't always enough."""

    FILE_BYTES = 11  # compressed

    def __init__(self, matrix: Any, labels: list[str] | None):
        super().__init__(matrix, labels)
        # What XML can't have, and the ends of lines.
        self._clean_labels(r"[\x00-\x1f\ud800-\udfff\ufffe\uffff]", EXCEL_TEXT)

    def text(self, start: int, stop: int) -> bytes:
        numbers = pa.array(self.values[start:stop].ravel(), from_pandas=True)
        cells = pc.binary_join_element_wise("<c><v>", pc.cast(numbers, pa.string()), "</v></c>", "")
        cells = pc.fill_null(cells, "<c/>")  # missing
        for infinity in (np.inf, -np.inf):  # no number of Excel's
            here = pc.fill_null(pc.equal(numbers, infinity), False)
            cells = pc.if_else(here, _text_cell(str(infinity)), cells)
        n_rows, n_columns = stop - start, self.values.shape[1]
        rows = _lines(cells, np.full(n_rows, n_columns), "").to_pylist()
        names = [""] * n_rows
        if self.labels is not None:
            names = [_text_cell(label) for label in self.labels[start:stop]]
        return "".join(
            f"<row>{name}{row}</row>" for name, row in zip(names, rows, strict=True)
        ).encode()

    def _write_sheet(self, sheet: IO[bytes], progress: Progress) -> None:
        from openpyxl.utils import get_column_letter

        n_rows, n_columns = self.values.shape
        last = f"{get_column_letter(n_columns + (self.labels is not None) or 1)}{n_rows or 1}"
        # Without its dimension, openpyxl goes through the sheet twice.
        head = f'{_XML}<worksheet xmlns="{_SHEET}"><dimension ref="A1:{last}"/><sheetData>'
        sheet.write(head.encode())
        for text in self.texts(progress):
            sheet.write(text)
        sheet.write(b"</sheetData></worksheet>")

    def write(self, path: str, progress: Progress) -> None:
        # Known before: the names of the larger files' parts say so.
        most = CELL_BYTES * self.values.size + sum(7 * len(label) for label in self.labels or ())
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as file:
            for name, text in _PARTS.items():
                file.writestr(name, _XML + text)
            is_large = most > PLAIN_ZIP_BYTES
            with file.open("xl/worksheets/sheet1.xml", "w", force_zip64=is_large) as sheet:
                self._write_sheet(sheet, progress)


_WRITERS = {DistanceFormat.DST: _DistanceFile, DistanceFormat.XLSX: _Excel}


def write_distances(matrix: Any, path: str, fmt: DistanceFormat, progress: Progress) -> list[str]:
    """Write a ``DistMatrix`` to a new file at ``path``. Returns what the file can't keep."""
    labels, lost = file_labels(matrix)
    n_items, axis = len(matrix), "columns" if matrix.axis == 0 else "rows"
    has_labels = labels is not None
    if fmt is DistanceFormat.XLSX and n_items > n_excel_items(has_labels):
        message = excel_too_large_message(n_items, axis, has_labels)
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, message)
    writer = _WRITERS[fmt](matrix, labels)
    check_disk_space([writer.size], os.path.dirname(path))
    writer.write(path, progress)
    warnings = [*([lost] if lost else []), *writer.warnings]
    if fmt is DistanceFormat.XLSX and matrix.axis == 0:
        warnings.append(COLUMNS_MESSAGE)
    if missing := sum(int(np.isnan(row).sum()) for row in writer.values):
        warnings.append(MISSING_MESSAGE.format(missing))
    return warnings
