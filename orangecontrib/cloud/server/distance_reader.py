"""Reads distance matrices from files, in the formats of Orange's Distance File
(:mod:`~orangecontrib.cloud.protocol.distance_files`).

A file may come from anywhere, so nothing in it is believed: the memory for a matrix is asked
for (:data:`Room`) before it is made, lines have a longest length, and whatever isn't a
distance matrix raises a :class:`ValueError` that says where the file is wrong.

**Different from Orange:**

* A ``.dst`` file that ends before its last row is refused. Orange fills the rest with zeros, as
  if all these items were in the same place. Distances that are missing otherwise become 0 too,
  but they are counted, for a warning. (A distance of an item to itself may be left out.)
* An empty label stays one. In Orange, the first distance becomes the label then, and the
  others move by a column.
* A ``.dst`` file without labels of which a row begins with an empty cell, such as one with only
  the distances above the diagonal, is refused. Orange leaves out the cell, and the others move
  by a column.
* In a sheet with labels, they may be numbers written as text, and the triangle below the
  diagonal is read as Orange's Save Distance Matrix writes it: its last column is missing, and
  without labels its first row too. Orange reads these files as matrices that aren't square, or
  with the distances of other items.
"""

from __future__ import annotations

import zipfile
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import IO, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from orangecontrib.cloud.protocol.distance_files import (
    EXCEL_COLUMNS,
    HEADER_BYTES,
    DistanceFormat,
    DstHeader,
    parse_header,
)
from orangecontrib.cloud.server.ops.parallel import in_threads
from orangecontrib.cloud.server.resources import worker_threads

__all__ = ["FileDistances", "read_distances"]

#: Gets the share that is done, and may raise an error to stop.
Progress = Callable[[float], None]
#: ``room(needed, n_items)`` raises an error if there is no memory for ``needed`` more bytes.
Room = Callable[[int, int], None]

#: How much text a thread turns into numbers at a time.
TEXT_AT_ONCE = 2**22
#: The longest line: a label, and so many bytes for each distance.
LABEL_BYTES, NUMBER_BYTES = 100_000, 64
#: What a label that isn't known is called in a file.
NO_LABEL = "?"
#: The rows that a sheet can have.
EXCEL_ROWS = 2**20
#: Side of the tiles in which a triangle is mirrored.
TILE = 1024
#: The memory for a sheet's rows is asked for in steps of this.
SHEET_STEP = 2**26
#: Memory of an Excel file's other parts, such as its texts, for each of their bytes.
PART_COPIES = 6
#: The share of the progress until all rows are read.
ROWS_SHARE = 0.9

NOT_SQUARE = "the matrix isn't square: it has {:,} rows and {:,} columns"
ONE_TRIANGLE = '. If only one triangle is filled, turn on "Treat triangular matrices as symmetric"'
SAVED_BY_ORANGE = (
    "The sheet's first row is empty and the others fill a triangle, so they were read as the "
    "distances below the diagonal, as Orange's Save Distance Matrix writes them."
)
EMPTY_CELL = (
    "row {} has an empty cell in column {}. A Distance File can only leave out the last distances "
    "of a row: fill the empty cells, or save the matrix as an Excel file"
)
OTHER_LABELS = "The columns have other labels than the rows. The rows' labels are used."


@dataclass
class FileDistances:
    """What a file has."""

    matrix: np.ndarray
    axis: int = 1
    labels: list[str] | None = None
    #: Distances that the file doesn't have, which are 0 now.
    missing: int = 0
    #: What the user should know about how it was read.
    notes: list[str] = field(default_factory=list)


def _text(raw: bytes) -> str:
    """A label. Files of older programs may have another encoding than UTF-8."""
    try:
        return raw.decode().strip()
    except UnicodeDecodeError:
        return raw.decode("latin-1").strip()


def _mirror(matrix: np.ndarray, to_upper: bool, report: Callable[[int, int], None]) -> None:
    """Copy the triangle below the diagonal above it, or (not ``to_upper``) the other way."""
    source, target = (matrix, matrix.T) if to_upper else (matrix.T, matrix)
    n = len(matrix)

    def tile(corner: tuple[int, int]) -> None:
        i, j = corner
        below, above = source[i : i + TILE, j : j + TILE], target[i : i + TILE, j : j + TILE]
        if i > j:
            above[:] = below
        else:
            some = np.tril_indices(len(below), -1)
            above[some] = below[some]

    corners = [(i, j) for i in range(0, n, TILE) for j in range(0, i + 1, TILE)]
    in_threads(tile, corners, worker_threads(), report)


def _take_missing(matrix: np.ndarray) -> int:
    """Replace the missing distances with 0. Returns how many there were, without those of items
    to themselves."""
    np.fill_diagonal(matrix, np.nan_to_num(np.diagonal(matrix), posinf=np.inf, neginf=-np.inf))
    missing = 0
    for row in matrix:
        here = np.isnan(row)
        if here.any():
            missing += int(here.sum())
            row[here] = 0
    return missing


# --------------------------------------------------------------------------
# Distance File


class _DstReader:
    """Reads the rows of a ``.dst`` file, whose first line said ``header``."""

    def __init__(self, file: IO[bytes], header: DstHeader):
        self.file, self.header = file, header
        self.n = header.n_items
        self.longest = LABEL_BYTES + NUMBER_BYTES * self.n
        self.matrix = np.zeros((self.n, self.n))
        self.labels: list[str] = [""] * self.n
        self.missing = 0

    def column_labels(self) -> list[str]:
        """The second line."""
        labels = [_text(label) for label in self._line("the line with column labels").split(b"\t")]
        if len(labels) != self.n:
            raise ValueError(f"mismatching number of column labels, {len(labels)} != {self.n}")
        return labels

    def _line(self, what: str) -> bytes:
        """The next line with its end (empty: there is none)."""
        line = self.file.readline(self.longest + 1)
        if len(line) > self.longest:
            raise ValueError(f"{what} is too long")
        return line

    def _batches(self) -> Iterator[tuple[int, list[bytes]]]:
        """The lines of the rows, some at a time, with the position of the first one."""
        start, lines, size = 0, [], 0
        for i in range(self.n):
            line = self._line(f"row {i + 1}")
            if not line:
                raise ValueError(f"the file ends after {i:,} of {self.n:,} rows")
            lines.append(line)
            size += len(line)
            if size >= TEXT_AT_ONCE:
                yield start, lines
                start, lines, size = i + 1, [], 0
        if lines:
            yield start, lines
        while line := self._line("the end of the file"):
            if line.strip():
                raise ValueError("too many rows")

    def _parts(self, i: int, line: bytes) -> bytes:
        """The distances of row ``i``, as text, after its label was taken off."""
        if not self.header.row_labels:
            line = line.rstrip().lstrip(b" ")
            if line.startswith(b"\t"):
                raise ValueError(EMPTY_CELL.format(i + 1, 1))
            return line
        label, _, rest = line.rstrip().partition(b"\t")
        self.labels[i] = _text(label)
        return rest

    def _name(self, i: int) -> str:
        return f"'{self.labels[i]}'" if self.labels[i] else str(i + 1)

    def _numbers(self, i: int, text: bytes) -> list[float]:
        """The distances of one row, to find the one that isn't a number."""
        numbers = []
        for j, element in enumerate(text.split(b"\t")[: self._width(i)]):
            try:
                numbers.append(float(element.decode()))
            except ValueError:  # also of the encoding
                if not element.strip():
                    raise ValueError(EMPTY_CELL.format(self._name(i), j + 1)) from None
                message = f"invalid element at row {self._name(i)}, column {j + 1}"
                raise ValueError(message) from None
        return numbers

    def _width(self, i: int) -> int:
        """How many distances of row ``i`` count."""
        return i + 1 if self.header.symmetric else self.n

    def _fill(self, start: int, lines: list[bytes]) -> int:
        """Read the rows from ``start`` on. Returns how many distances they don't have."""
        texts = [self._parts(start + k, line) for k, line in enumerate(lines)]
        counts = [text.count(b"\t") + 1 if text else 0 for text in texts]
        for k, count in enumerate(counts):
            if count > self.n:
                raise ValueError(f"too many columns in matrix row {self._name(start + k)}")
        try:
            cells = pc.split_pattern(pa.array([t for t in texts if t], pa.string()), "\t")
            numbers = cells.flatten().cast(pa.float64()).to_numpy()
        except pa.ArrowException:  # what only Python reads, or no number
            numbers = None
        missing, at = 0, 0
        for i, (text, count) in enumerate(zip(texts, counts, strict=True), start):
            width = min(count, self._width(i))
            if width:
                known = self._numbers(i, text) if numbers is None else numbers[at : at + width]
                self.matrix[i, :width] = known
            at += count
            missing += self._width(i) - width - (width <= i)  # not that to itself
        return missing

    def read(self, progress: Progress, size: int) -> None:
        """Read all rows, in threads. ``size``: that of the file."""
        threads = worker_threads()
        pool = ThreadPoolExecutor(threads)
        try:
            waiting: deque = deque()
            for start, lines in self._batches():
                waiting.append(pool.submit(self._fill, start, lines))
                if len(waiting) > 2 * threads:
                    self.missing += waiting.popleft().result()
                progress(min(1.0, self.file.tell() / max(size, 1)))
            while waiting:
                self.missing += waiting.popleft().result()
        finally:
            pool.shutdown(cancel_futures=True)


def _read_dst(path: str, auto_symmetric: bool, room: Room, progress: Progress) -> FileDistances:
    """The distances in a ``.dst`` file."""
    with open(path, "rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        first = file.readline(HEADER_BYTES).removeprefix(b"\xef\xbb\xbf")
        # Cut off: some other file.
        header = parse_header(
            first.decode("ascii", "replace") if size == len(first) or first.endswith(b"\n") else "-"
        )
        if not header.n_items:
            raise ValueError("the file has no distances")
        room(8 * header.n_items**2 + 4 * worker_threads() * TEXT_AT_ONCE, header.n_items)
        reader = _DstReader(file, header)
        columns = reader.column_labels() if header.column_labels else None
        reader.read(lambda share: progress(ROWS_SHARE * share), size)
    rows = reader.labels if header.row_labels else None
    matrix = reader.matrix
    if header.symmetric:
        _mirror(matrix, True, _rest(progress))
        reader.missing *= 2
    elif auto_symmetric:
        matrix = _auto_symmetric(matrix, _rest(progress))
    found = FileDistances(matrix, header.axis, missing=reader.missing)
    _choose_labels(found, rows, columns)
    return found


def _rest(progress: Progress) -> Callable[[int, int], None]:
    """Reports the work after all rows are read."""
    return lambda done, total: progress(ROWS_SHARE + (1 - ROWS_SHARE) * done / max(total, 1))


def _choose_labels(found: FileDistances, rows: list[str] | None, columns: list[str] | None) -> None:
    """Label the items as the rows are labelled, or else as the columns are."""
    labels = columns if rows is None else rows
    if labels is not None:  # Orange shows a missing text in the same way
        found.labels = ["" if label == NO_LABEL else label for label in labels]
    if rows is not None and columns is not None and rows != columns:
        found.notes.append(OTHER_LABELS)


# --------------------------------------------------------------------------
# One triangle


def _empty_triangles(cells: np.ndarray) -> tuple[bool, bool]:
    """Whether no distance is known below the diagonal, and above it."""
    below = above = True
    for i, row in enumerate(cells):
        known = ~np.isnan(row)
        below = below and not known[:i].any()
        above = above and not known[i + 1 :].any()
        if not (below or above):
            break
    return below, above


def _auto_symmetric(cells: np.ndarray, report: Callable[[int, int], None]) -> np.ndarray:
    """If the cells have only one triangle, the whole matrix, as Orange's
    ``auto_symmetricized``: the last row or column, which only has the distance of the last
    item to itself, may not be there."""
    n_rows, n_columns = cells.shape
    below, above = _empty_triangles(cells)
    wider = n_columns - n_rows
    if below == above or wider not in ((0, 1) if below else (0, -1)):
        return cells
    matrix = cells
    if wider:
        n = max(cells.shape)
        matrix = np.full((n, n), np.nan)
        matrix[:n_rows, :n_columns] = cells
    _mirror(matrix, above, report)
    return matrix


# --------------------------------------------------------------------------
# Excel


class _Sheet:
    """The cells of a sheet, row by row: numbers, and the texts in the first cells of the rows
    and in the first row, which may be labels."""

    def __init__(self, room: Room):
        self.room = room
        self.rows: list[np.ndarray] = []  # from the first one with a cell on
        self.skipped = 0  #: empty rows above them
        self.empty = 0  #: and those since the last one with a cell
        self.top: dict[int, str] = {}  #: column -> text in the first row
        self.first: dict[int, tuple[int, str]] = {}  #: row -> column and text
        self.has_text_numbers = False  #: finite numbers as text where no label can be
        self.asked = self.held = 0
        self.last_empty: Sequence[Any] | None = None

    def add(self, values: Sequence[Any]) -> None:
        """The next row."""
        if self.skipped + len(self.rows) + self.empty >= EXCEL_ROWS:
            raise ValueError(f"the sheet has more than {EXCEL_ROWS:,} rows")
        if values is self.last_empty:  # openpyxl's, for rows that aren't in the file
            self._add_empty()
            return
        if any(type(value) is str for value in values):
            row = self._mixed(values)
        else:
            row = self._numbers(values)
        i = len(self.rows)
        if np.isnan(row).all() and i not in self.first and not (i == 0 and self.top):
            self.last_empty = values
            self._add_empty()
            return
        if i + self.empty > EXCEL_COLUMNS:  # one more than a square matrix with labels has
            raise ValueError(f"the sheet has more than {EXCEL_COLUMNS + 1:,} rows")
        if self.empty:
            if i in self.first:
                self.first[i + self.empty] = self.first.pop(i)
            self.rows += [np.empty(0)] * self.empty
            self.empty = 0
        self.held += row.nbytes
        if self.held > self.asked:
            self.room(SHEET_STEP, max(i + 1, len(row)))
            self.asked += SHEET_STEP
        self.rows.append(row)

    def _add_empty(self) -> None:
        if self.rows:
            self.empty += 1
        else:
            self.skipped += 1

    def _invalid(self, column: int, i: int | None = None) -> ValueError:
        """The error about a cell of the row ``i``, or of the one that is being read."""
        from openpyxl.utils import get_column_letter

        i = len(self.rows) + self.empty if i is None else i
        cell = f"{get_column_letter(column + 1)}{self.skipped + i + 1}"
        return ValueError(f"invalid data in cell {cell}")

    def _numbers(self, values: Sequence[Any]) -> np.ndarray:
        """A row without texts."""
        for column, value in enumerate(values):
            if value is not None and not isinstance(value, (int, float)):  # a date, for one
                raise self._invalid(column)
        return np.array(values, dtype=float)

    def _mixed(self, values: Sequence[Any]) -> np.ndarray:
        """A row with texts."""
        i, numbers, texts = len(self.rows), list(values), []
        first = None  # the first cell that isn't empty
        for column, value in enumerate(values):
            if type(value) is str:
                numbers[column] = None
                if not (text := value.strip()):
                    continue
                texts.append((column, text))
            if first is None and value is not None:
                first = column
        row = self._numbers(numbers)
        for column, text in texts:
            may_label = column == first or i == 0
            row[column] = self._number_in(text, None if may_label else column)
            if i == 0:
                self.top[column] = text
            if column == first:
                self.first[i] = column, text
            self.has_text_numbers |= not may_label and bool(np.isfinite(row[column]))
        return row

    def _number_in(self, text: str, column: int | None) -> float:
        """The number that a text is; if it's none, NaN for a label (without a ``column``)."""
        try:
            return float(text)
        except ValueError:
            if column is None:
                return np.nan
            raise self._invalid(column) from None

    def _is_label(self, text: str) -> bool:
        """Whether a text shows that it and those next to it are labels: a number only does if no
        number in the matrix is text, and "inf" never does. Excel has no infinite numbers, so
        those of a matrix are always texts."""
        try:
            number = float(text)
        except ValueError:
            return True
        return bool(np.isfinite(number)) and not self.has_text_numbers

    def _first_column(self) -> int:
        """The first column with a cell."""
        left = min([*self.top, *(column for column, _ in self.first.values()), EXCEL_COLUMNS * 2])
        for row in self.rows:
            known = np.flatnonzero(~np.isnan(row[:left]))
            left = int(known[0]) if len(known) else left
        return left

    @staticmethod
    def _end(rows: list[np.ndarray]) -> int:
        """The column after the last one with a number."""
        known = (np.flatnonzero(~np.isnan(row))[-1:] for row in rows)
        return max((int(last[0]) + 1 for last in known if len(last)), default=0)

    def _label(self, text: str | None, i: int, column: int) -> str:
        """The label in a cell, which has a ``text`` or a number."""
        if text is not None:
            return text
        row = self.rows[i]
        number = row[column] if column < len(row) else np.nan
        return "" if np.isnan(number) else f"{number:.15g}"

    def labels(self) -> tuple[list[str] | None, list[str] | None, int, int]:
        """The labels of the rows and of the columns, and where the distances begin."""
        left = self._first_column()
        rows = {i: text for i, (column, text) in self.first.items() if column == left}
        columns = {j: text for j, text in self.top.items() if j > left}
        # The first one may be the label of a column, unless there is only one item.
        texts = [text for i, text in rows.items() if i > 0 or len(self.rows) == 1]
        has_rows = any(self._is_label(text) for text in texts)
        has_columns = any(self._is_label(text) for text in columns.values())
        if texts and not has_rows:  # "inf" is one if the matrix is square without it
            has_rows = self._end(self.rows) - left == len(self.rows) - has_columns + 1
        for i, (column, text) in self.first.items():  # what isn't a label has to be a number
            if not (has_rows and column == left) and not (has_columns and i == 0):
                self._must_be_number(i, column, text)
        first_row, first_column = int(has_columns), left + has_rows
        row_labels = [self._label(rows.get(i), i, left) for i in range(first_row, len(self.rows))]
        known = np.flatnonzero(~np.isnan(self.rows[0]))
        end = max([*self.top, *known[-1:].tolist()]) + 1
        column_labels = [self._label(self.top.get(j), 0, j) for j in range(first_column, end)]
        return (
            row_labels if has_rows else None,
            column_labels if has_columns else None,
            first_row,
            first_column,
        )

    def _must_be_number(self, i: int, column: int, text: str) -> None:
        try:
            float(text)
        except ValueError:
            raise self._invalid(column, i) from None

    def cells(self, first_row: int, first_column: int) -> np.ndarray:
        """The distances. The rows are given up on the way, so that they aren't there twice."""
        rows = self.rows[first_row:]
        self.rows = []
        last = self._end(rows)
        width = max(last - first_column, 0)
        self.room(8 * len(rows) * width, max(len(rows), width))
        cells = np.full((len(rows), width), np.nan)
        for i in range(len(rows)):
            row, rows[i] = rows[i][first_column:last], np.empty(0)
            cells[i, : len(row)] = row
        return cells


def _check_parts(path: str, room: Room) -> None:
    """Ask for the memory of what openpyxl reads at once: all but the sheets."""
    size = 0
    with zipfile.ZipFile(path) as file:
        for part in file.infolist():
            with file.open(part) as start:
                is_sheet = b"<worksheet" in start.read(HEADER_BYTES)
            size += 0 if is_sheet else part.file_size
    room(PART_COPIES * size, 0)


def _saved_by_orange(cells: np.ndarray) -> bool:
    """Whether this triangle, below an empty row, is the one below the diagonal without it."""
    square = cells.shape[0] == cells.shape[1]
    return square and _empty_triangles(cells)[1] and bool(np.nan_to_num(np.diagonal(cells)).any())


def _read_xlsx(path: str, auto_symmetric: bool, room: Room, progress: Progress) -> FileDistances:
    """The distances in the sheet of an Excel file that was open last."""
    import openpyxl

    _check_parts(path, room)
    sheet, notes = _Sheet(room), []
    with open(path, "rb") as file:  # openpyxl wants a path to end with .xlsx, but a copy may not
        book = openpyxl.load_workbook(file, read_only=True, data_only=True)
        if not hasattr(book.active, "iter_rows"):
            raise ValueError("the file has no sheet with cells")
        n_rows = book.active.max_row or 1
        for i, values in enumerate(book.active.iter_rows(values_only=True)):
            sheet.add(values)
            progress(ROWS_SHARE * min(1.0, i / n_rows))
        book.close()
    if not sheet.rows:
        raise ValueError("empty sheet")
    rows, columns, *corner = sheet.labels()
    cells = sheet.cells(*corner)
    if sheet.skipped == 1 and not any((rows, columns, corner[1])) and _saved_by_orange(cells):
        below = cells
        cells = np.full((len(below) + 1, below.shape[1]), np.nan)
        cells[1:] = below
        notes.append(SAVED_BY_ORANGE)
    n_labels = {len(labels) for labels in (rows, columns) if labels is not None}
    if auto_symmetric and n_labels <= {max(cells.shape)}:
        cells = _auto_symmetric(cells, _rest(progress))
    found = FileDistances(cells, notes=notes)
    _choose_labels(found, rows, columns)
    return found


# --------------------------------------------------------------------------


def read_distances(
    path: str, fmt: DistanceFormat, auto_symmetric: bool, room: Room, progress: Progress
) -> FileDistances:
    """The distances in the file at ``path``. ``auto_symmetric``: a matrix of which only one
    triangle is filled becomes symmetric. Raises :class:`ValueError` if it has none."""
    read = _read_dst if fmt is DistanceFormat.DST else _read_xlsx
    found = read(path, auto_symmetric, room, progress)
    n_rows, n_columns = found.matrix.shape
    if n_rows != n_columns or not n_rows:
        hint = "" if auto_symmetric or abs(n_rows - n_columns) != 1 else ONE_TRIANGLE
        raise ValueError(NOT_SQUARE.format(n_rows, n_columns) + hint)
    found.missing += _take_missing(found.matrix)
    return found
