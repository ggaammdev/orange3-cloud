"""Reads the sheet of an Excel file, row by row, with a fixed limit on the memory.

A file may come from anywhere, and a few kilobytes of it can unpack to gigabytes. openpyxl makes
Python objects of a whole row, a whole text and all styles before anybody can count them: a file
of 20 kB took 1 GB. Here, expat parses the parts of the file while they are unpacked, and only
the values of a row stay in memory, and the texts that cells refer to. All else that could grow
has a limit (:data:`TAG_BYTES` and those after it) which files of programs for sheets don't
come near.
"""

from __future__ import annotations

import io
import posixpath
import sys
import zipfile
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import IO, Any
from xml.parsers import expat

from orangecontrib.cloud.protocol.distance_files import EXCEL_COLUMNS

__all__ = ["EXCEL_ROWS", "NO_NUMBER", "SheetRow", "read_sheet"]

#: The rows that a sheet can have, and the characters of a text in a cell.
EXCEL_ROWS, EXCEL_TEXT = 2**20, 32_767
#: How many bytes of a part are unpacked and parsed at a time.
AT_ONCE = 2**16
#: The most bytes of a tag with its attributes, of the list of the file's parts, and of a part
#: that has neither cells nor texts.
TAG_BYTES, LIST_BYTES, PART_BYTES = 2**20, 2**22, 2**25
#: The most names of tags and attributes, elements within each other, and styles of cells
#: (twice Excel's).
NAMES, DEPTH, STYLES = 10_000, 1000, 2**17
#: The most characters of the texts that are in the cells of a row.
ROW_TEXT = 2**24
#: The memory for the texts that cells refer to is asked for in steps of this.
TEXTS_STEP = 2**26
#: The value of a cell that has no number and no text, but a date, for one.
NO_NUMBER = object()

DIGITS = "0123456789"


@dataclass
class SheetRow:
    """The cells of a row that have a value."""

    number: int  #: of the row, from 0 on
    columns: list[int] = field(default_factory=list)
    #: Numbers, texts without the spaces at their ends, and :data:`NO_NUMBER`.
    values: list[Any] = field(default_factory=list)


def _refuse(what: str) -> ValueError:
    return ValueError(f"no program for sheets writes such a file: it has {what}")


# --------------------------------------------------------------------------
# A part of the file


class _File(io.BufferedReader):
    """The file as :mod:`zipfile` reads it: the list of the parts at once, the rest in pieces."""

    def read(self, size: int | None = -1) -> bytes:
        if size is not None and size > LIST_BYTES:
            raise _refuse("too many parts")
        return super().read(size)


def _open(archive: zipfile.ZipFile, name: str) -> IO[bytes]:
    if name not in archive.namelist():
        raise ValueError(f"the file is damaged, or no Excel file (it has no part '{name}')")
    info = archive.getinfo(name)
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise _refuse("parts that are compressed in another way")  # with pieces of any size
    return archive.open(info)


def _bare(name: str) -> str:
    """The name of a tag without the prefix of its namespace."""
    return name.rpartition(":")[2]


class _Part:
    """The elements of a part, which is parsed while it is unpacked. A class for each kind of
    part keeps what it needs of them."""

    def __init__(self, file: IO[bytes]):
        self.file = file
        self.names: dict[str, str] = {}  #: of tags and attributes: expat keeps them all
        self.depth = 0
        self.text = ""  #: of the elements ``t`` until now
        self.reads_text = self.spoken = False
        self.parser = parser = expat.ParserCreate(intern=self.names)
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler = self._document_type
        parser.StartElementHandler = self.start
        parser.EndElementHandler = self.end
        parser.CharacterDataHandler = self._characters

    def start(self, name: str, attributes: dict[str, str]) -> None:
        """An element starts."""
        self.depth += 1
        if self.depth > DEPTH:
            raise _refuse("too many elements within each other")
        name = _bare(name)
        if name == "rPh":  # how the text is spoken
            self.spoken = True
        self.reads_text = name == "t" and not self.spoken

    def end(self, name: str) -> None:
        """An element ends."""
        self.depth -= 1
        self.reads_text = False
        if _bare(name) == "rPh":
            self.spoken = False

    def _characters(self, text: str) -> None:
        if self.reads_text:
            self.text += text
            if len(self.text) > EXCEL_TEXT:
                raise ValueError(f"a text in the file has more than {EXCEL_TEXT:,} characters")

    def _document_type(self, *_args: Any) -> None:
        raise _refuse("a document type")  # which can give short names to long texts

    def parse(self) -> Iterator[int]:
        """Parse the part, piece by piece. Gives how many bytes are done."""
        done = 0
        try:
            while data := self.file.read(AT_ONCE):
                done += len(data)
                self.parser.Parse(data)
                if done - self.parser.CurrentByteIndex > TAG_BYTES or len(self.names) > NAMES:
                    raise _refuse("too long or too many tags")
                yield done
            self.parser.Parse(b"", True)  # may bring more: expat waits for the end of a tag
            yield done
        except expat.ExpatError as exc:
            raise ValueError(f"the file is damaged ({exc})") from exc


# --------------------------------------------------------------------------
# All but the sheet


class _Elements(_Part):
    """The elements with one of the names ``wanted``, and their attributes."""

    def __init__(self, file: IO[bytes], wanted: Sequence[str]):
        super().__init__(file)
        self.wanted = wanted
        self.found: list[tuple[str, dict[str, str]]] = []

    def start(self, name: str, attributes: dict[str, str]) -> None:
        super().start(name, attributes)
        if (name := _bare(name)) in self.wanted:
            self.found.append((name, attributes))


def _elements(
    archive: zipfile.ZipFile, name: str, wanted: Sequence[str]
) -> Iterator[tuple[str, dict[str, str]]]:
    with _open(archive, name) as file:
        if archive.getinfo(name).file_size > PART_BYTES:
            raise _refuse(f"a part '{name}' that is too large")
        part = _Elements(file, wanted)
        for _ in part.parse():
            yield from part.found
            part.found.clear()


def _related(archive: zipfile.ZipFile, name: str) -> Iterator[tuple[str, str, str]]:
    """The other parts that a part refers to: how it calls them, their kinds and names."""
    folder, file = posixpath.split(name)
    for _, found in _elements(
        archive, posixpath.join(folder, "_rels", f"{file}.rels"), ["Relationship"]
    ):
        path = posixpath.normpath(posixpath.join("/", folder, found.get("Target", "")))
        kind = found.get("Type", "").rpartition("/")[2]
        yield found.get("Id", ""), kind, path.lstrip("/")


def _find_parts(archive: zipfile.ZipFile) -> dict[str, str]:
    """The names of the parts with the sheet that was open last (``worksheet``), the texts
    (``sharedStrings``) and the ``styles``."""
    book = next((path for _, kind, path in _related(archive, "") if kind == "officeDocument"), "")
    active = sheet = None
    n_sheets = 0
    for tag, found in _elements(archive, book, ["workbookView", "sheet"]):
        if tag == "workbookView":
            active = active or found.get("activeTab")
            continue
        if n_sheets == int(active or 0):
            sheet = next((value for key, value in found.items() if key.endswith(":id")), None)
        n_sheets += 1
    parts, there = {}, set(archive.namelist())
    for name, kind, path in _related(archive, book):
        is_used = kind in ("sharedStrings", "styles") or (kind == "worksheet" and name == sheet)
        if is_used and path in there:
            parts[kind] = path
    if "worksheet" not in parts:
        raise ValueError("the file has no sheet with cells")
    return parts


def _date_styles(archive: zipfile.ZipFile, name: str) -> set[str]:
    """The styles that show a number as a date or a time."""
    from openpyxl.styles.numbers import builtin_format_code, is_date_format

    own: dict[str, bool] = {}  # the file's own formats: whether they are for dates
    styles, n_styles, inside = set(), 0, ""
    lists = ("numFmts", "cellStyleXfs", "cellXfs", "cellStyles", "dxfs")
    for tag, found in _elements(archive, name, [*lists, "numFmt", "xf"]):
        if tag in lists:
            inside = tag
        elif (inside, tag) == ("numFmts", "numFmt"):
            own[found.get("numFmtId", "")] = is_date_format(found.get("formatCode"))
        elif (inside, tag) == ("cellXfs", "xf"):
            number = found.get("numFmtId", "0")
            if number not in own:
                own[number] = is_date_format(builtin_format_code(int(number)))
            if own[number]:
                styles.add(str(n_styles))
            n_styles += 1
        if max(len(own), n_styles) > STYLES:
            raise _refuse("too many styles")
    return styles


class _Texts(_Part):
    """The texts that cells refer to."""

    def __init__(self, file: IO[bytes]):
        super().__init__(file)
        self.texts: list[str] = []
        self.held = 0  #: their memory

    def end(self, name: str) -> None:
        super().end(name)
        if _bare(name) == "si":
            # Without the marks before what only looks like the code of a character, as openpyxl.
            text = self.text.replace("x005F_", "").strip()
            self.texts.append(text)
            self.held += 8 + (sys.getsizeof(text) if text else 0)
            self.text = ""


def _read_texts(
    archive: zipfile.ZipFile,
    name: str,
    room: Callable[[int], None],
    progress: Callable[[float], None],
) -> list[str]:
    asked = 0
    with _open(archive, name) as file:
        part = _Texts(file)
        for _ in part.parse():
            progress(0.0)
            if part.held > asked:
                room(TEXTS_STEP)
                asked = part.held + TEXTS_STEP
    return part.texts


# --------------------------------------------------------------------------
# The sheet


class _Rows(_Part):
    """The rows of a sheet. Its cells are most of the file, so they come first here."""

    def __init__(self, file: IO[bytes], texts: list[str], date_styles: set[str]):
        super().__init__(file)
        self.texts, self.date_styles = texts, date_styles
        self.rows: list[SheetRow] = []  #: the complete ones
        self.row: SheetRow | None = None
        self.number = self.column = -1
        self.row_text = 0
        self.in_cell = False
        self.kind, self.style = "n", None
        self.columns: dict[str, int] = {}  #: by their letters
        self.cell_tag, self.value_tag, self.row_tag = "c", "v", "row"
        self.parser.StartElementHandler = self._first

    def _first(self, name: str, attributes: dict[str, str]) -> None:
        """The element around all others, which has the same prefix as they."""
        prefix = name.removesuffix(_bare(name))
        self.cell_tag, self.value_tag = f"{prefix}c", f"{prefix}v"
        self.row_tag = f"{prefix}row"
        self.parser.StartElementHandler = self.start
        self.start(name, attributes)

    def start(self, name: str, attributes: dict[str, str]) -> None:
        """An element starts."""
        if name == self.cell_tag:
            self.depth += 1
            self._start_cell(attributes)
        elif name == self.value_tag and self.in_cell and self.kind != "inlineStr":
            self.depth += 1
            if self.reads_text:
                raise _refuse("a value within another")
            self.reads_text = True
        elif name == self.row_tag:
            self.depth += 1
            self._start_row(attributes)
        else:
            super().start(name, attributes)
            self.reads_text &= self.in_cell and self.kind == "inlineStr"

    def end(self, name: str) -> None:
        """An element ends."""
        if name == self.cell_tag:
            self.depth -= 1
            self._end_cell()
        elif name == self.value_tag:
            self.depth -= 1
            self.reads_text = False
        elif name == self.row_tag:
            self.depth -= 1
            if self.row is not None and self.row.values:
                self.rows.append(self.row)
            self.row = None
        else:
            super().end(name)

    def _start_row(self, attributes: dict[str, str]) -> None:
        if self.row is not None:
            raise _refuse("a row within another")
        # Some programs write "1.0".
        number = int(float(attributes["r"])) - 1 if "r" in attributes else self.number + 1
        if number <= self.number:
            raise ValueError(f"row {number + 1:,} of the sheet comes after row {self.number + 1:,}")
        if number >= EXCEL_ROWS:
            raise ValueError(f"the sheet has more than {EXCEL_ROWS:,} rows")
        self.number, self.column, self.row_text = number, -1, 0
        self.row = SheetRow(number)

    def _start_cell(self, attributes: dict[str, str]) -> None:
        if self.in_cell or self.row is None:
            raise _refuse("a cell that isn't in a row")
        self.in_cell, self.text = True, ""
        self.kind, self.style = attributes.get("t", "n"), attributes.get("s")
        reference = attributes.get("r")
        if reference is None:
            self.column += 1
        else:
            letters = reference.rstrip(DIGITS)
            column = self.columns.get(letters)
            self.column = self._new_column(letters) if column is None else column
        if max(self.column, len(self.row.values)) >= EXCEL_COLUMNS:
            raise ValueError(f"the sheet has more than {EXCEL_COLUMNS:,} columns")

    def _new_column(self, letters: str) -> int:
        from openpyxl.utils import column_index_from_string

        self.columns[letters] = column = column_index_from_string(letters) - 1
        return column

    def _end_cell(self) -> None:
        self.in_cell = False
        text = self.text
        if not text:
            return
        value: Any = NO_NUMBER
        if self.kind == "n":
            if self.style is None or self.style not in self.date_styles:
                value = _number(text)
        elif self.kind == "s":
            value = self.texts[int(text)]
        elif self.kind == "b":
            value = float(int(text) != 0)
        elif self.kind != "d":  # a text, that of a formula, or an error's
            value = text.strip()
            self.row_text += len(value)
            if self.row_text > ROW_TEXT:
                raise ValueError(f"row {self.number + 1:,} of the sheet has too much text")
        if value != "":
            self.row.columns.append(self.column)
            self.row.values.append(value)


def _number(text: str) -> Any:
    try:
        return float(text)
    except ValueError:
        return NO_NUMBER


def read_sheet(
    path: str, room: Callable[[int], None], progress: Callable[[float], None]
) -> Iterator[SheetRow]:
    """The rows with values of the sheet that was open last in the Excel file at ``path``.
    ``room`` is asked for the memory of the texts that the cells refer to, and may raise an error,
    as ``progress``, which gets the share of the sheet that is done. Raises :class:`ValueError`
    if this is no such file, and what :mod:`zipfile` raises for a damaged one."""
    with _File(io.FileIO(path)) as file, zipfile.ZipFile(file) as archive:
        parts = _find_parts(archive)
        has_texts, has_styles = "sharedStrings" in parts, "styles" in parts
        texts = _read_texts(archive, parts["sharedStrings"], room, progress) if has_texts else []
        styles = _date_styles(archive, parts["styles"]) if has_styles else set()
        size = max(archive.getinfo(parts["worksheet"]).file_size, 1)
        with _open(archive, parts["worksheet"]) as sheet:
            part = _Rows(sheet, texts, styles)
            for done in part.parse():
                yield from part.rows
                part.rows.clear()
                progress(min(1.0, done / size))
