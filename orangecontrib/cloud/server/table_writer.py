"""Writing a table to a file that Cloud File, Orange and other programs read: tab- or
comma-separated text with Orange's three header rows, or Parquet, also gzip-compressed.

* **Same table again:** the loader (:mod:`.loader`) gives a table with the same columns
  (types, roles, categories in their order) and rows for a file written here. For that,
  numbers are written with all their digits, where Orange's Save Data rounds to those
  that it shows, and times as in Orange, but with fractions of a second if a column has
  any. What a format can't keep is found while writing, and :func:`write_table` returns
  a warning for it: a text such as "NA", which every reader takes for a missing value.
* **Parquet** has types but no roles, and no categories that no row has. So the columns
  are described in the file's metadata (:func:`~.orange_header.columns_metadata`), which
  other programs ignore and the loader reads as it reads Orange's header rows.
* **In parts:** some rows at a time become Arrow columns and are written, so there is
  never a second copy of the table in memory.
"""

from __future__ import annotations

import gzip as gzip_module
import io
import re
import shutil
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from typing import IO, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.exports import ExportFormat, ExportRequest
from orangecontrib.cloud.server.csv_file import CSV_INFER_BYTES, NULL_VALUES
from orangecontrib.cloud.server.orange_header import (
    COLUMNS_KEY,
    ORANGE_NULL_VALUES,
    columns_metadata,
    header_rows,
)
from orangecontrib.cloud.server.sources import DISK_RESERVE_BYTES
from orangecontrib.cloud.server.worker import OperationError

__all__ = ["write_table"]

#: About how many bytes of numbers are converted at a time. A Parquet file has a row
#: group for each part.
TEXT_PART_BYTES, PARQUET_PART_BYTES = 16 * 1024**2, 64 * 1024**2
#: Most rows in a part.
TEXT_PART_ROWS, PARQUET_PART_ROWS = 100_000, 1_000_000
#: Larger files are little smaller with a higher level, but take much longer.
GZIP_LEVEL = 6
#: Columns named in one warning.
COLUMNS_NAMED = 5
#: Times (seconds since 1970) that fit in 64 bits as nanoseconds.
NANOSECONDS_RANGE = 9.2e9
DAY = 86400

_NEEDS_QUOTES = re.compile(r'[,\t;|"\r\n]')
DELIMITERS = {ExportFormat.TAB: "\t", ExportFormat.CSV: ","}

SPARSE = (
    "This table is sparse, and these files would hold each of its zeros. Bring it to your "
    "computer with Cloud Download, and save it there with Orange's Save Data as Pickle."
)
DISK_FULL = "The machine's disk is full. Choose a larger disk in the Cloud settings."
TOO_LONG_HEADER = (
    "The columns have too many categories for the header rows of this format. Save the "
    "table as Parquet, or without type annotations."
)
READ_AS_MISSING = (
    "Files of this format have no other sign for missing values, so these are read as missing: {}."
)
SPACES_LOST = "Spaces at the start or end of texts are left out when the file is read: {}."
YEARS_LOST = "Dates before the year 1 or after 9999 are read as missing: {}."
INFINITE = "Infinite numbers are read as missing: {}."
WEIGHTS_LOST = "The rows' weights aren't in the file."
OTHER_CATEGORIES = (
    "The header rows can't hold the categories of these columns, so they get the ones that "
    "occur, in alphabetical order: {}."
)

#: ``progress(share)`` of the rows that are written; it may raise to stop.
Progress = Callable[[float], None]


# --------------------------------------------------------------------------
# Columns


class _Column:
    """A column of the table, as Arrow values."""

    def __init__(self, var: Any, values: Any, is_text: bool):
        self.var = var
        self.values = values  #: of all rows
        self.name = var.name if var is not None else "weights"
        self.arrow: Callable[[np.ndarray], pa.Array] = _numbers
        if var is None:
            return
        if var.is_time:
            self.arrow = _times(values.astype(float), var, is_text)
        elif var.is_discrete:
            categories = pa.array(_encodable(var.values), pa.string())
            self.arrow = lambda codes: _categories(codes, categories)
        elif var.is_string:
            self.arrow = _texts

    def part(self, start: int, stop: int) -> pa.Array:
        """The values of some rows."""
        return self.arrow(self.values[start:stop])


def _numbers(values: np.ndarray) -> pa.Array:
    return pa.array(values.astype(np.float64), from_pandas=True)  # NaN: null


def _categories(codes: np.ndarray, categories: pa.Array) -> pa.Array:
    codes = codes.astype(np.float64)
    missing = np.isnan(codes)
    indices = pa.array(np.where(missing, 0, codes).astype(np.int32), mask=missing)
    return pa.DictionaryArray.from_arrays(indices, categories)


def _encodable(texts: Sequence[str]) -> list[str]:
    """Texts read from files may have parts of characters, which UTF-8 hasn't."""
    return [text.encode("utf-8", "replace").decode() for text in texts]


def _texts(values: np.ndarray) -> pa.Array:
    # ``None``, NaN and "" are the ways in which Orange's tables mark missing text.
    texts = [None if v is None or v != v or v == "" else str(v) for v in values]
    try:
        return pa.array(texts, pa.string())
    except UnicodeEncodeError:
        return pa.array([t and _encodable([t])[0] for t in texts], pa.string())


def _times(all_values: np.ndarray, var: Any, is_text: bool) -> Callable[[np.ndarray], pa.Array]:
    """How to write the times of a column: dates, times of the day, or both, with
    fractions of a second if any of them has one. In that way the file always has the
    column's values, also where ``var`` shows only a part of them. In text, fractions
    end at the microseconds: Orange reads no more digits."""
    known = all_values[np.isfinite(all_values)]
    fractions = bool(np.any(known % 1))
    if not fractions and var.have_date and not var.have_time and not np.any(known % DAY):
        return lambda x: _scaled(x, pa.int32(), 1 / DAY).cast(pa.date32())
    in_a_day = not known.size or (known.min() >= 0 and known.max() < DAY)
    if not fractions and var.have_time and not var.have_date and in_a_day:
        return lambda x: _scaled(x, pa.int32()).cast(pa.time32("s"))
    if not fractions:
        return lambda x: _scaled(x, pa.int64()).cast(pa.timestamp("s"))
    fits = not is_text and np.abs(known).max() < NANOSECONDS_RANGE
    unit, per_second = ("ns", 10**9) if fits else ("us", 10**6)
    return lambda x: _scaled(x, pa.int64(), per_second).cast(pa.timestamp(unit))


def _scaled(values: np.ndarray, dtype: pa.DataType, factor: float = 1) -> pa.Array:
    """Seconds as whole numbers of another unit."""
    values = values.astype(np.float64)
    missing = ~np.isfinite(values)
    values = np.where(missing, 0, values)
    if factor < 1:
        scaled = np.rint(values * factor).astype(np.int64)
    else:  # the whole seconds apart, or their last digits would be lost
        whole = np.floor(values)
        fraction = np.rint((values - whole) * factor).astype(np.int64)
        scaled = whole.astype(np.int64) * int(factor) + fraction
    return pa.array(scaled, pa.int64(), mask=missing).cast(dtype)


def _columns(table: Any, is_text: bool) -> list[_Column]:
    """The columns in the order in which Orange's Save Data writes them; in text also
    the weights."""
    new = partial(_Column, is_text=is_text)
    domain = table.domain
    columns = []
    if is_text and table.has_weights():
        columns = [new(None, table.W.reshape(len(table)))]
    Y = table.Y.reshape(len(table), len(domain.class_vars))
    columns += [new(var, Y[:, i]) for i, var in enumerate(domain.class_vars)]
    columns += [new(var, table.metas[:, i]) for i, var in enumerate(domain.metas)]
    return columns + [new(var, table.X[:, i]) for i, var in enumerate(domain.attributes)]


# --------------------------------------------------------------------------
# What the file can't keep


class _Losses:
    """Values that a reader of the file will take for others, by column."""

    def __init__(self, null_values: Sequence[str], is_text: bool):
        self.null_values = pa.array([v for v in null_values if v], pa.string())
        self.is_text = is_text
        self.missing: dict[str, str] = {}  #: column -> such a text
        self.spaces: set[str] = set()
        self.infinite: set[str] = set()
        self.years: set[str] = set()

    def check_names(self, column: _Column) -> None:
        """Look for spaces around a column's name and categories."""
        names = [column.name, *getattr(column.var, "values", ())]
        if any(name != name.strip() for name in names):
            self.spaces.add(column.name)

    def check(self, column: _Column, values: pa.Array) -> None:
        """Look for them in some rows of a column."""
        name = column.name
        if pa.types.is_floating(values.type):
            if name not in self.infinite and pc.any(pc.is_inf(values)).as_py():
                self.infinite.add(name)
            return
        if self.is_text and (pa.types.is_date(values.type) or pa.types.is_timestamp(values.type)):
            year = pc.year(values)
            if pc.any(pc.or_(pc.less(year, 1), pc.greater(year, 9999))).as_py():
                self.years.add(name)
            return
        if pa.types.is_dictionary(values.type):
            values = pc.take(values.dictionary, pc.unique(values.indices).drop_null())
        if not pa.types.is_string(values.type):
            return
        if name not in self.missing and len(self.null_values):
            found = values.filter(pc.is_in(values, value_set=self.null_values))
            if len(found):
                self.missing[name] = found[0].as_py()
        if self.is_text and name not in self.spaces:
            trimmed = pc.utf8_trim_whitespace(values)
            if pc.any(pc.not_equal(trimmed, values)).as_py():
                self.spaces.add(name)

    def warnings(self) -> list[str]:
        """A sentence for each kind of loss."""
        examples = [f"“{text}” in '{name}'" for name, text in self.missing.items()]
        found = [
            (READ_AS_MISSING, examples),
            (SPACES_LOST, _quoted(self.spaces)),
            (YEARS_LOST, _quoted(self.years)),
            (INFINITE, _quoted(self.infinite)),
        ]
        return [text.format(_listed(names)) for text, names in found if names]


def _quoted(names: Sequence[str] | set[str]) -> list[str]:
    return [f"'{name}'" for name in sorted(names)]


def _listed(items: Sequence[str]) -> str:
    """E.g. "a, b and 3 more"."""
    more = len(items) - COLUMNS_NAMED
    listed = ", ".join(items[:COLUMNS_NAMED])
    return f"{listed} and {more} more" if more > 0 else listed


# --------------------------------------------------------------------------
# Writing


@contextmanager
def _output(path: str, gzip: bool) -> Iterator[IO[bytes]]:
    """The new file at ``path``, compressed if wanted."""
    with open(path, "wb") as raw:
        if not gzip:
            yield raw
            return
        with gzip_module.GzipFile("", "wb", GZIP_LEVEL, raw, mtime=0) as f:
            yield f


def _part_rows(n_columns: int, part_bytes: int, most_rows: int) -> int:
    return max(1000, min(most_rows, part_bytes // (8 * max(1, n_columns))))


def _parts(
    table: Any, columns: list[_Column], rows: int, losses: _Losses
) -> Iterator[tuple[int, list[pa.Array]]]:
    """The columns of some rows after the other, and the row after them."""
    for start in range(0, len(table), rows):
        stop = min(start + rows, len(table))
        arrays = []
        for column in columns:
            values = column.part(start, stop)
            losses.check(column, values)
            arrays.append(values)
        yield stop, arrays


class _Checks:
    """Between two parts: whether to stop, and whether the disk has room."""

    def __init__(self, path: str, n_rows: int, progress: Progress):
        self.path = path
        self.n_rows = n_rows
        self.progress = progress

    def __call__(self, rows_done: int) -> None:
        self.progress(rows_done / max(1, self.n_rows))
        if shutil.disk_usage(self.path).free < DISK_RESERVE_BYTES:
            raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, DISK_FULL)


def _header_cell(text: str) -> str:
    """``text`` as a CSV value, in quotes also if it has another delimiter than the
    file's: readers find the delimiter by looking at the first row."""
    return '"' + text.replace('"', '""') + '"' if _NEEDS_QUOTES.search(text) else text


def _text_header(table: Any, request: ExportRequest, weights: bool) -> tuple[bytes, list[str]]:
    """The header row or rows, and warnings about them."""
    rows, not_listed = header_rows(table.domain, weights)
    rows = rows if request.type_annotations else rows[:1]
    lines = [DELIMITERS[request.format].join(map(_header_cell, row)) + "\n" for row in rows]
    header = "".join(lines).encode("utf-8", "replace")
    if not request.type_annotations:
        return header, []
    if len(header) >= CSV_INFER_BYTES:
        raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, TOO_LONG_HEADER)
    return header, [OTHER_CATEGORIES.format(_listed(_quoted(not_listed)))] if not_listed else []


def _never_empty(values: pa.Array) -> pa.Array:
    """The only column of a file: a reader skips a line without any text, so a missing
    value is written as "?"."""
    if pa.types.is_dictionary(values.type):
        values = values.dictionary_decode()
    return pc.fill_null(values.cast(pa.string()), "?")


def _write_text(table: Any, path: str, request: ExportRequest, checks: _Checks) -> list[str]:
    import pyarrow.csv as pv

    weights = table.has_weights()
    columns = _columns(table, is_text=True)
    header, warnings = _text_header(table, request, weights)
    null_values = NULL_VALUES + (ORANGE_NULL_VALUES if request.type_annotations else [])
    losses = _Losses(null_values, is_text=True)
    for column in columns:
        losses.check_names(column)
    options = pv.WriteOptions(include_header=False, delimiter=DELIMITERS[request.format])
    rows = _part_rows(len(columns), TEXT_PART_BYTES, TEXT_PART_ROWS)
    names = [str(i) for i in range(len(columns))]
    with _output(path, request.gzip) as f:
        f.write(header)
        for done, arrays in _parts(table, columns, rows, losses):
            if len(arrays) == 1:
                arrays = [_never_empty(arrays[0])]
            part = io.BytesIO()
            pv.write_csv(pa.table(arrays, names=names), part, options)
            f.write(part.getbuffer())
            checks(done)
    return warnings + losses.warnings()


def _write_parquet(table: Any, path: str, request: ExportRequest, checks: _Checks) -> list[str]:
    import pyarrow.parquet as pq

    columns = _columns(table, is_text=False)
    names = [column.name for column in columns]
    losses = _Losses([], is_text=False)
    types = [column.part(0, 0).type for column in columns]
    metadata = {COLUMNS_KEY: columns_metadata(table.domain)}
    schema = pa.schema(list(zip(names, types, strict=True)), metadata=metadata)
    rows = _part_rows(len(columns), PARQUET_PART_BYTES, PARQUET_PART_ROWS)
    with _output(path, request.gzip) as f, pq.ParquetWriter(f, schema) as writer:
        for done, arrays in _parts(table, columns, rows, losses):
            writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
            checks(done)
    return losses.warnings() + ([WEIGHTS_LOST] if table.has_weights() else [])


def write_table(table: Any, path: str, request: ExportRequest, progress: Progress) -> list[str]:
    """Write all rows of an Orange ``Table`` to a new file at ``path``. Returns what the
    file can't keep of it, a sentence each for the user."""
    if table.is_sparse():
        raise OperationError(ErrorCode.BAD_REQUEST, SPARSE)
    write = _write_parquet if request.format is ExportFormat.PARQUET else _write_text
    return write(table, path, request, _Checks(path, len(table), progress))
