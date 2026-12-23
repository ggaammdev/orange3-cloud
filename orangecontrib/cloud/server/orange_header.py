"""Orange's three header rows (names, types, flags) at the top of a CSV or .tab file.

Orange's File widget reads a file as having this header when the second row
holds only type names (``continuous``/``c``/``numeric``/``n``,
``discrete``/``d``/``categorical`` or a list of values, ``string``/``s``/
``text``, ``time``/``t``, or nothing) and the third row only flags
(``class``/``c``, ``meta``/``m``, ``ignore``/``i``, ``weight``/``w``,
``key=value`` attributes, or nothing). The test is Orange's own
(``DataTableMixin.parse_headers``), and the types and flags mean what they
mean in Orange:

* an empty type is inferred from the values, as for files without the header;
* text columns are metas, even when flagged as the class;
* ignored columns are skipped; weight columns too (cloud tables have no
  weights), with a warning;
* ``key=value`` flags become the variable's ``attributes``.

The other way round, :func:`header_rows` makes these rows for a table that is saved
(:mod:`.table_writer`), as Orange's Save Data does. In a Parquet file, the same goes into
its metadata, as JSON (:func:`columns_metadata`, :func:`read_columns_metadata`).
"""

from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orangecontrib.cloud.protocol.tables import ColumnRole, ColumnType

__all__ = [
    "COLUMNS_KEY",
    "HeaderColumn",
    "OrangeHeader",
    "columns_metadata",
    "header_rows",
    "read_columns_metadata",
    "read_header",
]

log = logging.getLogger(__name__)

#: Under which name a Parquet file's metadata describe the columns.
COLUMNS_KEY = "orange3-cloud.columns"

#: Number of rows of Orange's header.
HEADER_ROWS = 3

#: Strings Orange reads as missing values besides the loader's own.
ORANGE_NULL_VALUES = [".", "~"]

#: A type that lists the values: words separated by single spaces (as Orange).
_VALUE_LIST = re.compile(r"^\s*[^\s]+(\s[^\s]+)+\s*$")


@dataclass
class HeaderColumn:
    """The role, type, values and attributes of one column from the header."""

    role: ColumnRole | None = None  #: ``None``: a feature
    type: ColumnType | None = None  #: ``None``: inferred from the values
    values: list[str] | None = None  #: the listed values of a categorical column
    attributes: dict[str, Any] = field(default_factory=dict)
    weight: bool = False  #: a weight column (skipped)


@dataclass
class OrangeHeader:
    """Column names and what the type and flag rows say about each column."""

    names: list[str]
    columns: list[HeaderColumn]
    #: The lines of the file that the rows take: more than rows if a name has several.
    lines: int = HEADER_ROWS
    #: The add-on wrote the file with every text as it is, so spaces around it belong
    #: to it.
    exact: bool = False


def read_header(head: str, delimiter: str) -> OrangeHeader | None:
    """Orange's three-row header from the start of a file's text, or ``None``
    if the file doesn't start with one."""
    from Orange.data.io_base import DataTableMixin

    reader = csv.reader(io.StringIO(head, newline=""), delimiter=delimiter, skipinitialspace=True)
    rows = []
    for row in reader:
        rows.append(row)
        if len(rows) == HEADER_ROWS + 1:  # the last one may be cut short
            break
    if len(rows) < HEADER_ROWS:
        return None
    header, _ = DataTableMixin.parse_headers(rows[:HEADER_ROWS])
    if len(header) != HEADER_ROWS:
        return None
    return _header(header, _lines_of(head, delimiter))


def _lines_of(head: str, delimiter: str) -> int:
    """The lines that the header rows take."""
    reader = csv.reader(io.StringIO(head, newline=""), delimiter=delimiter, skipinitialspace=True)
    for _ in range(HEADER_ROWS):
        next(reader)
    return reader.line_num


def _header(rows: Sequence[list[str]], lines: int = HEADER_ROWS) -> OrangeHeader:
    names, types, flags = rows
    n = len(names)
    types = (types + [""] * n)[:n]
    flags = (flags + [""] * n)[:n]
    columns = [_column(t, f) for t, f in zip(types, flags, strict=True)]
    return OrangeHeader(names, columns, lines)


def _column(type_: str, flags: str) -> HeaderColumn:
    """One column's role, type and values from its type and flags as Orange
    reads them."""
    from Orange.data.io_base import Flags

    col = _typed(type_.strip())
    flag = Flags(Flags.split(flags))
    col.attributes = dict(flag.attributes)
    if flag.i:
        col.role = ColumnRole.SKIP
    elif flag.m or col.type == ColumnType.TEXT:
        col.role = ColumnRole.META
    elif flag.w:
        col.role, col.weight = ColumnRole.SKIP, True
    elif flag.c:
        col.role = ColumnRole.TARGET
    return col


def _typed(type_: str) -> HeaderColumn:
    from Orange.data import ContinuousVariable, DiscreteVariable, StringVariable, TimeVariable
    from Orange.data.io_base import Flags

    if type_ in StringVariable.TYPE_HEADERS:
        return HeaderColumn(type=ColumnType.TEXT)
    if type_ in ContinuousVariable.TYPE_HEADERS:
        return HeaderColumn(type=ColumnType.NUMERIC)
    if type_ in TimeVariable.TYPE_HEADERS:
        return HeaderColumn(type=ColumnType.DATETIME)
    if _VALUE_LIST.match(type_):
        return HeaderColumn(type=ColumnType.CATEGORICAL, values=Flags.split(type_))
    if type_ in DiscreteVariable.TYPE_HEADERS:
        return HeaderColumn(type=ColumnType.CATEGORICAL)
    return HeaderColumn()


# --------------------------------------------------------------------------
# Writing


def _columns_of(domain: Any) -> Iterator[tuple[Any, ColumnRole]]:
    """The columns with their roles, in the order in which Orange writes them."""
    for part, role in (
        (domain.class_vars, ColumnRole.TARGET),
        (domain.metas, ColumnRole.META),
        (domain.attributes, ColumnRole.FEATURE),
    ):
        for var in part:
            yield var, role


_FLAGS = {ColumnRole.TARGET: "class", ColumnRole.META: "meta", ColumnRole.FEATURE: ""}


def header_rows(domain: Any, weights: bool = False) -> tuple[list[list[str]], list[str]]:
    """Orange's three header rows for ``domain``, after a column of weights if there is
    one, and the names of the categorical columns whose categories they can't list: such
    a column gets the ones that occur. Labels (``Variable.attributes``) that a reader
    would trip over are left out."""
    from Orange.data.io_base import DataTableMixin, Flags

    def readable(type_: str, flags: str) -> bool:
        found, _ = DataTableMixin.parse_headers([["x"], [type_], [flags]])
        return len(found) == HEADER_ROWS

    rows = [["weights"], ["continuous"], ["weight"]] if weights else [[], [], []]
    not_listed = []
    for var, role in _columns_of(domain):
        type_ = var.TYPE_HEADERS[0]
        if var.is_discrete and len(var.values) > 1:
            listed = Flags.join(var.values)
            values = [value.strip() for value in var.values]
            if readable(listed, "") and _typed(listed).values == values and _different(values):
                type_ = listed
            else:
                not_listed.append(var.name)
        labels = [f"{name}={value}" for name, value in sorted(var.attributes.items(), key=str)]
        flags = Flags.join([_FLAGS[role], *labels])
        if labels and not readable("", flags):
            flags = _FLAGS[role]
        for row, cell in zip(rows, (var.name, type_, flags), strict=True):
            row.append(cell)
    return rows, not_listed


def _different(values: list[str]) -> bool:
    return len(set(values)) == len(values)


_TYPES = {
    "DiscreteVariable": ColumnType.CATEGORICAL,
    "TimeVariable": ColumnType.DATETIME,
    "ContinuousVariable": ColumnType.NUMERIC,
    "StringVariable": ColumnType.TEXT,
}


def _type(var: Any) -> ColumnType:
    """The type of ``var``, which may be of a class made from one of Orange's."""
    return next(_TYPES[cls.__name__] for cls in type(var).__mro__ if cls.__name__ in _TYPES)


def columns_metadata(domain: Any) -> str:
    """The columns for a Parquet file's metadata: JSON, a list of objects with ``name``,
    ``role``, ``type``, ``values`` (of categorical columns, in their order) and
    ``attributes`` (the labels that are texts, numbers or true and false)."""
    columns = [
        {
            "name": var.name,
            "role": role.value,
            "type": _type(var).value,
            "values": list(var.values) if var.is_discrete else None,
            "attributes": {
                name: value
                for name, value in var.attributes.items()
                if isinstance(name, str) and type(value) in (str, int, float, bool)
            },
        }
        for var, role in _columns_of(domain)
    ]
    return json.dumps(columns)


def _described(column: Mapping[str, Any]) -> HeaderColumn:
    type_, values = ColumnType(column["type"]), column.get("values")
    if type_ is ColumnType.CATEGORICAL and not (
        isinstance(values, list) and all(isinstance(v, str) for v in values) and _different(values)
    ):
        raise ValueError("no list of categories")
    return HeaderColumn(ColumnRole(column["role"]), type_, values, dict(column["attributes"]))


def read_columns_metadata(
    metadata: Mapping[bytes, bytes] | None, names: Sequence[str]
) -> OrangeHeader | None:
    """What :func:`columns_metadata` wrote into a Parquet file with the columns
    ``names``; ``None`` if there is nothing, or if it doesn't fit the file (another
    program changed the columns and kept the metadata)."""
    text = (metadata or {}).get(COLUMNS_KEY.encode())
    if text is None:
        return None
    try:
        columns = json.loads(text)
        if [column["name"] for column in columns] != list(names):
            raise ValueError("other columns")
        described = [_described(column) for column in columns]
    except (ValueError, KeyError, TypeError) as exc:
        log.info("Ignoring the description of the columns in a Parquet file: %r", exc)
        return None
    return OrangeHeader(list(names), described, exact=True)
