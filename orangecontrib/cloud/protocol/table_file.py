"""The file in which a whole table travels between the add-on and the machine
(Cloud Upload and Cloud Download): its values, exactly.

It is a zip file of NumPy arrays (``.npz``; ``numpy.load`` opens it), which both
sides write and read with only NumPy and SciPy. It holds no pickles, because on
its way to a cloud machine it lies in the user's storage. So it has only the
values, and reading it needs the table's ``Domain``, which goes through the API:

* ``X.npy``, ``Y.npy`` and ``W.npy`` (the weights, if any): the numbers with all
  their bits, so missing values, infinities and codes of categories too. A
  matrix is stored column after column, which compresses better.
* A sparse matrix ``X`` or ``metas`` is stored as it is: ``X.data.npy``,
  ``X.indices.npy``, ``X.indptr.npy``, ``X.shape.npy`` and which of
  :data:`SPARSE_FORMATS` it has, ``X.format.npy``.
* ``metas/<i>.npy``: a meta column of numbers. ``metas/<i>.utf8`` and
  ``metas/<i>.lengths.npy``: one of text, the texts one after the other in UTF-8
  and the bytes each has. :data:`NONE` and :data:`NAN` instead of a length are
  the two ways besides ``""`` in which Orange's tables mark missing text.

The same values always give the same file, so :func:`content_key` names it.
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from collections.abc import Callable, Iterator
from typing import IO, Any, NamedTuple

import numpy as np

__all__ = [
    "SUFFIX",
    "content_key",
    "loaded_bytes",
    "other_objects",
    "read_table",
    "write_table",
]

#: The files' extension.
SUFFIX = ".npz"
#: Sparse formats that are kept; others become the first one.
SPARSE_FORMATS = ("csr", "csc")
#: Instead of the length of a text that is ``None`` or a NaN.
NONE, NAN = -1, -2

#: Bytes read or written at a time.
BLOCK_BYTES = 16 * 1024**2
#: Texts encoded or decoded at a time.
TEXT_ROWS = 100_000
#: Little of the size is lost with the fastest compression (28.7 instead of
#: 25.3 MB for the demo data's 80 MB), which takes a third of the time.
COMPRESSION_LEVEL = 1
#: Memory of a Python text besides its characters, and of its place in the column.
TEXT_BYTES = 57
#: Memory of a number in a meta column, besides its place in the column.
NUMBER_BYTES = 24
#: The time stamp of every member: the same values give the same file.
_TIME_STAMP = (1980, 1, 1, 0, 0, 0)

#: ``progress(share)`` of the work done, from 0 to 1. It may raise to stop.
Progress = Callable[[float], None]


class _Member(NamedTuple):
    """One file in the zip file, in parts."""

    name: str
    chunks: Iterator[bytes]


# --------------------------------------------------------------------------
# Writing


def _blocks(n_rows: int, n_columns: int, itemsize: int) -> Iterator[tuple[slice, slice]]:
    """A matrix in parts of at most about :data:`BLOCK_BYTES`, column after
    column: whole columns, or a part of the rows of one."""
    if not n_rows:
        return
    items = max(1, BLOCK_BYTES // itemsize)
    if n_rows <= items:
        step = items // n_rows
        for column in range(0, n_columns, step):
            yield slice(0, n_rows), slice(column, min(column + step, n_columns))
        return
    for column in range(n_columns):
        for row in range(0, n_rows, items):
            yield slice(row, min(row + items, n_rows)), slice(column, column + 1)


def _npy_header(array: np.ndarray) -> bytes:
    header = {
        "descr": np.lib.format.dtype_to_descr(array.dtype),
        "fortran_order": array.ndim > 1,
        "shape": array.shape,
    }
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(buffer, header)
    return buffer.getvalue()


def _npy(array: np.ndarray) -> Iterator[bytes]:
    """An array of numbers (one or two dimensions) as an ``.npy`` file."""
    yield _npy_header(array)
    matrix = array.reshape(len(array), -1) if array.size else array.reshape(0, 1)
    for rows, columns in _blocks(*matrix.shape, matrix.itemsize):
        yield matrix[rows, columns].tobytes("F")


def _matrix(name: str, matrix: Any) -> Iterator[_Member]:
    """The members of a matrix of numbers, dense or sparse."""
    if not hasattr(matrix, "tocsr"):
        yield _Member(f"{name}.npy", _npy(np.asarray(matrix)))
        return
    if matrix.format not in SPARSE_FORMATS:
        matrix = matrix.tocsr()
    yield _Member(f"{name}.data.npy", _npy(matrix.data))
    yield _Member(f"{name}.indices.npy", _npy(matrix.indices))
    yield _Member(f"{name}.indptr.npy", _npy(matrix.indptr))
    yield _Member(f"{name}.shape.npy", _npy(np.array(matrix.shape, dtype=np.int64)))
    kind = np.array([SPARSE_FORMATS.index(matrix.format)], dtype=np.int64)
    yield _Member(f"{name}.format.npy", _npy(kind))


def _encoded(value: Any) -> tuple[bytes, int]:
    """A text's bytes, and their number or the mark of a missing text."""
    if value is None:
        return b"", NONE
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return b"", NAN
    # Texts read from files may have parts of characters, which UTF-8 hasn't.
    data = str(value).encode("utf-8", "surrogatepass")
    return data, len(data)


def _text(name: str, column: np.ndarray) -> Iterator[_Member]:
    """The members of a column of text."""
    lengths = np.empty(len(column), dtype=np.int64)

    def chunks() -> Iterator[bytes]:
        for start in range(0, len(column), TEXT_ROWS):
            cells = [_encoded(value) for value in column[start : start + TEXT_ROWS]]
            lengths[start : start + len(cells)] = [length for _, length in cells]
            yield b"".join([data for data, _ in cells])

    yield _Member(f"{name}.utf8", chunks())
    yield _Member(f"{name}.lengths.npy", _npy(lengths))  # known once the texts are written


def _members(table: Any) -> Iterator[_Member]:
    """The files in the zip file, which must be read in order."""
    yield from _matrix("X", table.X)
    yield from _matrix("Y", table.Y)
    if table.has_weights():
        yield from _matrix("W", table.W)
    metas = table.metas
    if hasattr(metas, "tocsr"):
        yield from _matrix("metas", metas)
        return
    for i, var in enumerate(table.domain.metas):
        if var.is_string:
            yield from _text(f"metas/{i}", metas[:, i])
        else:
            yield _Member(f"metas/{i}.npy", _npy(metas[:, i].astype(float)))


def _pieces(table: Any) -> int:
    """About how many parts :func:`_members` gives, for the progress."""
    matrices = [m.data if hasattr(m, "tocsr") else m for m in (table.X, table.Y)]
    count = sum(m.nbytes // BLOCK_BYTES + 2 for m in matrices)
    texts = sum(var.is_string for var in table.domain.metas)
    return count + 2 * len(table.domain.metas) + texts * (len(table) // TEXT_ROWS + 1)


def _reporting(table: Any, progress: Progress | None) -> Callable[[], None]:
    """Called for each part, tells ``progress`` the share that is done."""
    total, done = _pieces(table), 0

    def step() -> None:
        nonlocal done
        done += 1
        if progress is not None:
            progress(min(1.0, done / total))

    return step


def content_key(table: Any, progress: Progress | None = None) -> str:
    """A name for the file that :func:`write_table` gives for ``table``: tables
    with the same values have the same one, whatever their columns are called."""
    sha, step = hashlib.sha256(), _reporting(table, progress)
    for member in _members(table):
        size = 0
        for chunk in member.chunks:
            sha.update(chunk)
            size += len(chunk)
            step()
        sha.update(f"\0{member.name}\0{size}\0".encode())
    return sha.hexdigest()


def write_table(table: Any, path: str | os.PathLike, progress: Progress | None = None) -> None:
    """Write the values of an Orange ``Table`` to a new file at ``path``."""
    step = _reporting(table, progress)
    with zipfile.ZipFile(path, "w") as archive:
        for member in _members(table):
            info = zipfile.ZipInfo(member.name, _TIME_STAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            _set_level(info, COMPRESSION_LEVEL)
            with archive.open(info, "w", force_zip64=True) as f:
                for chunk in member.chunks:
                    f.write(chunk)
                    step()


def _set_level(info: zipfile.ZipInfo, level: int) -> None:
    """The compression level of a member written in parts (its attribute's name
    is public since Python 3.13)."""
    name = "compress_level" if hasattr(info, "compress_level") else "_compresslevel"
    setattr(info, name, level)


def other_objects(table: Any) -> list[str]:
    """The names of the text columns with values that are neither text nor
    missing (an add-on may put any object there): the file keeps their text."""
    if hasattr(table.metas, "tocsr"):
        return []
    return [
        var.name
        for i, var in enumerate(table.domain.metas)
        if var.is_string
        and any(
            not isinstance(value, str) and _encoded(value)[1] >= 0 for value in table.metas[:, i]
        )
    ]


# --------------------------------------------------------------------------
# Reading


def _read_exactly(f: IO[bytes], n: int) -> bytes:
    """``n`` bytes of a member of the zip file."""
    data = f.read(n)
    if len(data) != n:
        raise ValueError("The table file is incomplete.")
    return data


class _Reader:
    """Reads one table file."""

    def __init__(self, archive: zipfile.ZipFile, progress: Progress | None):
        self.archive = archive
        self.names = set(archive.namelist())
        self.progress = progress
        self.total = max(1, sum(info.file_size for info in archive.infolist()))
        self.done = 0

    def _read(self, f: IO[bytes], n: int) -> bytes:
        data = _read_exactly(f, n)
        self.done += n
        if self.progress is not None:
            self.progress(min(1.0, self.done / self.total))
        return data

    def numbers(self, name: str) -> np.ndarray:
        """The array of numbers in the member ``name``."""
        with self.archive.open(name) as f:
            version = np.lib.format.read_magic(f)
            if version != (1, 0):
                raise ValueError(f"The table file has an unknown version of '{name}'.")
            shape, _, dtype = np.lib.format.read_array_header_1_0(f)
            if dtype.kind not in "biuf":
                raise ValueError(f"'{name}' in the table file doesn't hold numbers.")
            array = np.empty(shape, dtype)
            matrix = array.reshape(shape[0], -1) if array.size else array.reshape(0, 1)
            for rows, columns in _blocks(*matrix.shape, dtype.itemsize):
                part = matrix[rows, columns]
                values = np.frombuffer(self._read(f, part.nbytes), dtype)
                matrix[rows, columns] = values.reshape(part.shape, order="F")
        return array

    def matrix(self, name: str) -> Any:
        """The matrix ``name``, dense or sparse."""
        if f"{name}.npy" in self.names:
            return self.numbers(f"{name}.npy")
        import scipy.sparse as sp

        parts = (self.numbers(f"{name}.{part}.npy") for part in ("data", "indices", "indptr"))
        kind = SPARSE_FORMATS[int(self.numbers(f"{name}.format.npy")[0])]
        shape = tuple(self.numbers(f"{name}.shape.npy").tolist())
        return getattr(sp, f"{kind}_matrix")(tuple(parts), shape=shape)

    def text(self, name: str, column: np.ndarray) -> None:
        """Fill ``column`` with the texts of the member ``name``."""
        lengths = self.numbers(f"{name}.lengths.npy")
        if lengths.shape != column.shape:
            raise ValueError("The table file's columns have different numbers of rows.")
        with self.archive.open(f"{name}.utf8") as f:
            for start in range(0, len(lengths), TEXT_ROWS):
                part = lengths[start : start + TEXT_ROWS]
                data = self._read(f, int(part[part > 0].sum()))
                column[start : start + len(part)] = _decoded(data, part)

    def metas(self, domain: Any, n_rows: int) -> Any:
        """The matrix of the meta columns."""
        if "metas.data.npy" in self.names:
            return self.matrix("metas")
        metas = np.empty((n_rows, len(domain.metas)), dtype=object)
        found = {n for n in self.names if n.startswith("metas/") and not n.endswith(".utf8")}
        kinds = ["lengths.npy" if var.is_string else "npy" for var in domain.metas]
        if found != {f"metas/{i}.{kind}" for i, kind in enumerate(kinds)}:
            raise ValueError("The table file's meta columns aren't those of the table.")
        for i, var in enumerate(domain.metas):
            if var.is_string:
                self.text(f"metas/{i}", metas[:, i])
            else:
                metas[:, i] = self.numbers(f"metas/{i}.npy")
        return metas


def _decoded(data: bytes, lengths: np.ndarray) -> list[Any]:
    """The texts in ``data``. Equal ones are one object, as in most tables."""
    text = data.decode("ascii") if data.isascii() else None
    ends = np.cumsum(np.maximum(lengths, 0)).tolist()
    cells: list[Any] = []
    seen: dict[str, str] = {}
    start = 0
    for length, end in zip(lengths.tolist(), ends, strict=True):
        if length < 0:
            cells.append(None if length == NONE else np.nan)
            continue
        cell = text[start:end] if text else data[start:end].decode("utf-8", "surrogatepass")
        cells.append(seen.setdefault(cell, cell))
        start = end
    return cells


def _table(domain: Any, arrays: dict[str, Any]) -> Any:
    """An Orange ``Table`` made of its arrays as unpickling one makes it:
    ``Table.from_numpy`` would replace infinity by missing values."""
    from Orange.data import Table

    table = Table.__new__(Table)
    table.__setstate__({"domain": domain, "name": "untitled", "attributes": {}, **arrays})
    return table


def _check_shapes(domain: Any, arrays: dict[str, Any]) -> None:
    """``ValueError`` unless the arrays have ``domain``'s columns and the same rows."""
    n_rows = arrays["X"].shape[0]
    columns = {"X": domain.attributes, "_Y": domain.class_vars, "metas": domain.metas}
    for name, variables in columns.items():
        shape = arrays[name].shape
        n_columns = shape[1] if len(shape) > 1 else 1
        if n_columns != len(variables):
            raise ValueError("The table file's columns aren't those of the table.")
    if any(array.shape[0] != n_rows for array in arrays.values()):
        raise ValueError("The table file's columns have different numbers of rows.")


def read_table(
    file: str | os.PathLike | IO[bytes], domain: Any, progress: Progress | None = None
) -> Any:
    """The Orange ``Table`` with ``domain`` and the values in ``file`` (a path or
    an open file). ``ValueError`` if they don't fit together."""
    with zipfile.ZipFile(file) as archive:
        reader = _Reader(archive, progress)
        X = reader.matrix("X")
        n_rows = X.shape[0]
        W = reader.matrix("W") if "W.npy" in reader.names else np.empty((n_rows, 0))
        arrays = {"X": X, "_Y": reader.matrix("Y"), "metas": reader.metas(domain, n_rows), "W": W}
    _check_shapes(domain, arrays)
    return _table(domain, arrays)


def loaded_bytes(path: str | os.PathLike) -> int:
    """The memory that the table in the file at ``path`` needs, about: its
    arrays, and its meta columns' values as if each were an object of its own."""
    total = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            total += info.file_size
            if info.filename.startswith("metas/") and info.filename.endswith(".npy"):
                is_text = info.filename.endswith(".lengths.npy")
                total += info.file_size // 8 * (TEXT_BYTES if is_text else NUMBER_BYTES)
    return total
