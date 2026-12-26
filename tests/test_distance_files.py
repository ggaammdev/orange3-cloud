"""Distance matrices as files: what the machine writes is read again unchanged, by it and by
Orange, it reads Orange's files right, and it says what is wrong with others."""

import datetime
import tracemalloc
import zipfile

import numpy as np
import openpyxl
import pytest
import xlsxwriter
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.misc import DistMatrix

from orangecontrib.cloud.protocol.distance_files import DistanceFormat, DstHeader, parse_header
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.server import distance_reader, distance_writer, excel_sheet
from orangecontrib.cloud.server.distance_reader import read_distances
from orangecontrib.cloud.server.distance_writer import write_distances
from orangecontrib.cloud.server.ops.distance_files import UNREADABLE
from orangecontrib.cloud.server.worker import OperationError

N = 61


def distances(symmetric=True, seed=0):
    """Numbers of all sizes, with as many digits as there are."""
    rng = np.random.default_rng(seed)
    matrix = rng.random((N, N)) * 10.0 ** rng.integers(-9, 9, (N, N))
    if symmetric:
        matrix += matrix.T
        np.fill_diagonal(matrix, 0)
    return matrix


def rows(labels, others=0):
    """A table with these labels, and some other columns."""
    domain = Domain([ContinuousVariable(f"x{i}") for i in range(others)])
    domain = Domain(domain.attributes, metas=[ContinuousVariable("number"), StringVariable("name")])
    metas = np.array([[0.5, label] for label in labels], dtype=object)
    return Table.from_numpy(domain, np.ones((len(labels), others)), metas=metas)


LABELS = [f"row {i}" for i in range(N - 3)] + ["", "é <&> 'x'", "7"]


def write(matrix, path):
    return write_distances(matrix, str(path), DistanceFormat(path.suffix[1:]), lambda share: None)


def read(path, auto_symmetric=True, room=lambda needed, n_items: None):
    fmt = DistanceFormat(path.suffix[1:])
    return read_distances(str(path), fmt, auto_symmetric, room, lambda share: None)


@pytest.mark.parametrize("extension", ["dst", "xlsx"])
@pytest.mark.parametrize("symmetric", [True, False])
def test_written_files_load_unchanged(tmp_path, monkeypatch, extension, symmetric):
    monkeypatch.setattr(distance_writer, "CELLS_AT_ONCE", 300)  # some blocks
    monkeypatch.setattr(distance_reader, "TEXT_AT_ONCE", 2000)
    monkeypatch.setattr(distance_reader, "TILE", 16)
    values, path = distances(symmetric), tmp_path / f"d.{extension}"
    values[4, 9] = values[9, 4] = np.inf
    values[0, 7] = values[7, 0] = np.inf  # as text in the first row and column of a sheet
    assert write(DistMatrix(values), path) == []
    found = read(path)
    np.testing.assert_array_equal(found.matrix, values)
    assert (found.labels, found.axis, found.missing, found.notes) == (None, 1, 0, [])
    np.testing.assert_array_equal(DistMatrix.from_file(str(path)), values)
    values[2, 3] = np.nextafter(values[2, 3], np.inf)  # Orange takes this for symmetric
    write(DistMatrix(values), path)
    np.testing.assert_array_equal(read(path).matrix, values)
    values[2, 3] = values[3, 2] if symmetric else values[2, 3]

    (warning,) = write(DistMatrix(values, rows(LABELS, 2)), path)
    assert "only the labels, from the column name" in warning
    found = read(path)
    np.testing.assert_array_equal(found.matrix, values)
    assert found.labels == LABELS
    in_orange = DistMatrix.from_file(str(path))
    np.testing.assert_array_equal(in_orange, values)
    assert [label or "?" for label in LABELS] == list(in_orange.row_items.metas[:, 0])

    write(DistMatrix(values, rows([str(i) for i in range(N)])), path)
    found = read(path)
    np.testing.assert_array_equal(found.matrix, values)
    assert found.labels == [str(i) for i in range(N)]

    names = Table.from_domain(Domain([ContinuousVariable(f"column {i}") for i in range(N)]))
    warnings = write(DistMatrix(values, names, axis=0), path)
    found = read(path)
    np.testing.assert_array_equal(found.matrix, values)
    assert found.labels == [var.name for var in names.domain.attributes]
    assert found.axis == (0 if extension == "dst" else 1)
    assert bool(warnings) == (extension == "xlsx")


def test_what_a_file_cannot_keep(tmp_path):
    values = distances()
    values[3, 1] = values[1, 3] = np.nan
    path = tmp_path / "d.dst"
    labels = ["a\tb", " c\n", *LABELS[2:]]
    warnings = " ".join(write(DistMatrix(values, rows(labels)), path))
    assert "2 distances are missing" in warnings and "Tabs and line breaks" in warnings
    found = read(path)
    assert found.labels[:2] == ["a b", "c"] and found.missing == 2
    np.testing.assert_array_equal(found.matrix, np.nan_to_num(values))

    two = Table.from_domain(Domain([], metas=[StringVariable("a"), StringVariable("b")]), N)
    (warning,) = write(DistMatrix(np.zeros((N, N)), two), path)
    assert "if there is exactly one" in warning and read(path).labels is None

    with pytest.raises(OperationError, match="between 16,384 rows. Save them as a Dist") as e:
        write(DistMatrix(np.empty((16_384, 0)), rows([""] * 16_384)), tmp_path / "d.xlsx")
    assert e.value.code == ErrorCode.PAYLOAD_TOO_LARGE


def test_files_of_orange(tmp_path):
    """Also those that Orange itself doesn't read as they were."""
    values = distances()
    labels = Table.from_numpy(
        Domain([], metas=[StringVariable("label")]),
        np.empty((N, 0)),
        metas=np.array([[f"row {i}"] for i in range(N)], dtype=object),
    )
    for items in (None, labels):
        for matrix in (values, distances(symmetric=False)):
            for name in ("d.dst", "d.xlsx"):
                path = tmp_path / name
                DistMatrix(matrix, items).save(str(path))
                found = read(path)
                # openpyxl writes 16 digits
                np.testing.assert_allclose(found.matrix, matrix, rtol=1e-15 * path.name.count("x"))
                assert found.labels == (items and [f"row {i}" for i in range(N)])
                orange_saved = items is None and matrix is values and name == "d.xlsx"
                assert len(found.notes) == orange_saved
    with pytest.raises(ValueError, match=r"has 60 rows and 60|has 61 rows and 60 .* turn on"):
        DistMatrix(values).save(str(path))
        read(path, auto_symmetric=False)


def sheet(path, cells):
    book = openpyxl.Workbook()
    for row in cells:
        book.active.append(row)
    book.save(path)
    return path


def test_sheets(tmp_path):
    path = tmp_path / "d.xlsx"
    whole = [[0, 1, 2], [1, 0, 3], [2, 3, 0]]
    _ = None
    for cells, labels in (
        ([[_, "a", "b", "c"], ["a", *whole[0]], ["b", *whole[1]], ["c", *whole[2]]], "abc"),
        ([["1", *whole[0]], ["2", *whole[1]], ["3", *whole[2]]], "123"),  # numbers, but texts
        ([["0", "1", "2"], ["1", "0", "3"], ["2", "3", "0"]], None),  # all of them are
        ([["1", 0, 1, 2], ["inf", 1, 0, 3], ["nan", 2, 3, 0]], ["1", "inf", "nan"]),
        ([[_], [_, _, "a", 0, 1, 2], [_, _, 7, _, 0, 3], [_, _, "c", _, _, 0]], "a7c"),
        ([["a", _, 1, 2], ["b", _, _, 3], ["c"]], "abc"),  # above the diagonal
        ([["a", "b", "c"], *whole], "abc"),
        ([[0], [1, 0], [2, 3, 0]], None),
    ):
        found = read(sheet(path, cells))
        assert found.matrix.tolist() == whole, cells
        assert found.labels == (labels and list(labels)) and not found.missing
    found = read(sheet(path, [["a", 0, 1, _], ["b", 1, 0, 3], ["c", 2, 3, 0]]))
    assert found.missing == 1 and found.matrix[0, 2] == 0
    for cells, message in (
        ([["a", 0, 1], ["b", 1, "x"]], "invalid data in cell C2"),
        ([[0, 1], [_, _], ["b", 0]], "invalid data in cell A3|isn't square"),
        ([[0, 1, 2], [1, 0, 3]], "2 rows and 3 columns"),
        ([[_]], "empty sheet"),
        ([[0, 1], [1, "=1/0"]], ""),
    ):
        if message:
            with pytest.raises(ValueError, match=message):
                read(sheet(path, cells))


def test_sheets_of_other_programs(tmp_path, monkeypatch):
    """With the texts in a part of their own, formulas, and styles."""
    path = tmp_path / "d.xlsx"
    monkeypatch.setattr(excel_sheet, "AT_ONCE", 100)
    for has_date in (False, True):
        with xlsxwriter.Workbook(path) as book:
            other, active = book.add_worksheet(), book.add_worksheet()
            other.write("A1", "not this one")
            active.activate()
            bold, date = book.add_format({"bold": True}), book.add_format({"num_format": "d/m/yy"})
            decimals = book.add_format({"num_format": '0.0 "days"'})
            for i, label in enumerate((" é ", "<b>", "c")):
                active.write(i + 2, 1, label)
            active.write_rich_string("B5", "two ", bold, "parts")
            for i, cells in enumerate(([True, 1, 2.5], [1, 0, 1e-9], [2.5, 1e-9, 0])):
                active.write_row(i + 2, 2, cells, decimals)
            active.write_formula("E3", "=1+1.5", None, 2.5)
            if has_date:
                active.write_datetime("D4", datetime.datetime(2026, 1, 1), date)
        if has_date:
            with pytest.raises(ValueError, match="invalid data in cell D4"):
                read(path)
            continue
        found = read(path)
        assert found.labels == ["é", "<b>", "two parts"]
        assert found.matrix.tolist() == [[1, 1, 2.5], [1, 0, 1e-9], [2.5, 1e-9, 0]]


def test_text_files(tmp_path):
    path = tmp_path / "d.dst"
    path.write_bytes(
        b"\xef\xbb\xbf3\tlabelled symmetric\r\n\xe9\t0\t9\r\n\t1\r\nc\t2\t+3\t0\r\n\r\n"
    )
    found = read(path)
    assert found.matrix.tolist() == [[0, 1, 2], [1, 0, 3], [2, 3, 0]]
    assert found.labels == ["é", "", "c"] and found.missing == 0
    path.write_text("3 asymmetric axis=0 col_labels\na\tb\tc\n0\t1\t2\n4\n5\t6\t0\n")
    found = read(path)
    assert found.matrix.tolist() == [[0, 1, 2], [4, 0, 0], [5, 6, 0]]
    assert (found.labels, found.axis, found.missing) == (["a", "b", "c"], 0, 1)

    for text, message in (
        ("", "empty file"),
        ("x\n", "begin with dimension"),
        ("²\n", "begin with dimension"),
        ("9999999999\n", "begin with dimension"),
        ("0\n", "no distances"),
        ("2 other\n", "invalid flag 'other'"),
        ("2 axis=7\n", "invalid flag 'axis=7'"),
        ("2" + " " * 2000 + "\n0\n1\t0\n", "begin with dimension"),
        ("2 col_labels\na\n0\n1\n", "number of column labels, 1 != 2"),
        ("3\n0\n1\t0\n", "ends after 2 of 3 rows"),
        ("2\n0\n1\t0\n2\n", "too many rows"),
        ("2\n0\n1\t0\t3\n", "too many columns in matrix row 2"),
        ("2 labelled\na\t0\nb\t1,5\t0\n", "invalid element at row 'b', column 1"),
        ("2\n0\n" + "1" * 300_000 + "\n", "row 2 is too long"),
        # The triangle above the diagonal: row 2 would begin with the distance to item 3.
        ("3\n0\t1\t2\n\t0\t3\n\t\t0\n", "row 2 has an empty cell in column 1"),
        ("2 labelled\na\t0\t1\nb\t\t0\n", "row 'b' has an empty cell in column 1"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=message):
            read(path)


def test_header():
    header = DstHeader(12, 0, row_labels=True, symmetric=False)
    assert parse_header(header.line()) == header


def test_no_memory_for_a_file(tmp_path):
    """The machine asks for the memory before it makes the matrix."""

    def room(needed, n_items):
        if needed > 10**9:
            raise OperationError(ErrorCode.PAYLOAD_TOO_LARGE, f"{n_items} items")

    path = tmp_path / "d.dst"
    path.write_text("900000000\n0\n")
    with pytest.raises(OperationError, match="900000000 items"):
        read(path, room=room)
    with pytest.raises(OperationError, match="0 items"):
        read(unpacks_to(tmp_path, "text", "<si><t>a</t></si>" * 100), room=lambda *_: room(1e10, 0))


def unpacks_to(folder, part, content):
    """A small Excel file of which one part has this content."""
    path = folder / "large.xlsx"
    with xlsxwriter.Workbook(path) as book:
        book.add_worksheet().write("A1", "text")
    with zipfile.ZipFile(path) as file:
        parts = {name: file.read(name) for name in file.namelist()}
    name, tag = {
        "sheet": ("xl/worksheets/sheet1.xml", b"sheetData"),
        "styles": ("xl/styles.xml", b"cellXfs"),
        "text": ("xl/sharedStrings.xml", b"sst"),
    }[part]
    assert b"</%s>" % tag in parts[name]
    parts[name] = parts[name].replace(b"</%s>" % tag, content.encode() + b"</%s>" % tag)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as file:
        for name, content in parts.items():
            file.writestr(name, content)
    return path


@pytest.mark.parametrize(
    ("part", "content", "message"),
    [
        ("sheet", '<row r="2">' + "<c/>" * 10**6 + "</row>", "more than 16,384 columns"),
        ("sheet", '<row r="2">' + '<c r="A2"><v>1</v></c>' * 10**5, "more than 16,384 columns"),
        ("sheet", '<row r="2"/>' * 10**5, "row 2 of the sheet comes after row 2"),
        ("sheet", '<row r="2">' * 10**5, "a row within another"),
        ("sheet", "<a>" * 10**5, "too many elements within each other"),
        ("sheet", f"<!--{'a' * 10**7}-->", "too long or too many tags"),
        (
            "sheet",
            f'<row r="2"><c t="inlineStr"><is><t>{"a" * 10**7}</t></is></c></row>',
            "more than 32,767 characters",
        ),
        ("text", f"<si><t>{'a' * 10**7}</t></si>", "more than 32,767 characters"),
        ("styles", "<xf/>" * 10**6, "too many styles"),
        ("styles", " " * 4 * 10**7, "a part 'xl/styles.xml' that is too large"),
    ],
)
def test_small_files_that_unpack_to_large_ones(tmp_path, part, content, message):
    path = unpacks_to(tmp_path, part, content)
    assert path.stat().st_size < 10**5
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match=message):
            read(path)
        assert tracemalloc.get_traced_memory()[1] < 10**7
    finally:
        tracemalloc.stop()


def test_no_excel_file(tmp_path):
    good = sheet(tmp_path / "good.xlsx", [[0, 1], [1, 0]]).read_bytes()
    path = tmp_path / "d.xlsx"
    for content in (b"", b"text", good[:900], good[:-40], good.replace(b"xl/", b"xk/")):
        path.write_bytes(content)
        with pytest.raises(UNREADABLE):
            read(path)
