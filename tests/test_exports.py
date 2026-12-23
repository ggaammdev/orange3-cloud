"""Saving tables as files on the machine: what is written loads again as the same table,
and the file goes to storage only through links."""

from __future__ import annotations

import contextlib
import gzip
import io
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from conftest import https_server
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from test_client import _CuttingTransport

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.protocol.exports import (
    SESSION_UNIT,
    ExportFormat,
    ExportRequest,
    FilePart,
    SendFileRequest,
    UploadSession,
)
from orangecontrib.cloud.server import downloads, links, table_writer
from orangecontrib.cloud.server.app import ServerConfig, create_app
from orangecontrib.cloud.server.loader import load_table
from orangecontrib.cloud.server.worker import OperationError

NAN = np.nan
FORMATS = [(f, z) for f in ExportFormat for z in (False, True)]


def times(name: str, date: bool, time: bool) -> TimeVariable:
    return TimeVariable(name, have_date=date, have_time=time)


def full_table() -> Table:
    """A small table with every type and role, and values that are easy to lose."""
    number = ContinuousVariable("a number, with a comma")
    number.attributes = {"unit": "km", "size": 3}
    domain = Domain(
        [
            number,
            ContinuousVariable("tiny", number_of_decimals=1),
            DiscreteVariable("codes", ("2", "10", "1")),
            DiscreteVariable("unused values", ("low", "mid dle", "high, or so", "never")),
            times("day", True, False),
            times("clock", False, True),
        ],
        DiscreteVariable("class", ("yes", "no")),
        [
            StringVariable("text"),
            times("moment", True, True),
            times("fractions", True, True),
            ContinuousVariable("numeric meta"),
            DiscreteVariable("one", ("only",)),
        ],
    )
    day = 86400.0
    X = np.array(
        [
            [0.1, 1e-9, 0, 2, 18262 * day, 3600],
            [1 / 3, 123456789.123456, 1, 0, -200000 * day, 0],
            [NAN, -0.5, 2, 1, NAN, 86399],
            [1e300, NAN, NAN, NAN, 0, NAN],
        ]
    )
    metas = np.array(
        [
            ['quo"te, comma', 1.6e9, 1.6e9 + 0.25, 1.5, 0],
            ["two\nlines", 0.0, 0.5, NAN, 0],
            ["", NAN, NAN, -2.0, NAN],
            ["tab\there", -5e9, 1.0, 0.1, 0],
        ],
        dtype=object,
    )
    table = Table.from_numpy(domain, X, np.array([0.0, 1, NAN, 0]), metas)
    table.name = "full"
    return table


def write(table: Table, path, format: ExportFormat, gz: bool, annotations: bool = True):
    request = ExportRequest(format=format, gzip=gz, type_annotations=annotations)
    return table_writer.write_table(table, str(path), request, lambda share: None)


def load(path, format: ExportFormat, **kwargs) -> Table:
    return load_table(str(path), format, **kwargs).table


def assert_same(loaded: Table, table: Table) -> None:
    for part in ("attributes", "class_vars", "metas"):
        old, new = getattr(table.domain, part), getattr(loaded.domain, part)
        assert [(v.name, type(v)) for v in new] == [(v.name, type(v)) for v in old]
        for a, b in zip(new, old, strict=True):
            if b.is_discrete:
                assert a.values == b.values, b.name
            if b.is_time:
                assert (a.have_date, a.have_time) == (b.have_date, b.have_time), b.name
    np.testing.assert_array_equal(loaded.X, table.X)
    np.testing.assert_array_equal(loaded.Y, table.Y)
    for i, var in enumerate(table.domain.metas):
        dtype = str if var.is_string else float
        np.testing.assert_array_equal(
            loaded.metas[:, i].astype(dtype), table.metas[:, i].astype(dtype)
        )


# --------------------------------------------------------------------------
# Formats


@pytest.mark.parametrize(("format", "gz"), FORMATS)
def test_saved_file_loads_as_the_same_table(tmp_path, format, gz):
    table = full_table()
    path = tmp_path / f"full.{format.value}{'.gz' if gz else ''}"
    warnings = write(table, path, format, gz)
    assert warnings == [] if format is ExportFormat.PARQUET else len(warnings) <= 1
    loaded = load_table(str(path))
    assert loaded.warnings == []
    assert_same(loaded.table, table)
    number = loaded.table.domain.attributes[0]
    size = 3 if format is ExportFormat.PARQUET else "3"
    assert {k: str(v) for k, v in number.attributes.items()} == {"unit": "km", "size": "3"}, size


def test_orange_reads_the_file(tmp_path):
    table = full_table()
    write(table, tmp_path / "full.tab", ExportFormat.TAB, False)
    loaded = Table.from_file(str(tmp_path / "full.tab"))
    assert [v.name for v in loaded.domain.variables] == [v.name for v in table.domain.variables]
    np.testing.assert_allclose(loaded.X, table.X, rtol=1e-12)
    np.testing.assert_array_equal(loaded.Y, table.Y)


def test_without_annotations(tmp_path):
    table = full_table()
    write(table, tmp_path / "full.csv", ExportFormat.CSV, False, annotations=False)
    first, second, *_ = (tmp_path / "full.csv").read_text().splitlines()
    assert first.startswith('class,text,moment,fractions,numeric meta,one,"a number, with')
    assert second.startswith('"yes","quo""te, comma",')


def test_many_rows_in_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(table_writer, "TEXT_PART_ROWS", 1000)
    monkeypatch.setattr(table_writer, "PARQUET_PART_ROWS", 1000)
    rng = np.random.default_rng(0)
    domain = Domain([ContinuousVariable("x"), DiscreteVariable("d", ("b", "a"))])
    X = np.column_stack([rng.normal(size=5500), rng.integers(0, 2, 5500).astype(float)])
    table = Table.from_numpy(domain, X)
    for format, gz in FORMATS:
        path = tmp_path / f"many.{format.value}{'.gz' if gz else ''}"
        shares: list[float] = []
        request = ExportRequest(format=format, gzip=gz)
        table_writer.write_table(table, str(path), request, shares.append)
        assert len(shares) == 6 and shares[-1] == 1
        np.testing.assert_array_equal(load_table(str(path)).table.X, X)


def test_one_column_keeps_its_missing_values(tmp_path):
    """Also with a name that a reader could take for two columns."""
    table = Table.from_numpy(Domain([ContinuousVariable("x|y")]), [[1.5], [NAN], [NAN], [2.5]])
    for format in ExportFormat:
        path = tmp_path / f"one.{format.value}"
        write(table, path, format, False)
        np.testing.assert_array_equal(load_table(str(path)).table.X, table.X)


@pytest.mark.parametrize("format", ExportFormat)
def test_no_rows_and_names_with_line_breaks(tmp_path, format):
    """A table without rows can be saved, and the delimiter is found after a name that
    has a line break or other delimiters in it."""
    table = full_table()
    names = {"class": "two\nlines, and more", "text": "a;b;c;d|e"}
    domain = Domain(
        table.domain.attributes,
        table.domain.class_var.renamed(names["class"]),
        [v.renamed(names.get(v.name, v.name)) for v in table.domain.metas],
    )
    for rows in (0, 4):
        some = table.transform(domain)[:rows]
        path = tmp_path / f"{rows}.{format.value}"
        write(some, path, format, False)
        loaded = load_table(str(path)).table
        assert len(loaded) == rows
        if rows:
            assert_same(loaded, some)
        else:
            assert [v.name for v in loaded.domain.metas] == [v.name for v in domain.metas]


def test_what_a_format_loses_is_said(tmp_path):
    domain = Domain(
        [ContinuousVariable("inf"), DiscreteVariable("d", ("NA", "x"))],
        DiscreteVariable("never", ("a", " b")),
        [StringVariable("text"), StringVariable("fine")],
    )  # fmt: skip
    metas = np.array([[" spaces ", "a"], ["?", "b"]], dtype=object)
    table = Table.from_numpy(domain, [[1.0, 0], [2.0, 1]], [0, 0], metas)
    with table.unlocked():
        table.X[0, 0] = np.inf
    warnings = write(table, tmp_path / "t.csv", ExportFormat.CSV, False)
    assert len(warnings) == 3
    assert "“NA” in 'd'" in warnings[0] and "“?” in 'text'" in warnings[0]
    assert "'never', 'text'" in warnings[1] and "'fine'" not in "".join(warnings)
    assert "'inf'" in warnings[2]
    # Parquet has a sign of its own for missing values.
    assert write(table, tmp_path / "t.parquet", ExportFormat.PARQUET, False) == [warnings[2]]
    loaded = load_table(str(tmp_path / "t.parquet")).table
    assert list(loaded.metas[:, 0]) == [" spaces ", "?"]
    assert loaded.domain["d"].values == ("NA", "x")


def test_times_out_of_range_are_said(tmp_path):
    domain = Domain([times("t", True, True), times("old", True, True)])
    X = np.array([[-7e10, 0.5], [4e11, -1.5e10 + 0.5], [1.0, np.nan], [-1.5e9, 2.5e11]])
    table = Table.from_numpy(domain, X)
    for format in ExportFormat:
        path = tmp_path / f"t.{format.value}"
        warnings = write(table, path, format, False)
        X = load_table(str(path)).table.X
        kept = np.array_equal(X, table.X, equal_nan=True)
        assert kept or (warnings and warnings[0].endswith(": 't'.")), format
        np.testing.assert_array_equal(X[:, 1], table.X[:, 1])
        np.testing.assert_array_equal(X[2:, 0], table.X[2:, 0])


def test_sparse_tables_are_refused(tmp_path):
    table = Table.from_numpy(Domain([ContinuousVariable("x")]), np.eye(3)[:, :1]).to_sparse()
    with pytest.raises(OperationError, match="sparse"):
        write(table, tmp_path / "t.csv", ExportFormat.CSV, False)


def test_a_cancelled_or_failed_write_leaves_no_file(tmp_path):
    from orangecontrib.cloud.server.downloads import file_path, new_file

    with pytest.raises(KeyboardInterrupt), new_file(tmp_path, ".csv", []) as (file_id, path):
        path.write_text("half")
        raise KeyboardInterrupt
    assert file_path(tmp_path, file_id) is None and not os.listdir(tmp_path)
    with new_file(tmp_path, ".csv.gz", []) as (file_id, path):
        path.write_text("all")
    assert file_path(tmp_path, file_id).read_text() == "all"
    assert file_path(tmp_path, "../" + file_id) is None


def test_old_files_go_but_not_those_in_use(tmp_path):
    from orangecontrib.cloud.server.downloads import KEEP_FILES, file_path, new_file

    ids = []
    for _ in range(KEEP_FILES + 3):
        with new_file(tmp_path, ".csv", []) as (file_id, path):
            path.write_text("x")
        ids.append(file_id)
    assert all(file_path(tmp_path, i) for i in ids)  # all written just now
    for i in ids:
        os.utime(tmp_path / f"{i}.csv", (1, 1))
    assert file_path(tmp_path, ids[0]) is not None  # in use again
    with new_file(tmp_path, ".csv", []) as (_, path):
        path.write_text("x")
    left = [i for i in ids if (tmp_path / f"{i}.csv").exists()]
    assert ids[0] in left and len(left) == KEEP_FILES - 1
    # Files that a killed worker didn't finish go too, but not one that is written now.
    dead, alive = tmp_path / "d-1.csv.unfinished", tmp_path / "d-2.csv.unfinished"
    dead.touch()
    alive.touch()
    os.utime(dead, (1, 1))
    with new_file(tmp_path, ".csv", []) as (_, path):
        path.write_text("x")
    assert alive.exists() and not dead.exists()


def test_a_file_download_continues_after_a_break(tmp_path):
    data = os.urandom(3_000_000)
    with downloads.new_file(tmp_path / "downloads", ".csv", []) as (file_id, path):
        path.write_bytes(data)
    config = ServerConfig(token="token", data_dir=tmp_path)
    app = create_app(config, routers=[downloads.router])
    with https_server(app, tmp_path) as (url, cert, _), CloudClient(url, "token", cert) as client:
        cutting = _CuttingTransport(client._http._transport, limit=1_000_000, cuts=2)
        client._http._transport, client.retry_backoff = cutting, 0.01
        file = io.BytesIO()
        client.download_file(file_id, file)
    assert file.getvalue() == data
    assert cutting.ranges == [None, "bytes=1000000-", "bytes=2000000-"]


# --------------------------------------------------------------------------
# Links


class FakeStorage:
    """Storage that takes parts at ``/part?n=1&sig=secret`` (S3, Azure) and upload
    sessions at ``/session?upload_id=secret`` (Google)."""

    def __init__(self):
        self.parts: dict[str, bytes] = {}
        self.headers: list[dict[str, str]] = []
        self.session = b""
        self.refuse: list[tuple[int, str]] = []  #: answers for the next requests
        storage = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                storage.headers.append(dict(self.headers))
                if storage.refuse:
                    status, code = storage.refuse.pop(0)
                    if not status:  # the connection breaks
                        self.close_connection = True
                        return None
                    return self.answer(status, {}, f"<Error><Code>{code}</Code>sig=secret</Error>")
                if self.path.startswith("/part"):
                    storage.parts[self.path] = body
                    return self.answer(200, {"ETag": f'"{len(storage.parts)}"'})
                where = self.headers["Content-Range"].split()[1]
                if not where.startswith("*"):
                    start = int(where.split("-")[0])
                    assert start == len(storage.session)
                    storage.session += body
                n = len(storage.session)
                self.answer(308, {"Range": f"bytes=0-{n - 1}"} if n else {})

            def answer(self, status, headers, text=""):
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(text))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(text.encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def storage(monkeypatch):
    monkeypatch.setattr(links, "RETRY_DELAYS", (0, 0))
    fake = FakeStorage()
    yield fake
    fake.close()


def parts_of(storage: FakeStorage, data: bytes, size: int, **kwargs) -> list[FilePart]:
    return [
        FilePart(
            url=f"{storage.url}/part?n={i}&sig=secret",
            offset=i,
            length=min(size, len(data) - i),
            **kwargs,
        )
        for i in range(0, len(data), size)
    ]


def nothing(*args):
    """No progress, never cancelled."""


def test_parts_arrive_in_order_after_breaks(storage):
    data = os.urandom(2500)
    storage.refuse = [(503, "SlowDown"), (0, "")]
    sent = links.send_parts(io.BytesIO(data), parts_of(storage, data, 1000), nothing, nothing)
    assert (len(sent.etags), sent.refused) == (3, "")
    assert b"".join(storage.parts.values()) == data
    assert not any("Content-MD5" in h or "Authorization" in h for h in storage.headers)
    links.send_parts(
        io.BytesIO(data), parts_of(storage, data, 9999, with_md5=True), nothing, nothing
    )
    assert "Content-MD5" in storage.headers[-1]


def test_a_refused_link_ends_without_its_secret(storage, caplog):
    data = b"x" * 2000
    parts = parts_of(storage, data, 1000)
    assert "secret" not in repr(SendFileRequest(parts=parts))
    storage.refuse = [(403, "ExpiredToken")]
    sent = links.send_parts(io.BytesIO(data), parts, nothing, nothing)
    assert (sent.etags, sent.refused) == ([], "403 ExpiredToken")
    storage.refuse = [(503, "Busy")] * 3
    with pytest.raises(OperationError) as failed:
        links.send_parts(io.BytesIO(data), parts, nothing, nothing)
    bad = FilePart(url="http://127.0.0.1/a b?sig=secret", offset=0, length=1)
    with pytest.raises(OperationError) as invalid:
        links.send_parts(io.BytesIO(data), [bad], nothing, nothing)
    assert "secret" not in f"{failed.value} {invalid.value} {caplog.text}"


@pytest.mark.parametrize("reads_all", [True, False])
def test_a_link_refused_before_all_is_sent(reads_all):
    """Storage may answer, and close the connection, before it has read the part."""
    server = socket.create_server(("127.0.0.1", 0))
    requests = []

    def serve():
        with contextlib.suppress(OSError):  # until the test closes it
            while True:
                connection, _ = server.accept()
                requests.append(connection.recv(65536))
                body = b"<Code>ExpiredToken</Code>"
                head = f"HTTP/1.1 403 Forbidden\r\nContent-Length: {len(body)}\r\n\r\n"
                connection.sendall(head.encode() + body)
                connection.settimeout(1)
                with contextlib.suppress(OSError):
                    while reads_all and connection.recv(1 << 20):
                        pass
                connection.shutdown(socket.SHUT_WR)
                time.sleep(0.2)
                connection.close()

    threading.Thread(target=serve, daemon=True).start()
    size = 32 * 1024**2
    url = f"http://127.0.0.1:{server.getsockname()[1]}/part?sig=secret"
    part = FilePart(url=url, offset=0, length=size)
    sent = links.send_parts(io.BytesIO(bytes(size)), [part], nothing, nothing)
    server.close()
    assert (sent.refused, len(requests)) == ("403 ExpiredToken", 1)


def test_a_session_gets_all_but_the_end(storage, monkeypatch):
    monkeypatch.setattr(links, "SESSION_BYTES", SESSION_UNIT)
    data = os.urandom(2 * SESSION_UNIT + 10)
    session = UploadSession(url=f"{storage.url}/session?upload_id=secret", stop=2 * SESSION_UNIT)
    assert "secret" not in repr(session)
    progress: list[int] = []
    sent = links.send_to_session(io.BytesIO(data), len(data), session, progress.append, nothing)
    assert sent.refused == "" and storage.session == data[: 2 * SESSION_UNIT]
    assert progress[-1] == 2 * SESSION_UNIT
    storage.refuse = [(410, "")]
    sent = links.send_to_session(io.BytesIO(data), len(data), session, nothing, nothing)
    assert sent.refused == "410"


def test_gzip_is_a_plain_gzip_file(tmp_path):
    table = Table.from_numpy(Domain([ContinuousVariable("x")]), [[1.0], [2.0]])
    write(table, tmp_path / "t.csv.gz", ExportFormat.CSV, True)
    assert gzip.decompress((tmp_path / "t.csv.gz").read_bytes()).startswith(b"x\ncontinuous\n")
