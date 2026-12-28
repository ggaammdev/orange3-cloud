"""The usage statistics' messages (``protocol/usage.py``) and their collector
(``collector/``), with a list instead of BigQuery."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from orangecontrib.cloud.client.providers.registry import BUILTIN, get_provider
from orangecontrib.cloud.protocol import usage
from orangecontrib.cloud.protocol.errors import ErrorCode

ROOT = Path(__file__).parent.parent

DAY = {
    "kind": "day",
    "format": 1,
    "test": True,
    "new_installation": True,
    "first_this_week": True,
    "first_this_month": False,
    "addon_version": "1.3.0.dev0",
    "orange_version": "3.41.0",
    "python_version": "3.12",
    "os": "macos",
    "os_version": 26,
}
SUMMARY = {
    "kind": "summary",
    "format": 1,
    "test": True,
    "addon_version": "1.3.0",
    "widgets": ["OWCloudFile", "OWCloudTestAndScore"],
    "machines": [{"cloud": "gcp", "size": "n2-standard-16"}],
    "largest_table": "1m_to_10m",
    "stops": [{"how": "user", "count": 1}],
    "errors": [{"code": "out_of_memory", "count": 2}],
}


@pytest.fixture
def app_module(monkeypatch):
    """``collector/app.py``, imported as in its image: from the folder above."""
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("collector.app")


@pytest.fixture
def rows():
    return []


@pytest.fixture
def client(app_module, rows):
    app = app_module.create_app(
        lambda table, row: rows.append((table, row)), today=lambda: date(2026, 12, 28)
    )
    return TestClient(app)


def test_messages_are_stored_with_the_date_only(client, rows):
    assert client.get("/health").json() == {"status": "ok"}
    for message in (DAY, SUMMARY):
        assert client.post(usage.USAGE_PATH, json=message).status_code == 204
    fields = [{k: v for k, v in m.items() if k != "kind"} for m in (DAY, SUMMARY)]
    assert rows == [
        ("days", {"date": "2026-12-28", **fields[0]}),
        ("summaries", {"date": "2026-12-28", **fields[1]}),
    ]


@pytest.mark.parametrize(
    "message",
    [
        {**DAY, "user": "x"},  # an unknown field
        {**SUMMARY, "machines": [{"cloud": "gcp", "size": "local", "project": "x"}]},
        {k: v for k, v in DAY.items() if k != "test"},  # a missing one
        {**SUMMARY, "widgets": ["OWCloud" + "A" * 41]},  # too long a name
        {**SUMMARY, "widgets": ["my data.csv"]},  # free text
        {**SUMMARY, "machines": [{"cloud": "gcp", "size": "10.0.0.1"}]},
        {**SUMMARY, "errors": [{"code": "no such file: a.csv", "count": 1}]},
        {**SUMMARY, "errors": [{"code": "internal", "count": 0}]},
        {**DAY, "orange_version": "3.41.0+my.build"},
        {**DAY, "orange_version": "3.41.0\n"},
        {**DAY, "test": 1},  # another type
        {**DAY, "format": 2},
        {**DAY, "kind": "other"},
        [DAY],
        "text",
    ],
)
def test_what_does_not_fit_is_refused(client, rows, message):
    answer = client.post(usage.USAGE_PATH, json=message)
    assert answer.status_code == 422
    assert answer.json() == {"error": "This isn't a message of the usage statistics."}
    assert rows == []


def test_large_messages_are_refused(client, app_module, rows):
    padding = " " * app_module.MAX_BYTES  # a message that fits, but for its size
    answer = client.post(usage.USAGE_PATH, content=json.dumps(DAY) + padding)
    assert answer.status_code == 413
    assert rows == []


def test_the_limit_of_messages_a_day(app_module, rows):
    days = [date(2026, 12, 28)] * 3 + [date(2026, 12, 29)]
    app = app_module.create_app(
        lambda table, row: rows.append(row["date"]), today=lambda: days.pop(0), max_messages_a_day=2
    )
    client = TestClient(app)
    answers = [client.post(usage.USAGE_PATH, json=DAY).status_code for _ in range(4)]
    assert answers == [204, 204, 429, 204]
    assert rows == ["2026-12-28", "2026-12-28", "2026-12-29"]


def test_a_failed_write_is_reported_without_the_message(app_module, caplog):
    def write(table, row):
        raise app_module.WriteError("BigQuery answered 500")

    answer = TestClient(app_module.create_app(write)).post(usage.USAGE_PATH, json=SUMMARY)
    assert answer.status_code == 503
    assert [r.getMessage() for r in caplog.records if r.name == "collector"] == [
        "A row wasn't written: BigQuery answered 500"
    ]


@pytest.mark.parametrize(
    ("status", "answer", "reason"),
    [
        (
            200,
            {"insertErrors": [{"errors": [{"reason": "invalid", "message": "a value"}]}]},
            "invalid",
        ),
        (403, {"error": {"errors": [{"reason": "accessDenied"}]}}, "accessDenied"),
        (502, "not JSON's error", "no reason given"),
    ],
)
def test_what_bigquery_refuses_is_an_error(app_module, monkeypatch, status, answer, reason):
    bigquery = sys.modules["collector.bigquery"]
    sent = []

    class Session:
        def __init__(self, credentials):
            pass

        def post(self, url, json, timeout):
            sent.append((url, json))
            return SimpleNamespace(status_code=status, json=lambda: answer)

    monkeypatch.setattr(bigquery.google.auth, "default", lambda scopes: (None, "a-project"))
    monkeypatch.setattr(bigquery, "AuthorizedSession", Session)
    with pytest.raises(bigquery.WriteError, match=rf"\b{reason}\)?$"):
        bigquery.BigQueryTables().write("days", {"date": "2026-12-28"})
    [(url, body)] = sent
    assert url.endswith("/projects/a-project/datasets/usage/tables/days/insertAll")
    assert body == {"rows": [{"json": {"date": "2026-12-28"}}]}


def columns(model: type[BaseModel]) -> dict:
    """The fields of a message model, with those of the models in its lists."""
    found = {}
    for name, field in model.model_fields.items():
        inner = [a for a in getattr(field.annotation, "__args__", ()) if isinstance(a, type)]
        nested = [a for a in inner if issubclass(a, BaseModel)]
        found[name] = columns(nested[0]) if nested else None
    return found


@pytest.mark.parametrize(
    ("table", "model"), [("days", usage.DayMessage), ("summaries", usage.SummaryMessage)]
)
def test_tables_have_the_messages_fields(table, model):
    def names(fields):
        return {f["name"]: names(f["fields"]) if "fields" in f else None for f in fields}

    schema = json.loads((ROOT / "collector" / f"schema-{table}.json").read_text())
    expected = {k: v for k, v in columns(model).items() if k != "kind"}
    assert names(schema) == {"date": None, **expected}


def test_the_add_ons_names_fit_and_a_full_summary_is_small_enough(app_module):
    """Every Cloud widget, machine size and error code of this version can be sent."""
    widgets = [
        node.name
        for path in (ROOT / "orangecontrib" / "cloud" / "widgets").glob("ow*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name.startswith("OWCloud")
    ]
    sizes = {cloud: get_provider(cloud).machine_sizes for cloud, _, _ in BUILTIN}
    sizes["local"] = get_provider("local").machine_types()  # it has no list to choose from
    machines = [
        {"cloud": c, "size": s} for c in sizes for s in ("other", *(t.name for t in sizes[c]))
    ]
    assert len(widgets) > 60 and {"cloud": "local", "size": "local"} in machines
    message = {
        **SUMMARY,
        "widgets": sorted(widgets),
        "machines": machines,
        "errors": [{"code": code.value, "count": 1_000_000} for code in ErrorCode],
    }
    usage.USAGE_MESSAGE.validate_json(json.dumps(message))
    assert len(json.dumps(message)) < app_module.MAX_BYTES / 2


def test_the_messages_module_imports_only_pydantic():
    """The collector's image has no other file of the add-on."""
    tree = ast.parse(Path(usage.__file__).read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported == {"__future__", "typing", "pydantic"}
