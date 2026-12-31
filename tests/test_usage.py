"""The anonymous usage statistics (``client/usage.py``): what is counted, what is sent and
when, with a collector on this computer that accepts only the messages of the protocol."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from Orange.data import Table
from Orange.widgets.visualize.utils.vizrank import RunState
from pydantic import ValidationError
from step_widgets import StepWidgetTest

from orangecontrib.cloud.client import usage
from orangecontrib.cloud.client.errors import CloudConnectionError, CloudOutOfMemoryError
from orangecontrib.cloud.client.providers.base import MachineHandle, state_dir
from orangecontrib.cloud.client.providers.registry import get_provider
from orangecontrib.cloud.client.usage import QUIT_WAIT, UsageStatistics, marks, rows_range
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.usage import USAGE_MESSAGE, USAGE_PATH
from orangecontrib.cloud.settings import CloudSettings, UsageSettings
from orangecontrib.cloud.widgets.owclouddatainfo import OWCloudDataInfo
from orangecontrib.cloud.widgets.owcloudfile import OWCloudFile
from orangecontrib.cloud.widgets.owcloudsievediagram import OWCloudSieveDiagram

MONDAY = date(2026, 12, 28)
#: Seconds to wait for an answer when Orange quits, here: a busy computer's comes late, and
#: a message without one counts as sent.
PATIENCE = 20.0


class FakeCollector(ThreadingHTTPServer):
    """Keeps the messages it gets. ``status``: its answer; ``delay``: seconds before it."""

    daemon_threads = True
    block_on_close = False

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.messages, self.headers = [], []
        self.status, self.delay = 204, 0.0
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def kinds(self):
        return [message["kind"] for message in self.messages]

    def summary(self):
        """The last summary (when Orange quits, it goes side by side with the day)."""
        return [message for message in self.messages if message["kind"] == "summary"][-1]

    def wait_for(self, n, timeout=10):
        """The messages, once there are ``n``."""
        end = time.monotonic() + timeout
        while len(self.messages) < n:
            assert time.monotonic() < end, f"only {self.messages}"
            time.sleep(0.01)
        return self.messages

    def close(self):
        self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        try:
            USAGE_MESSAGE.validate_json(body)
            status = self.server.status if self.path == USAGE_PATH else 404
        except ValidationError:
            status = 422
        self.server.headers.append(dict(self.headers))
        self.server.messages.append(json.loads(body))
        time.sleep(self.server.delay)
        self.send_response(status)
        self.end_headers()

    def log_message(self, *args):
        """Not on the tests' output."""


def allow(url):
    """The environment of a user who doesn't refuse, with a collector of ours."""
    return {usage.URL_VARIABLE: url, "DO_NOT_TRACK": "", "CI": ""}


@pytest.fixture
def collector(monkeypatch):
    server = FakeCollector()
    for name, value in allow(server.url).items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(usage, "QUIT_WAIT", PATIENCE)
    UsageSettings(notice_shown=True).save()
    yield server
    server.close()


def session(today=MONDAY, *, quits=True, use=None):
    """An Orange session on ``today`` with a Cloud widget."""
    statistics = UsageStatistics(today=lambda: today)
    statistics.widget_opened()
    if use is not None:
        use(statistics)
    if quits:
        statistics.close()
        statistics.wait()
    return statistics


def kept():
    path = state_dir() / "usage.json"
    return json.loads(path.read_text()) if path.exists() else None


def settle(done, timeout=10):
    end = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.01)


# What is counted


def test_what_a_session_sends(collector):
    """The two messages with the listed fields only, and headers that say nothing."""

    def use(statistics):
        for name in ("n2-standard-16", "my-own-size"):
            handle = MachineHandle("gcp", "m", "vm", "https://x", "", "", machine_type=name)
            statistics.count_machine(handle, lambda h: get_provider(h.provider))
        handle = MachineHandle("someones", "m", "vm", "https://x", "", "", machine_type="secret")
        statistics.count_machine(handle, lambda h: pytest.fail("not one of the add-on's"))
        for rows in (5, 2_000_000, None, 70):
            statistics.count_result(OWCloudFile, rows)
        statistics.count_result(type("OWCloudMine", (), {"__module__": "my.widgets"}), 10**9)
        statistics.count_error(ErrorCode.OUT_OF_MEMORY)
        statistics.count_error(ErrorCode.OUT_OF_MEMORY)
        statistics.count_error(None)
        collector.wait_for(1)  # the day is sent at once, the summary when Orange quits

    session(use=use)
    day, summary = collector.wait_for(2)
    assert {k: day[k] for k in ("kind", "format", "test", "new_installation")} == {
        "kind": "day", "format": 1, "test": True, "new_installation": True,
    }  # fmt: skip
    assert set(day) == {
        "kind", "format", "test", "new_installation", "first_this_week", "first_this_month",
        "addon_version", "orange_version", "python_version", "os", "os_version",
    }  # fmt: skip
    assert summary == {
        "kind": "summary", "format": 1, "test": True, "addon_version": day["addon_version"],
        "widgets": ["OWCloudFile"], "largest_table": "1m_to_10m",
        "machines": [{"cloud": "gcp", "size": s} for s in ("n2-standard-16", "other")],
        "errors": [{"code": "out_of_memory", "count": 2}],
    }  # fmt: skip
    for headers in collector.headers:
        assert headers.pop("User-Agent") == "orange3-cloud"
        assert {h.lower() for h in headers} == {
            "host", "accept", "accept-encoding", "connection", "content-length", "content-type",
        }  # fmt: skip


def test_ranges_of_rows():
    limits = {0: "under_100k", 100_000: "100k_to_1m", 10**6: "1m_to_10m", 10**7: "10m_to_100m"}
    limits[10**8] = "100m_or_more"
    names = list(limits.values())
    assert [rows_range(n) for n in limits] == names
    assert [rows_range(n - 1) for n in list(limits)[1:]] == names[:-1]


def test_marks_count_each_user_once(collector):
    """Over a year of days, one user is new once, and counted once in each day, ISO week
    and month."""
    days = [MONDAY + timedelta(n) for n in (0, 0, 1, 3, 4, 6, 7, 34, 35, 36, 364, 371)]
    for today in days:
        session(today)
    sent = [m for m in collector.messages if m["kind"] == "day"]
    used = sorted(set(days))
    assert len(sent) == len(used)
    assert [m["new_installation"] for m in sent] == [True] + [False] * (len(used) - 1)
    weeks = {day.isocalendar()[:2] for day in used}
    assert sum(m["first_this_week"] for m in sent) == len(weeks)
    assert sum(m["first_this_month"] for m in sent) == len({d.strftime("%Y%m") for d in used})
    # The week goes on in the new year; the month doesn't.
    assert marks(date(2026, 12, 31), date(2027, 1, 1)) == {
        "new_installation": False, "first_this_week": False, "first_this_month": True,
    }  # fmt: skip


def test_an_orange_left_open_over_night(collector):
    today = [MONDAY]
    statistics = UsageStatistics(today=lambda: today[0])
    statistics.widget_opened()
    collector.wait_for(1)
    today[0] += timedelta(1)
    statistics.count_result(OWCloudFile, 1)
    statistics.count_result(OWCloudFile, 1)
    collector.wait_for(2)
    statistics.close()
    collector.wait_for(3)
    assert collector.kinds() == ["day", "day", "summary"]


def test_a_day_that_arrives_after_midnight(collector):
    """It counts for the day it was made for. So the new day is sent too, with its marks."""
    sunday = MONDAY - timedelta(1)
    today = [sunday]
    send = UsageStatistics._send

    def over_midnight(self, *args):
        today[0] = MONDAY
        return send(self, *args)

    statistics = UsageStatistics(today=lambda: today[0])
    with patch.object(UsageStatistics, "_send", over_midnight):
        statistics.widget_opened()
        collector.wait_for(1)
        settle(lambda: statistics._sending is None)
    assert kept()["last_day"] == sunday.isoformat()
    statistics.count_result(OWCloudFile, 1)
    day = collector.wait_for(2)[1]
    assert day["kind"] == "day" and day["first_this_week"] and not day["new_installation"]
    statistics.close()
    statistics.wait()
    assert collector.kinds() == ["day", "day", "summary"]


# When nothing is sent


@pytest.mark.parametrize(
    "why", ["off", "no notice", "DO_NOT_TRACK", "CI", "development", "released"]
)
def test_nothing_is_sent_or_kept(collector, monkeypatch, why):
    if why == "off":
        UsageSettings(statistics=False, notice_shown=True).save()
    elif why == "no notice":
        UsageSettings().save()
    elif why in ("development", "released"):
        version = "1.3.0" if why == "released" else "1.3.0.dev0"
        monkeypatch.delenv(usage.URL_VARIABLE)
        monkeypatch.setattr(usage.metadata, "version", lambda name: version)
        monkeypatch.setattr(usage, "COLLECTOR_URL", collector.url)
    else:
        monkeypatch.setenv(why, "1")
    session(use=lambda s: s.count_result(OWCloudFile, 10))
    time.sleep(0.3)
    assert collector.messages == [] and kept() is None


def test_released_versions_would_send_to_the_developers_collector(collector, monkeypatch):
    """Once they are switched on."""
    monkeypatch.setattr(usage, "RELEASES_SEND", True)
    monkeypatch.delenv(usage.URL_VARIABLE)
    versions = {"orange3-cloud": "1.3.0", "orange3": "3.42.0.dev0+abc123"}
    monkeypatch.setattr(usage.metadata, "version", versions.get)
    monkeypatch.setattr(usage, "COLLECTOR_URL", collector.url)
    session()
    day, summary = sorted(collector.wait_for(2), key=lambda message: message["kind"])
    assert not day["test"] and not summary["test"]
    assert (day["addon_version"], day["orange_version"]) == ("1.3.0", "3.42.0")


def test_the_session_that_shows_the_notice_sends_when_orange_quits(collector):
    """So the user can turn it off before anything is sent."""
    for turns_off in (True, False):
        UsageSettings().save()
        statistics = session(quits=False)
        statistics.count_result(OWCloudFile, 10)
        UsageSettings(notice_shown=True).save()  # the notice comes after the first result
        statistics.count_result(OWCloudDataInfo, 10)
        settle(lambda: kept() is not None)
        assert collector.messages == []
        if turns_off:
            statistics.turn(False)
            assert kept() is None and not UsageSettings.load().statistics
        statistics.count_result(OWCloudDataInfo, 10)
        statistics.close()
        statistics.wait()
        assert (kept() is None) == turns_off
        assert len(collector.messages) == (0 if turns_off else 2)
    collector.wait_for(2)
    assert sorted(collector.kinds()) == ["day", "summary"]


def test_turned_off_and_on_again(collector):
    """What was used before the choice, and while it was off, isn't sent. Saving the other
    settings doesn't turn it on."""
    others = CloudSettings.load()
    statistics = session(quits=False, use=lambda s: s.count_result(OWCloudFile, 10))
    collector.wait_for(1)
    statistics.turn(False)
    others.save()
    assert not UsageSettings.load().statistics and kept() is None
    statistics.count_error(ErrorCode.INTERNAL)
    statistics.turn(True)
    statistics.count_result(OWCloudDataInfo, None)
    statistics.close()
    statistics.wait()
    summary = collector.summary()
    assert summary["widgets"] == ["OWCloudDataInfo"] and summary["errors"] == []


@pytest.mark.parametrize("answer", [204, 503])
def test_turned_off_and_on_while_a_message_is_on_its_way(collector, answer):
    """The summaries that waited are deleted: they aren't sent, nor kept again."""
    collector.status = 503
    for _ in range(2):
        session(use=lambda s: s.count_result(OWCloudFile, 10))
    settle(lambda: len(kept()["waiting"]) == 2)
    collector.messages.clear()
    collector.status, collector.delay = answer, 0.5
    statistics = session(quits=False)
    collector.wait_for(1)
    statistics.turn(False)
    statistics.turn(True)
    collector.wait_for(2)  # the day again, as for a new installation
    settle(lambda: statistics._sending is None)
    assert collector.kinds() == ["day", "day"] and kept()["waiting"] == []


def test_turned_off_when_the_file_cannot_be_deleted(collector):
    """It is off without an error, and what was left is deleted with the next choice."""
    collector.status = 503
    session()
    settle(lambda: len(kept()["waiting"]) == 1)
    statistics = session(quits=False)
    with patch.object(type(state_dir()), "unlink", side_effect=PermissionError("in use")):
        statistics.turn(False)
    assert not UsageSettings.load().statistics and kept() is not None
    statistics.turn(True)
    settle(lambda: kept() is not None and kept()["waiting"] == [])


# When the collector doesn't answer


def test_summaries_wait_when_the_collector_fails(collector):
    """At most the last seven, for the next start. The marks of a day that wasn't sent are
    those of the next one."""
    collector.status = 503
    for n in range(9):
        session(MONDAY + timedelta(n), use=lambda s, n=n: s.count_result(OWCloudFile, 10**n))
    settle(lambda: len(kept()["waiting"]) == usage.MAX_WAITING)
    assert kept()["last_day"] is None
    collector.messages.clear()
    collector.status = 204
    session(MONDAY + timedelta(9), quits=False)
    day, *summaries = collector.wait_for(8)
    assert day["new_installation"] and day["first_this_week"]
    sizes = [m["largest_table"] for m in summaries]
    assert sizes == [rows_range(10**n) for n in range(2, 9)]
    settle(lambda: kept()["waiting"] == [])


def test_no_connection(collector, monkeypatch):
    collector.close()
    session()
    settle(lambda: len(kept()["waiting"]) == 1)
    assert kept()["last_day"] is None


def test_refused_messages_are_not_sent_again(collector):
    collector.status = 422
    session()
    collector.wait_for(2)
    time.sleep(0.2)
    assert kept()["waiting"] == []


def test_a_collector_that_hangs(collector, monkeypatch):
    """Orange doesn't wait for it, and what it got isn't sent a second time."""
    monkeypatch.setattr(usage, "QUIT_WAIT", QUIT_WAIT)
    collector.delay = 5
    statistics = session(quits=False)
    began = time.monotonic()
    for _ in range(200):
        statistics.count_result(OWCloudFile, 10)
    assert time.monotonic() - began < 0.5
    collector.wait_for(1)
    began = time.monotonic()
    statistics.close()
    assert time.monotonic() - began < 0.5
    statistics.wait()
    assert time.monotonic() - began < QUIT_WAIT + 0.5
    collector.wait_for(2)
    settle(lambda: kept()["waiting"] == [])
    collector.delay = 0
    session()
    collector.wait_for(3)
    assert collector.kinds() == ["day", "summary", "summary"]


def test_a_crash_and_a_broken_file(collector):
    session(quits=False, use=lambda s: s.count_result(OWCloudFile, 10))
    collector.wait_for(1)
    settle(lambda: kept()["last_day"] and kept()["session"]["widgets"] == ["OWCloudFile"])
    session(quits=False)  # Orange starts again
    collector.wait_for(2)
    assert collector.summary()["widgets"] == ["OWCloudFile"]
    settle(lambda: kept()["waiting"] == [])
    (state_dir() / "usage.json").write_text('{"last_day": 5}')
    session()
    collector.wait_for(4)


def test_quitting_while_the_day_is_on_its_way(collector):
    """It isn't sent a second time, and Orange waits until the collector has got it."""
    sending = threading.Event()
    send = UsageStatistics._send

    def slowly(self, *args):
        sending.set()
        time.sleep(0.3)
        return send(self, *args)

    with patch.object(UsageStatistics, "_send", slowly):
        statistics = session(quits=False)
        assert sending.wait(10)
        statistics.close()
        statistics.wait()
    assert sorted(collector.kinds()) == ["day", "summary"]


def test_the_day_arrives_just_when_orange_quits(collector):
    """The thread's message goes through after quitting has read the file: it still isn't
    sent a second time."""
    sending, go_on = threading.Event(), threading.Event()
    send, update = UsageStatistics._send, UsageStatistics._update

    def held_up(self, *args):
        sending.set()
        assert go_on.wait(10)
        return send(self, *args)

    def arrives_after(self, change, choice):
        kept = update(self, change, choice)
        if change == self._end_session:
            go_on.set()
            settle(lambda: self._sending is None)
        return kept

    with patch.multiple(UsageStatistics, _send=held_up, _update=arrives_after):
        statistics = session(quits=False)
        assert sending.wait(10)
        statistics.close()
        statistics.wait()
    assert sorted(collector.kinds()) == ["day", "summary"]


def test_errors_stay_inside(collector):
    """A folder that can't be written to is no error for the widget, nor for quitting."""
    with patch.object(usage, "write_private", side_effect=PermissionError("read-only")):
        session(use=lambda s: s.count_result(OWCloudFile, 10))


# With the widgets


class TestWorkflow(StepWidgetTest):
    __test__ = True

    def setUp(self):
        self.collector = FakeCollector()
        environment = patch.dict(os.environ, allow(self.collector.url))
        environment.start()
        self.addCleanup(self.collector.close)
        self.addCleanup(environment.stop)
        UsageSettings(notice_shown=True).save()
        super().setUp()

    def test_a_small_workflow(self):
        """Results, a ranking, an error of the machine and quitting. The widgets of the
        workflow are counted, whose names, data and columns aren't sent."""
        w, _ = self.run_widget(OWCloudDataInfo, self.data)
        assert self.collector.wait_for(1)[0]["kind"] == "day"
        w.on_exception(CloudOutOfMemoryError(ErrorCode.OUT_OF_MEMORY, "column secret"))
        w.on_exception(CloudConnectionError("https://203.0.113.7 is gone"))

        sieve, _ = self.run_widget(OWCloudSieveDiagram, self.upload(Table("zoo")))
        counted = self.session.usage.count_result
        with patch.object(self.session.usage, "count_result", side_effect=counted) as count:
            sieve.vizrank_button().click()
            dialog = sieve.vizrank_dialog
            self.process_events(lambda: dialog.run_state.state == RunState.Done, timeout=60000)
            self.wait_until_finished(sieve, timeout=60000)
        widget, rows = count.call_args_list[0].args
        assert (widget.__name__, rows) == ("OWCloudSieveDiagram", 101)
        dialog.on_exception(CloudOutOfMemoryError(ErrorCode.OUT_OF_MEMORY, "again"))

        self.session.shutdown()  # Orange quits, with the machine running
        summary = self.collector.wait_for(2)[1]
        version = summary.pop("addon_version")
        assert re.fullmatch(r"[0-9.]+(\.dev[0-9]+)?", version)
        assert summary == {
            "kind": "summary", "format": 1, "test": True, "machines": [],
            "widgets": ["OWCloudDataInfo", "OWCloudSieveDiagram", "OWCloudUpload"],
            "largest_table": "under_100k",
            "errors": [{"code": "out_of_memory", "count": 2}],
        }  # fmt: skip

    def test_the_largest_table(self):
        """The rows are the machine's, not those of the placeholder or of a page."""
        rows = []
        self.session.usage = SimpleNamespace(
            widget_opened=lambda: None,
            opened_before=False,
            needs_notice=lambda: False,
            count_result=lambda widget, n: rows.append(n),
            close=lambda: None,
            wait=lambda: None,
        )
        self.run_widget(OWCloudDataInfo, self.data)
        assert rows[-1] == self.N_ROWS
