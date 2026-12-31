"""Anonymous usage statistics: what the add-on counts, and when it sends it.

:class:`UsageStatistics` belongs to the :class:`~orangecontrib.cloud.client.session.
CloudSession`. The Cloud widgets, their ranking dialogs and the session tell it what was
used, and it sends the two messages of :mod:`~orangecontrib.cloud.protocol.usage` to their
collector (``collector/`` in the repository):

* ``day``, once on a day with a Cloud widget. Its marks (new installation, first use this
  week, first use this month) follow from the date of the last one, which stays on this
  computer. A day that couldn't be sent isn't sent later, because the collector adds the
  date: the next one has its marks.
* ``summary``, when Orange quits: the Cloud widgets that showed a result, clouds and machine
  sizes, the largest table as a range, and the error codes.

**They are switched off for now** (:data:`RELEASES_SEND`): no version sends anything, shows the
notice or has their box in Cloud settings, unless :data:`URL_VARIABLE` names a collector.

**Nothing is sent** (:meth:`UsageStatistics._allowed`, the one guard) if the user turned the
statistics off, with ``DO_NOT_TRACK=1`` or ``CI`` set, or before the user was shown the
notice about them (:mod:`~orangecontrib.cloud.gui.usage_notice`). Until then nothing is
written to a file either; Orange's settings only say that a Cloud widget was opened, because
then a later session shows the notice without waiting for a result. In the session that
first shows it, everything waits until Orange quits, so that the user can turn it off
before. Development versions send nothing unless :data:`URL_VARIABLE` names a collector, and
then their messages are marked as tests.

**It never disturbs the user's work:** counting only notes something in memory, a thread
does the rest, and what fails is logged at debug level. Quitting Orange waits for it for
:data:`QUIT_WAIT` seconds at most.

**A message counts as sent once the collector has got all of it**, unless it answers with an
error. Its answer often comes too late when Orange quits: with no traffic, Cloud Run starts
the collector first, which takes some seconds, and it then stores the message although
nobody waits any more. Sending it again would count it twice. A summary that wasn't sent is
kept for the next start, the last :data:`MAX_WAITING` of them.

``usage.json`` in the add-on's private folder keeps the last day with its message, the
summaries that wait and the present session's, which waits too if Orange crashes. Two
Oranges at the same time share the file, so one may send the other's unfinished summary.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import logging
import os
import platform
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx
from packaging.version import Version

from orangecontrib.cloud.client.providers.base import (
    ClusterProvider,
    MachineHandle,
    is_release,
    state_dir,
    write_private,
)
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.protocol.usage import (
    FORMAT,
    USAGE_PATH,
    DayMessage,
    ErrorCount,
    MachineSize,
    SummaryMessage,
    TableRows,
)
from orangecontrib.cloud.settings import UsageSettings

__all__ = [
    "COLLECTOR_URL",
    "QUIT_WAIT",
    "URL_VARIABLE",
    "Messages",
    "UsageStatistics",
    "marks",
    "rows_range",
]

log = logging.getLogger(__name__)

#: Whether released versions send anything. Before this changes, the public documentation has to
#: say what is sent: the notice links to a privacy page.
RELEASES_SEND = False
#: The collector of the add-on's developer.
COLLECTOR_URL = "https://usage-collector-j73ugnfrka-uc.a.run.app"
#: The environment variable with another collector's address, for development and tests.
URL_VARIABLE = "ORANGE3_CLOUD_USAGE_URL"
#: Seconds that quitting Orange waits at most.
QUIT_WAIT = 1.0
#: Seconds for each step of a request, in the background: starting the collector takes some.
TIMEOUT = 15.0
#: The most summaries that wait to be sent.
MAX_WAITING = 7
#: The largest count that a message can have.
MAX_COUNT = 1_000_000

#: The widgets that are counted: those of Orange's toolbox, not ones of tests or others.
WIDGET_MODULES = "orangecontrib.cloud.widgets.ow"
#: The clouds that a message can name (the add-on's own providers).
CLOUDS = ("local", "gcp", "aws", "azure")
SYSTEMS = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}

Message = dict[str, Any]


def rows_range(rows: int) -> TableRows:
    """The range that a table with ``rows`` rows is in."""
    if rows < 100_000:
        return "under_100k"
    if rows < 1_000_000:
        return "100k_to_1m"
    if rows < 10_000_000:
        return "1m_to_10m"
    return "10m_to_100m" if rows < 100_000_000 else "100m_or_more"


def marks(last: datetime.date | None, today: datetime.date) -> dict[str, bool]:
    """The marks of a ``day`` message, from the date of the last one (``None``: there was
    none). Weeks are ISO weeks, from Monday."""
    return {
        "new_installation": last is None,
        "first_this_week": last is None or last.isocalendar()[:2] != today.isocalendar()[:2],
        "first_this_month": last is None or (last.year, last.month) != (today.year, today.month),
    }


def operating_system() -> tuple[str, int | None]:
    """The operating system and its major version (on Linux, the kernel's)."""
    system = platform.system()
    if system == "Windows":  # Windows 11 calls itself 10.0, with a build from 22000 on
        build = sys.getwindowsversion().build
        return "windows", 11 if build >= 22000 else sys.getwindowsversion().major
    version = platform.mac_ver()[0] if system == "Darwin" else platform.release()
    major = version.partition(".")[0]
    return SYSTEMS.get(system, "other"), int(major) if major.isdecimal() else None


def _utc_today() -> datetime.date:
    return datetime.datetime.now(datetime.UTC).date()


def _set(variable: str) -> bool:
    """Whether an environment variable is set to something that means yes."""
    return os.environ.get(variable, "").strip().lower() not in ("", "0", "false", "no")


def _change_settings(**changes: bool) -> None:
    """Change some of the settings, with the lock of :class:`UsageStatistics`."""
    replace(UsageSettings.load(), **changes).save()


@contextlib.contextmanager
def _undisturbed(doing: str) -> Iterator[None]:
    """The boundary of everything here: an error ends what is in the block, and no more."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - not worth an error message to the user
        log.debug("Usage statistics: %s failed: %s: %s", doing, type(exc).__name__, exc)


@dataclass(frozen=True)
class Messages:
    """The messages exactly as they are sent, or would be if that isn't allowed."""

    day: Message
    day_sent: bool  #: today's was sent
    summary: Message  #: of the present session, so far
    waiting: list[Message]  #: summaries of earlier sessions that weren't sent yet


@dataclass
class _Used:
    """What the present session used, in memory."""

    widgets: set[str] = field(default_factory=set)
    machines: set[tuple[str, str]] = field(default_factory=set)
    rows: int | None = None
    errors: Counter[str] = field(default_factory=Counter)

    def summary(self, addon_version: str, test: bool) -> Message:
        """The ``summary`` message."""
        return SummaryMessage(
            kind="summary",
            format=FORMAT,
            test=test,
            addon_version=addon_version,
            widgets=sorted(self.widgets),
            machines=[MachineSize(cloud=c, size=s) for c, s in sorted(self.machines)],
            largest_table=None if self.rows is None else rows_range(self.rows),
            errors=[ErrorCount(code=c, count=min(n, MAX_COUNT)) for c, n in self.errors.items()],
        ).model_dump(mode="json")


@dataclass
class _Kept:
    """What ``usage.json`` keeps."""

    last_day: str | None = None  #: ISO date of the last ``day`` message
    day: Message | None = None  #: that message
    waiting: list[Message] = field(default_factory=list)  #: summaries, the oldest first
    session: Message | None = None  #: the present session's summary so far

    @classmethod
    def read(cls, path: Path) -> _Kept:
        """The file's content; nothing if there is none, or it can't be understood."""
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            last_day = values["last_day"]
            if last_day is not None:
                datetime.date.fromisoformat(last_day)
            return cls(last_day, values["day"], list(values["waiting"]), values["session"])
        except FileNotFoundError:
            return cls()
        except (ValueError, LookupError, TypeError) as exc:
            log.debug("Usage statistics: starting afresh, the file can't be read: %s", exc)
            return cls()

    def wait(self, message: Message | None) -> None:
        """Keep a summary to send it later."""
        if message is not None:
            self.waiting = [*self.waiting, message][-MAX_WAITING:]


class UsageStatistics:
    """Counts what is used, and sends it (see the module's documentation). Any thread may
    call it."""

    def __init__(self, *, today: Callable[[], datetime.date] = _utc_today):
        self._today = today
        self._version = metadata.version("orange3-cloud")
        url = os.environ.get(URL_VARIABLE)
        self._test = bool(url)
        #: The collector's address; ``None``: this version sends nothing.
        sends = RELEASES_SEND and is_release(self._version)
        self._url = url or (COLLECTOR_URL if sends else None)
        settings = UsageSettings() if self._url is None else UsageSettings.load()
        #: Whether the user knew of the statistics before this session.
        self._known_before = settings.notice_shown
        #: Whether an earlier session had a Cloud widget, and didn't show the notice.
        self.opened_before = settings.opened and not settings.notice_shown
        self._lock = threading.Lock()  # for all below, and for the file
        self._used = _Used()
        self._choice = 0  # how often the user turned them on or off
        self._opened = False  # whether there was a Cloud widget
        self._adopted = False  # whether the summary of a crashed session was looked for
        self._closed = False
        self._over = False  # Orange exits now: no thread may touch its settings any more
        self._tried: datetime.date | None = None  # the day that was tried to send
        self._sending: str | None = None  # the kind of message that the thread sends now
        self._sending_at_end: str | None = None  # the same, when Orange quit
        self._worker: threading.Thread | None = None
        self._changed = threading.Event()
        self._last_sends: list[threading.Thread] = []
        self._wait_until = 0.0

    # ------------------------------------------------------------------
    # Counting

    def widget_opened(self) -> None:
        """There is a Cloud widget."""
        if not self._opened and self.needs_notice():
            with self._lock:
                _change_settings(opened=True)
        self._opened = True
        self._note()

    def count_result(self, widget: type, rows: int | None) -> None:
        """A widget of the class ``widget`` showed a result, from tables with at most
        ``rows`` rows (``None``: from none, or not known)."""
        if not widget.__module__.startswith(WIDGET_MODULES):
            return
        with self._lock:
            self._used.widgets.add(widget.__name__)
            if rows is not None:
                self._used.rows = max(rows, self._used.rows or 0)
        self._note()

    def count_error(self, code: ErrorCode | None) -> None:
        """The machine answered with an error (``None``: one without a code, not counted)."""
        if code is None:
            return
        with self._lock:
            self._used.errors[code.value] += 1
        self._note()

    def count_machine(
        self, handle: MachineHandle, provider_of: Callable[[MachineHandle], ClusterProvider]
    ) -> None:
        """The session is connected to the machine of ``handle``."""
        cloud = handle.provider
        if cloud not in CLOUDS:
            return
        size = "local" if cloud == "local" else handle.machine_type or "other"
        if cloud != "local" and size not in {t.name for t in provider_of(handle).machine_sizes}:
            size = "other"
        with self._lock:
            self._used.machines.add((cloud, size))
        self._note()

    def _note(self) -> None:
        """Let the thread look at what changed."""
        if self._url is None or not self._opened or self._closed:
            return
        with self._lock:
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._work, name="orange3-cloud-usage", daemon=True
                )
                with _undisturbed("starting the thread"):
                    self._worker.start()
        self._changed.set()

    # ------------------------------------------------------------------
    # The notice and the user's choice

    def needs_notice(self) -> bool:
        """Whether the user has to be shown the notice before anything is sent. It isn't
        needed if nothing would be sent after it."""
        if self.never_sends() is not None:
            return False
        settings = UsageSettings.load()
        return settings.statistics and not settings.notice_shown

    def notice_shown(self) -> None:
        """The user is shown the notice: this session sends when Orange quits."""
        with self._lock:
            _change_settings(notice_shown=True)
        self._note()

    def turn(self, on: bool) -> None:
        """Turn the statistics on or off, at once. Turning them off deletes what is kept
        and what waits. What was used before the choice isn't sent."""
        with self._lock:
            was_on = UsageSettings.load().statistics
            _change_settings(statistics=on)
            self._used, self._tried = _Used(), None
            self._choice += 1
            if not (on and was_on):  # also when turned on, if deleting failed before
                with _undisturbed("deleting what is kept"):
                    self._path().unlink(missing_ok=True)
        self._note()

    @property
    def has_collector(self) -> bool:
        """Whether this version could send anything, if the user lets it."""
        return self._url is not None

    def never_sends(self) -> str | None:
        """Why nothing is sent, whatever the user chooses (``None``: that decides)."""
        if self._url is None:
            return "this version of the add-on sends no statistics"
        for variable in ("DO_NOT_TRACK", "CI"):
            if _set(variable):
                return f"{variable} is set"
        return None

    def _allowed(self) -> bool:
        """Whether anything may be sent, or written to the file, now."""
        if self._over or self.never_sends() is not None:
            return False
        settings = UsageSettings.load()
        return settings.statistics and settings.notice_shown

    # ------------------------------------------------------------------
    # What is sent

    @property
    def collector(self) -> str:
        """The address that the messages go to."""
        return self._url or COLLECTOR_URL

    def messages(self) -> Messages:
        """What is sent, to show it to the user."""
        with self._lock:
            kept = _Kept.read(self._path())
            day = self._day(kept, self._today())
            return Messages(
                day=kept.day if day is None else day,
                day_sent=day is None,
                summary=self._summary(),
                waiting=kept.waiting,
            )

    # ------------------------------------------------------------------
    # Keeping

    @staticmethod
    def _path() -> Path:
        return state_dir() / "usage.json"

    def _update(self, change: Callable[[_Kept], None], choice: int) -> _Kept | None:
        """``change`` what the file keeps, and return it; ``None`` if that isn't allowed, or
        the user made another choice after ``choice`` (what was kept then is deleted)."""
        with self._lock:
            if choice != self._choice or not self._allowed():
                return None
            kept = _Kept.read(self._path())
            before = asdict(kept)
            change(kept)
            if asdict(kept) != before:
                write_private(self._path(), json.dumps(asdict(kept)))
            return kept

    def _keep_summary(self, kept: _Kept) -> None:
        if self._closed:  # it waits already
            return
        if not self._adopted:
            kept.wait(kept.session)
            self._adopted = True
        kept.session = self._summary()

    def _summary(self) -> Message:
        return self._used.summary(Version(self._version).public, self._test)

    def _day(self, kept: _Kept, today: datetime.date) -> Message | None:
        """The ``day`` message of ``today``, unless it was sent."""
        last = datetime.date.fromisoformat(kept.last_day) if kept.last_day else None
        if last == today:
            return None
        system, system_version = operating_system()
        return DayMessage(
            kind="day",
            format=FORMAT,
            test=self._test,
            **marks(last, today),
            addon_version=Version(self._version).public,
            orange_version=".".join(map(str, Version(metadata.version("orange3")).release[:3])),
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}",
            os=system,
            os_version=system_version,
        ).model_dump(mode="json")

    # ------------------------------------------------------------------
    # Sending

    def _work(self) -> None:
        """The thread: keeps the summary, and sends once a day what is due."""
        while not self._closed:
            self._changed.wait()
            self._changed.clear()
            with _undisturbed("keeping or sending them"):
                choice = self._choice
                kept = self._update(self._keep_summary, choice)
                today = self._today()
                if kept is None or not self._known_before or self._tried == today:
                    continue
                self._tried = today
                for message in filter(None, [self._day(kept, today), *kept.waiting]):
                    if not self._send_unless_closed(message, choice, today):
                        break  # the others would fail too

    def _send_unless_closed(self, message: Message, choice: int, today: datetime.date) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._sending = message["kind"]
        try:
            return self._send(message, choice, today)
        finally:
            self._sending = None

    def close(self) -> None:
        """Orange quits: send the session's summary, and the day if it wasn't sent."""
        with _undisturbed("sending them when Orange quits"):
            if self._closed or not self._opened:
                return
            self._wait_until = time.monotonic() + QUIT_WAIT
            choice = self._choice
            kept = self._update(self._end_session, choice)
            self._closed = True
            self._changed.set()  # ends the thread
            if kept is None:
                return
            if self._sending_at_end is not None:  # wait for this one too
                self._last_sends.append(self._worker)
            today = self._today()
            day = None if self._sending_at_end == "day" else self._day(kept, today)
            for message in filter(None, [day, kept.waiting[-1]]):
                # Side by side: the collector may need seconds for the first answer.
                thread = threading.Thread(
                    target=self._send_last, args=(message, choice, today), daemon=True
                )
                thread.start()
                self._last_sends.append(thread)

    def _end_session(self, kept: _Kept) -> None:
        self._keep_summary(kept)
        kept.wait(kept.session)
        kept.session = None
        # Here, under the lock: the thread doesn't keep it again, and ``kept`` has what the
        # thread sent, or else ``_sending_at_end`` says that it is on its way.
        self._closed, self._sending_at_end = True, self._sending

    def wait(self) -> None:
        """Wait for the answers after :meth:`close`, until :data:`QUIT_WAIT` seconds after it."""
        for thread in self._last_sends:
            thread.join(max(0.0, self._wait_until - time.monotonic()))
        with self._lock:  # what a thread is just writing ends first
            self._over = True

    def _send_last(self, message: Message, choice: int, today: datetime.date) -> None:
        with _undisturbed("sending a message"):
            self._send(message, choice, today)

    def _send(self, message: Message, choice: int, today: datetime.date) -> bool:
        """Send ``message``, the only place that does; whether to go on with others.
        ``choice``: the user's when it was read, because a later one deletes it. ``today``: the
        day then, because the message can arrive after midnight."""
        if choice != self._choice or not self._allowed():
            return False
        taken_back: list[Callable[[_Kept], None]] = []

        def on_event(event: str, _: Any) -> None:
            if event.endswith("send_request_body.complete"):
                taken_back.append(self._mark_sent(message, choice, today))

        try:
            headers = {"User-Agent": "orange3-cloud"}  # without versions
            with httpx.Client(timeout=TIMEOUT, headers=headers) as client:
                answer = client.post(
                    f"{self._url}{USAGE_PATH}", json=message, extensions={"trace": on_event}
                )
        except httpx.HTTPError as exc:
            log.debug("Usage statistics: no answer: %s: %s", type(exc).__name__, exc)
            return False
        if answer.status_code == 204:
            return True
        log.debug("Usage statistics: the collector answered %s", answer.status_code)
        if answer.status_code not in (413, 422):  # those would be refused again
            for take_back in taken_back:
                self._update(take_back, choice)
        return False

    def _mark_sent(
        self, message: Message, choice: int, today: datetime.date
    ) -> Callable[[_Kept], None]:
        """Note that the collector has got ``message``, a ``day`` message as that of ``today``;
        returns what takes that back."""
        if message["kind"] == "day":
            before: list[tuple[str | None, Message | None]] = []

            def sent(kept: _Kept) -> None:
                before.append((kept.last_day, kept.day))
                kept.last_day, kept.day = today.isoformat(), message

            def take_back(kept: _Kept) -> None:
                if before:
                    kept.last_day, kept.day = before[0]

        else:

            def sent(kept: _Kept) -> None:
                if message in kept.waiting:
                    kept.waiting.remove(message)

            def take_back(kept: _Kept) -> None:
                kept.wait(message)

        self._update(sent, choice)
        return take_back
