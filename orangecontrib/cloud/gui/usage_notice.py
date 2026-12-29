"""The notice that anonymous usage statistics are sent, shown once per installation, and the
user's choice to turn them off, there or in Cloud settings.

It is one of Orange's own notifications, such as that of a new version: a small box in the
corner of the canvas windows, which doesn't stop the user's work. Nothing is sent before it
was shown (:mod:`~orangecontrib.cloud.client.usage`). So without Orange's canvas, as for a
widget opened from a script, there is no notice and nothing is sent.

It comes after a Cloud widget's first result, so that it isn't in the way of the first
steps. Who got no result in one session sees it in a later one, :data:`OPENING_WAIT` after
opening a Cloud widget. It never comes on top of an error message, nor behind a question,
such as that when Orange quits: the user couldn't click it before everything is sent.

Cloud widgets call :func:`usage_notice` when they are created and when they show a result.
"""

from __future__ import annotations

import weakref
from typing import Any

from AnyQt.QtCore import QObject, QTimer
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtWidgets import QApplication, QWidget
from AnyQt.sip import isdeleted
from Orange import canvas
from orangecanvas.utils.overlay import Notification

from orangecontrib.cloud.client.session import CloudSession

__all__ = ["PRIVACY_URL", "UsageNotice", "usage_notice"]

#: The page that says what is sent, and what never is.
PRIVACY_URL = "https://github.com/ggaammdev/orange3-cloud/blob/main/docs/privacy.md"

TITLE = "Anonymous usage statistics"
TEXT = (
    "The Cloud widgets send anonymous usage counts to their developer. Nothing personal is "
    "sent: no names, no data, no account details. You can turn this off now, or later in "
    # White as the text: Orange's notifications are dark, also in its light theme.
    f'Cloud settings. <a href="{PRIVACY_URL}" style="color: white">Privacy page</a>'
)

#: Milliseconds after a Cloud widget was opened, by when it shows if something is wrong.
OPENING_WAIT = 3000

_notice: UsageNotice | None = None


def usage_notice(session: CloudSession) -> UsageNotice:
    """The notice about ``session``'s statistics (one for the whole of Orange)."""
    global _notice
    if _notice is None or isdeleted(_notice) or _notice.session is not session:
        if _notice is not None and not isdeleted(_notice):
            _notice.deleteLater()
        _notice = UsageNotice(session, QApplication.instance())
    return _notice


def shows_error(widget: QWidget) -> bool:
    """Whether ``widget``, one of Orange's, has an error message."""
    return bool(widget.Error.active)


class UsageNotice(QObject):
    """Shows the notice when it is time, and turns the statistics on and off (see the
    module's documentation)."""

    #: The user turned the statistics on (True) or off.
    turned = Signal(bool)

    def __init__(self, session: CloudSession, parent: QObject | None = None):
        super().__init__(parent)
        self.session = session
        self._widgets: weakref.WeakSet[QWidget] = weakref.WeakSet()
        self._notification: Notification | None = None
        self._was_first = False  # of Orange's notifications, so the user has seen it
        self._timer = QTimer(self, interval=OPENING_WAIT, singleShot=True)
        self._timer.timeout.connect(self._after_opening)

    def widget_opened(self, widget: QWidget) -> None:
        """``widget``, a Cloud widget, was created."""
        self._widgets.add(widget)
        if self.session.usage.opened_before and self._notification is None:
            self._timer.start()

    def result_shown(self, widget: QWidget) -> None:
        """``widget``, a Cloud widget, shows a result."""
        if not shows_error(widget):
            self._offer()

    @Slot()
    def _after_opening(self) -> None:
        widgets = [widget for widget in self._widgets if not isdeleted(widget)]
        if widgets and not any(shows_error(widget) for widget in widgets):
            self._offer()

    # ------------------------------------------------------------------
    # The notification

    @property
    def _server(self) -> Any:
        """What shows Orange's notifications (``None`` without Orange's canvas)."""
        return getattr(canvas, "notification_server_instance", None)

    def _offer(self) -> None:
        """Give Orange the notice, once, if the user needs one."""
        server = self._server
        if self._notification is not None or server is None:
            return
        if QApplication.activeModalWidget() is not None:  # a later result or session shows it
            return
        if not self.session.usage.needs_notice():
            return
        self._notification = Notification(TITLE, TEXT, "OK", "Turn off")
        self._notification.rejected.connect(self._turn_off)
        server.registerNotification(self._notification)
        server.nextNotification.connect(self._look)
        self._look()

    def _is_first(self) -> bool:
        """Whether the notice shows: Orange shows its notifications one after the other."""
        queue = self._server.getNotificationQueue() if self._server is not None else []
        return bool(queue) and queue[0] is self._notification

    @Slot()
    def _look(self) -> None:
        """The notice counts as shown from when it is the first, not from when it waits."""
        if self._was_first or not self._is_first():
            return
        self._was_first = True
        if self.session.usage.needs_notice():
            self.session.usage.notice_shown()
        else:  # turned off while it waited
            self._withdraw()

    def _withdraw(self) -> None:
        """Take the notice away, as its close button does."""
        self._notification.clicked.emit(Notification.DismissRole)

    # ------------------------------------------------------------------
    # The user's choice

    @Slot()
    def _turn_off(self) -> None:
        self.turn(False)

    def turn(self, on: bool) -> None:
        """Turn the statistics on or off, at once."""
        self.session.usage.turn(on)
        if not on and self._is_first():
            self._withdraw()  # what it says isn't true any more
        self.turned.emit(on)
