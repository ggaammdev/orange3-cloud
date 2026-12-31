"""The notice about the anonymous usage statistics (``gui/usage_notice.py``) in Orange's own
notifications, and their box in Cloud settings (``gui/usage_box.py``), with a collector on
this computer."""

import json
import os
from unittest.mock import patch

from AnyQt.QtWidgets import QDialog, QWidget
from Orange import canvas
from orangecanvas.utils.overlay import (
    Notification,
    NotificationOverlay,
    NotificationServer,
    NotificationWidget,
)
from step_widgets import StepWidgetTest
from test_usage import PATIENCE, FakeCollector, allow, kept, settle

from orangecontrib.cloud.client import usage
from orangecontrib.cloud.client.usage import UsageStatistics
from orangecontrib.cloud.gui import usage_notice
from orangecontrib.cloud.gui.settings_dialog import CloudSettingsDialog
from orangecontrib.cloud.settings import UsageSettings
from orangecontrib.cloud.widgets.owclouddatainfo import OWCloudDataInfo

OK, TURN_OFF = NotificationWidget.Ok, NotificationWidget.Close


class NoticeTest(StepWidgetTest):
    """An installation that wasn't shown the notice, with Orange's notifications."""

    def setUp(self):
        self.collector = FakeCollector()
        self.addCleanup(self.collector.close)
        self.server, self.window = NotificationServer(), QWidget()
        self.overlay = NotificationOverlay(self.window)  # as in the canvas window
        self.server.newNotification.connect(self.overlay.addNotification)
        self.server.nextNotification.connect(self.overlay.nextWidget)
        self.addCleanup(self.window.deleteLater)
        for change in (
            patch.dict(os.environ, allow(self.collector.url)),
            patch.object(canvas, "notification_server_instance", self.server),
            patch.object(usage_notice, "OPENING_WAIT", 50),
            patch.object(usage, "QUIT_WAIT", PATIENCE),
        ):
            change.start()
            self.addCleanup(change.stop)
        super().setUp()

    def restart(self):
        """Orange quits, and starts again."""
        self.session.usage.close()
        self.session.usage.wait()
        self.session.usage = UsageStatistics()
        usage_notice.usage_notice(self.session).deleteLater()
        usage_notice._notice = None

    def titles(self):
        return [notification.title for notification in self.server.getNotificationQueue()]

    def click(self, button):
        """Click a button of the notification that shows."""
        self.overlay.currentWidget().button(button).click()

    def show_result(self):
        return self.run_widget(OWCloudDataInfo, self.data)[0]


class TestNotice(NoticeTest):
    __test__ = True

    def test_once_after_the_first_result(self):
        self.create_widget(OWCloudDataInfo)
        self.process_events()
        assert self.titles() == [] and not UsageSettings.load().notice_shown
        self.show_result()
        assert self.titles() == [usage_notice.TITLE] and UsageSettings.load().notice_shown
        assert usage_notice.PRIVACY_URL in self.overlay.currentWidget().text()
        self.show_result()
        assert self.titles() == [usage_notice.TITLE]
        self.click(OK)
        self.show_result()
        assert self.titles() == [] and self.collector.messages == []

        self.restart()  # sends the first session's messages
        assert sorted(self.collector.kinds()) == ["day", "summary"]
        self.show_result()
        assert self.titles() == []

    def test_closing_it_is_the_same_as_ok(self):
        self.show_result()
        self.overlay.currentWidget().dismissButton.click()
        assert self.titles() == [] and UsageSettings.load().statistics
        self.restart()
        assert len(self.collector.wait_for(2)) == 2

    def test_turn_off(self):
        dialog = CloudSettingsDialog(None, self.session)
        self.show_result()
        settle(lambda: kept() is not None)
        assert dialog.usage_box.checkbox.isChecked()
        self.click(TURN_OFF)
        assert self.titles() == [] and kept() is None
        assert not UsageSettings.load().statistics
        assert not dialog.usage_box.checkbox.isChecked()
        self.show_result()
        self.restart()
        self.show_result()
        self.restart()
        assert self.titles() == [] and self.collector.messages == [] and kept() is None

    def test_behind_another_notification(self):
        """It counts as shown once it is its turn. Turned off before that, it goes away."""
        for turned_off in (False, True):
            UsageSettings().save()
            self.restart()
            self.server.registerNotification(Notification("New version", "", "Download"))
            self.show_result()
            assert self.titles() == ["New version", usage_notice.TITLE]
            assert not UsageSettings.load().notice_shown
            if turned_off:
                usage_notice.usage_notice(self.session).turn(False)
            self.click(OK)
            assert UsageSettings.load().notice_shown == (not turned_off)
            assert self.titles() == ([] if turned_off else [usage_notice.TITLE])
            if not turned_off:
                self.click(OK)
        assert self.overlay.currentWidget() is None

    def test_in_a_later_session_without_a_result(self):
        """When a Cloud widget opens, but not on top of an error."""
        self.create_widget(OWCloudDataInfo)
        self.restart()
        assert self.collector.messages == [] and kept() is None
        with_error = self.create_widget(OWCloudDataInfo)
        with_error.Error.not_connected()
        self.process_events(lambda: not usage_notice.usage_notice(self.session)._timer.isActive())
        assert self.titles() == []
        with_error.Error.not_connected.clear()
        self.create_widget(OWCloudDataInfo)
        self.process_events(self.titles)
        assert UsageSettings.load().notice_shown

    def test_not_on_top_of_an_error(self):
        w = self.create_widget(OWCloudDataInfo)
        notice = usage_notice.usage_notice(self.session)
        w.Error.cloud_error("Something went wrong.")
        notice.result_shown(w)
        assert self.titles() == []
        w.Error.cloud_error.clear()
        notice.result_shown(w)
        assert self.titles() == [usage_notice.TITLE]

    def test_not_behind_a_question(self):
        """Such as that when Orange quits: nothing is sent that the user couldn't stop."""
        question = QDialog(modal=True)
        question.show()
        self.show_result()
        assert self.titles() == [] and not UsageSettings.load().notice_shown
        question.close()
        self.show_result()
        assert self.titles() == [usage_notice.TITLE]

    def test_no_notice_when_nothing_would_be_sent(self):
        def turned_off():
            UsageSettings(statistics=False).save()
            return patch.dict(os.environ)

        cases = {
            "turned off": turned_off,
            "DO_NOT_TRACK": lambda: patch.dict(os.environ, {"DO_NOT_TRACK": "1"}),
            "CI": lambda: patch.dict(os.environ, {"CI": "true"}),
            "development": lambda: patch.multiple(
                usage, URL_VARIABLE="NOT_SET", is_release=lambda version: False
            ),
            "released": lambda: patch.multiple(
                usage, URL_VARIABLE="NOT_SET", is_release=lambda version: True
            ),
            "no canvas": lambda: patch.object(canvas, "notification_server_instance", None),
        }
        for name, case in cases.items():
            UsageSettings().save()
            with self.subTest(name), case():
                self.restart()
                self.show_result()
                assert self.titles() == [] and not UsageSettings.load().notice_shown
                self.restart()
        assert self.collector.messages == [] and kept() is None


class TestCloudSettings(NoticeTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        self.open_settings()

    def open_settings(self):
        self.dialog = CloudSettingsDialog(None, self.session)
        self.box = self.dialog.usage_box

    def shown(self):
        """The messages that "What is sent…" shows, by their titles."""
        self.box.messages_button.click()
        lines = self.box.messages_dialog.view.toPlainText().splitlines()
        starts = [i for i, line in enumerate(lines) if line == "{"]
        return [
            (lines[start - 1], json.loads("\n".join(lines[start:end])))
            for start, end in zip(starts, [*(s - 1 for s in starts[1:]), None], strict=True)
        ]

    def test_no_box_while_releases_send_nothing(self):
        assert self.box.isVisibleTo(self.dialog)
        with patch.multiple(usage, URL_VARIABLE="NOT_SET", is_release=lambda version: True):
            self.restart()
        self.open_settings()
        assert not self.box.isVisibleTo(self.dialog)

    def test_the_checkbox_starts_on_and_works_at_once(self):
        UsageSettings(notice_shown=True).save()
        self.restart()
        self.open_settings()
        box = self.box
        assert box.checkbox.isChecked()
        self.show_result()
        self.collector.wait_for(1)
        settle(lambda: kept()["last_day"] and kept()["session"]["widgets"])
        box.checkbox.click()
        assert not UsageSettings.load().statistics and kept() is None
        self.show_result()
        box.checkbox.click()
        assert UsageSettings.load().statistics
        box.checkbox.click()
        self.collector.messages.clear()
        self.restart()
        assert self.collector.messages == [] and kept() is None

    def test_what_is_sent(self):
        """The messages exactly as they are sent then, also while they are turned off."""
        self.show_result()
        self.click(TURN_OFF)
        self.show_result()
        (_, day), (_, summary) = self.shown()
        assert summary["widgets"] == ["OWCloudDataInfo"] and day["new_installation"]
        assert "turned off" in self.box.messages_dialog.label.text()

        self.box.checkbox.click()
        self.show_result()
        (title, day), (_, summary) = self.shown()
        assert "not sent yet today" in title
        text = self.box.messages_dialog.label.text
        assert self.collector.url in text() and "turned off" not in text()
        self.box.checkbox.click()  # the open window says so at once
        assert "turned off" in text()
        self.box.checkbox.click()
        self.show_result()
        (_, day), (_, summary) = self.shown()
        self.collector.status = 503
        self.restart()
        sent = sorted(self.collector.wait_for(2), key=lambda message: message["kind"])
        assert sent == [day, summary]

        self.collector.status = 204
        settle(lambda: kept()["waiting"] and kept()["last_day"] is None)
        self.open_settings()
        assert self.shown()[2:] == [("From an earlier session, not sent yet", summary)]
        self.show_result()
        self.collector.wait_for(4)
        settle(lambda: kept()["last_day"] and not kept()["waiting"])
        (title, shown), _ = self.shown()  # what was sent, not the marks of another message
        assert "already sent today" in title and shown == day
