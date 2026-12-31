"""The assistant's panel with Claude: the page for the API key (``gui/assistant_setup.py``), what
Orange's windows share (``gui/assistant_account.py``) and the conversation
(``gui/assistant_claude.py``), with a fake API and a fake password store."""

import os
from pathlib import Path

import fake_claude
import pytest
from AnyQt.QtCore import Qt
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QLabel
from fake_claude import answers, fails, says
from orangecanvas.document.schemeedit import SchemeEditWidget
from orangecanvas.registry.qt import QtWidgetRegistry
from orangecanvas.scheme import Scheme
from test_assistant_panel import EMPTY, shown_examples

from orangecontrib.cloud.client.claude import OPUS, SONNET
from orangecontrib.cloud.gui import assistant_account
from orangecontrib.cloud.gui.assistant_account import (
    NOT_SAVED,
    REMOVED,
    SAVED,
    TEMPORARY,
    WORKS,
    ClaudeAccount,
)
from orangecontrib.cloud.gui.assistant_canvas import Canvas
from orangecontrib.cloud.gui.assistant_claude import ClaudeAssistant
from orangecontrib.cloud.gui.assistant_panel import GIVEN_BACK, AssistantPanel
from orangecontrib.cloud.gui.assistant_setup import WHAT_IS_SENT
from orangecontrib.cloud.settings import AssistantSettings

KEY = "sk-ant-api03-a-made-up-key-that-is-easy-to-find"


@pytest.fixture
def make_panel(claude_api, password_store):
    """Makes panels, each as in a window of its own."""
    panels = []

    def make(account):
        document = SchemeEditWidget()
        document.setRegistry(QtWidgetRegistry())
        document.setScheme(Scheme())
        canvas = Canvas(document)
        panel = AssistantPanel(ClaudeAssistant(account, canvas), canvas, account)
        panel.resize(panel.sizeHint())
        panel.show()
        panels.append(panel)
        return panel

    yield make
    for panel in panels:
        panel.stop()
        panel.close()
        panel.deleteLater()


def wait_for(condition):
    fake_claude.wait_until(lambda: QTest.qWait(5) or condition(), 20)


def enter_key(panel, key):
    panel.setup.field.setText(key)
    QTest.keyClick(panel.setup.field, Qt.Key.Key_Return)
    wait_for(lambda: not panel.account.is_busy)


def ask(panel, text):
    """Send a message, wait for what comes back, and return it."""
    panel.box.setPlainText(text)
    panel.send_button.click()
    wait_for(lambda: not panel.is_waiting)
    return panel.conversation.entries[-1].text


def test_first_use(make_panel, claude_api, password_store):
    account = ClaudeAccount()
    panel, other = make_panel(account), make_panel(account)
    for each in (panel, other):
        assert each.pages.currentWidget() is each.setup and each.focusProxy() is each.setup.field
        assert not each.box.isVisible() and not each.done_button.isVisible()
    panel.setup.field.setFocus()
    enter_key(panel, "sk-ant-admin01-x")
    assert "Admin" in panel.setup.message.text() and claude_api.requests == []

    claude_api.answers.append(fails(401, "authentication_error"))
    enter_key(panel, "sk-ant-wrong")
    assert NOT_SAVED in panel.setup.message.text() and not account.has_key
    assert password_store.entries == {} and panel.setup.field.text() == "sk-ant-wrong"

    claude_api.answers.append(fake_claude.model)
    enter_key(panel, f" {KEY}\n")
    assert panel.setup.message.text() == f"{WORKS}\n{SAVED}" and panel.setup.field.text() == ""
    assert list(password_store.entries.values()) == [KEY]
    assert shown_examples(other) == EMPTY  # nothing is left to do there
    assert panel.focusWidget() is panel.done_button
    panel.done_button.click()
    assert shown_examples(panel) == EMPTY and panel.focusWidget() is panel.box
    page = panel.examples.widget()
    assert any(WHAT_IS_SENT in label.text() for label in page.findChildren(QLabel))


def test_the_settings_are_shared_and_kept(make_panel, claude_api, password_store):
    account = ClaudeAccount()
    panel, other = make_panel(account), make_panel(account)
    claude_api.answers += [fake_claude.model, answers("Hello.")]
    enter_key(panel, KEY)
    panel.settings_button.click()
    other.settings_button.click()
    assert panel.setup.models.checkedId() == 0
    panel.setup.models.button(1).click()
    assert other.setup.models.checkedId() == 1 and account.model is OPUS
    panel.done_button.click()
    assert ask(panel, "Hi") == "Hello."
    assert [body and body["model"] for _, body in claude_api.requests] == [None, OPUS.id]
    settings = Path(os.environ["ORANGE3_CLOUD_SETTINGS_FILE"]).read_text()
    assert "opus" in settings and KEY not in settings

    later = ClaudeAccount()  # after a restart
    assert later.has_key and later.model is OPUS and later.message == SAVED
    other.setup.remove_button.click()
    wait_for(lambda: not account.is_busy)
    assert password_store.entries == {} and not ClaudeAccount().has_key
    assert ClaudeAccount().model is OPUS
    for each in (panel, other):
        assert each.pages.currentWidget() is each.setup
        assert each.setup.message.text() == REMOVED and not each.done_button.isVisible()


def test_without_a_password_store(make_panel, claude_api, password_store):
    password_store.problem = OSError("locked")
    panel = make_panel(ClaudeAccount())
    claude_api.answers += [fake_claude.model, answers("Hello.")]
    enter_key(panel, KEY)
    text = panel.setup.message.text()
    assert "locked" in text and text.endswith(TEMPORARY)
    panel.done_button.click()
    assert ask(panel, "Hi") == "Hello."
    assert not ClaudeAccount().has_key  # after a restart


def test_conversation(make_panel, claude_api, password_store):
    AssistantSettings(key_saved=True).save()
    password_store.entries["orange3-cloud", "Anthropic API key"] = KEY
    panel = make_panel(ClaudeAccount())
    claude_api.answers += [answers("One."), fails(500, "api_error")]
    assert ask(panel, "First") == "One."
    assert "Anthropic's side" in ask(panel, "Second") and panel.box.toPlainText() == "Second"
    claude_api.answers += [fake_claude.is_silent, answers("Three."), says({})]
    panel.send_button.click()
    wait_for(claude_api.is_holding.is_set)
    panel.stop_button.click()
    assert panel.conversation.entries[-1].text == f"Stopped. {GIVEN_BACK}"
    assert claude_api.was_left.wait(2)
    assert ask(panel, "Third") == "Three."
    sent = claude_api.requests[-1][1]["messages"]
    texts = [m["content"].split("\n")[-1] for m in sent if m["role"] == "user"]
    assert texts == ["First", "Third"]
    assert "went wrong" in ask(panel, "Fourth")  # an answer that the assistant can't use

    panel.new_button.click()
    claude_api.answers.append(answers("New."))
    assert ask(panel, "Again") == "New." and len(claude_api.requests[-1][1]["messages"]) == 1


def test_the_key_is_gone(make_panel, claude_api):
    AssistantSettings(key_saved=True).save()
    panel = make_panel(ClaudeAccount())
    ask(panel, "Hi")
    assert panel.pages.currentWidget() is panel.setup and claude_api.requests == []
    assert "Enter it again" in panel.setup.message.text() and not ClaudeAccount().has_key
    assert panel.box.toPlainText() == "Hi"


def test_one_account_for_all_windows():
    account = assistant_account.claude_account()
    assert assistant_account.claude_account() is account and account.model is SONNET
