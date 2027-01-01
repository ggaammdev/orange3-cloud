"""The assistant's panel (``gui/assistant_panel.py`` and its parts) with an assistant that only
does what a test says, and its dock in Orange's windows (``gui/assistant_dock.py``) in the real
Orange, which runs in another process with a home folder of its own.

That process runs this file: ``python tests/test_assistant_panel.py STEP``, with STEP one of
:data:`STEPS`.
"""

import os
import re
import subprocess
import sys
import traceback
from html import unescape
from pathlib import Path

import pytest
from AnyQt.QtCore import QObject, QPoint, Qt, QTimer, QUrl
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtGui import QColor, QDesktopServices, QKeySequence, QPalette
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QAction, QApplication, QLabel
from pydantic import SecretStr

from orangecontrib.cloud.client.claude import MODELS
from orangecontrib.cloud.gui import assistant_dock, assistant_panel
from orangecontrib.cloud.gui.assistant import Assistant
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_button import PanelButton
from orangecontrib.cloud.gui.assistant_canvas import CanvasContents, CanvasLink
from orangecontrib.cloud.gui.assistant_examples import (
    COMPARISONS,
    EXAMPLES,
    GRADIENT_BOOSTING,
    LOCAL_FILES,
    fitting_examples,
)
from orangecontrib.cloud.gui.assistant_panel import GIVEN_BACK, HELP_PAGE, AssistantPanel
from orangecontrib.cloud.settings import AssistantSettings

FILE = "Orange.widgets.data.owfile.OWFile"
TEST_AND_SCORE = "Orange.widgets.evaluate.owtestandscore.OWTestAndScore"
CLOUD_FILE = "orangecontrib.cloud.widgets.owcloudfile.OWCloudFile"
EMPTY = [example.text for example in EXAMPLES[:4]]
WHAT, BOOSTING, IN_THE_CLOUD = (example.text for example in EXAMPLES[4:])


class FakeAssistant(Assistant):
    """Keeps the turns, which the test ends."""

    def __init__(self):
        self.turns, self.calls = [], []

    def send(self, turn):
        self.turns.append(turn)

    def stop(self):
        self.calls.append("stop")

    def new_conversation(self):
        self.calls.append("new")


class FakeCanvas(QObject):
    """A canvas with what the test puts on it."""

    changed = Signal()
    now = CanvasContents()

    def __init__(self):
        super().__init__()
        self.undo_action = QAction("Undo", self, enabled=False)
        self.redo_action = QAction("Redo", self, enabled=False)

    def contents(self):
        return self.now

    def picture(self, widget):
        return None


@pytest.fixture
def panel():
    AssistantSettings(key_saved=True).save()  # the page for the key: test_assistant_claude.py
    panel = AssistantPanel(FakeAssistant(), FakeCanvas(), ClaudeAccount())
    panel.resize(panel.sizeHint())
    panel.show()
    yield panel
    panel.close()
    panel.deleteLater()


def shown_examples(panel):
    """The examples that show; none when the conversation does."""
    page = panel.pages.currentWidget()
    return [button.text() for button in page.buttons] if page is panel.examples else None


def press(panel, key, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.keyClick(panel.box, key, modifier)


def write_and_send(panel, text):
    QTest.keyClicks(panel.box, text)
    press(panel, Qt.Key.Key_Return)
    return panel.assistant.turns[-1]


def test_an_example_fills_the_box_and_sends_nothing(panel):
    assert shown_examples(panel) == EMPTY
    first, second = panel.examples.buttons[:2]
    first.click()
    assert panel.box.toPlainText() == EMPTY[0] and panel.send_button.isEnabled()
    second.click()
    assert panel.box.toPlainText() == EMPTY[1]
    panel.box.undo()
    assert panel.box.toPlainText() == EMPTY[0]

    panel.box.setPlainText("My own words.")
    first.click()
    second.click()
    assert panel.box.toPlainText() == f"My own words.\n\n{EMPTY[1]}"
    assert panel.assistant.turns == [] and panel.conversation.entries == []


def test_examples_fit_the_canvas(panel):
    def comparison(n_learners, *more):
        links = (CanvasLink(0, "Learner", 1, "Learner"),) * n_learners
        return CanvasContents(("Model", TEST_AND_SCORE, *more), links)

    def fitting(canvas):
        return [example.text for example in fitting_examples(canvas)]

    from_file = (CanvasLink(0, "Data", 1, "Data"),)
    assert fitting(CanvasContents((FILE,))) == [WHAT]
    assert fitting(CanvasContents((FILE, "Table"), from_file)) == [WHAT, IN_THE_CLOUD]
    assert fitting(CanvasContents((CLOUD_FILE, "Table"), from_file)) == [WHAT]
    assert fitting(comparison(1)) == [WHAT]
    assert fitting(comparison(2)) == [WHAT, BOOSTING]
    assert fitting(comparison(2, GRADIENT_BOOSTING)) == [WHAT]

    panel.canvas.now = CanvasContents((FILE,))
    panel.canvas.changed.emit()
    assert shown_examples(panel) == [WHAT]
    write_and_send(panel, "Hello").answer("Hello.")
    assert shown_examples(panel) is None
    panel.canvas.now = CanvasContents()
    panel.examples_button.click()
    assert shown_examples(panel) == EMPTY
    panel.examples.buttons[1].click()
    assert shown_examples(panel) is None and panel.box.toPlainText() == EMPTY[1]


def test_conversation(panel):
    def buttons():
        return panel.send_button.isEnabled(), panel.stop_button.isVisible()

    assert buttons() == (False, False)
    press(panel, Qt.Key.Key_Return)
    assert panel.assistant.turns == [] and panel.box.toPlainText() == ""
    QTest.keyClicks(panel.box, "one")
    assert buttons() == (True, False)
    press(panel, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    turn = write_and_send(panel, "two")
    assert turn.message == "one\ntwo" and buttons() == (False, True)
    turn.progress("Drawing 3 widgets…")
    assert panel.status.isVisible() and panel.status.text() == "Drawing 3 widgets…"
    QTest.keyClicks(panel.box, "next")
    press(panel, Qt.Key.Key_Return)  # not while an answer is on its way
    assert len(panel.assistant.turns) == 1 and buttons() == (False, True)

    html = "<b>Done</b> <img src='https://example.com/x.png'> & more"
    turn.answer(html)
    assert buttons() == (True, False) and not panel.status.isVisible()
    text = panel.conversation.toPlainText()
    assert text == f"You\none\ntwo\nClaude\n{html}"
    assert "<img" not in panel.conversation.toHtml()

    panel.box.clear()
    write_and_send(panel, "And now?").ask("Which column?")
    assert panel.conversation.toPlainText().endswith("Claude\nWhich column?")
    panel.box.setPlainText("A long message.\n" * 20)
    write_and_send(panel, "End").fail("Try again.")  # the box grows: the end stays in view
    QTest.qWait(50)
    bar = panel.conversation.verticalScrollBar()
    assert bar.value() == bar.maximum() > 0


def test_stop_and_new_conversation(panel):
    turn = write_and_send(panel, "Draw it")
    panel.stop_button.click()
    assert panel.assistant.calls == ["stop"] and panel.box.toPlainText() == "Draw it"
    assert not panel.stop_button.isVisible() and panel.focusWidget() is panel.box
    turn.answer("Too late")
    assert panel.conversation.toPlainText() == f"You\nDraw it\nStopped. {GIVEN_BACK}"

    panel.send_button.click()
    panel.box.setPlainText("Something else")
    panel.new_button.click()
    assert panel.assistant.calls == ["stop", "stop", "new"]
    assert shown_examples(panel) == EMPTY and panel.box.toPlainText() == "Something else"
    panel.assistant.turns[-1].fail("Too late")
    assert panel.conversation.entries == []


def test_errors_show_in_the_panel(panel, monkeypatch):
    def broken(*_):
        raise RuntimeError("no luck")

    write_and_send(panel, "Hello").fail("The connection was lost.")
    text = f"You\nHello\nError\nThe connection was lost.\n{GIVEN_BACK}"
    assert panel.conversation.toPlainText() == text and panel.box.toPlainText() == "Hello"

    turn = write_and_send(panel, " again")
    with monkeypatch.context() as patch:
        patch.setattr(assistant_panel, "fitting_examples", broken)
        panel.examples_button.click()
    assert "no luck" in panel.conversation.entries[-1].text and panel.is_waiting
    turn.answer("Hello.")
    assert panel.conversation.entries[-1].text == "Hello."

    monkeypatch.setattr(panel.assistant, "send", broken)
    panel.box.setPlainText("Hello")
    panel.send_button.click()
    assert "no luck" in panel.conversation.entries[-1].text
    assert panel.box.toPlainText() == "Hello" and not panel.is_waiting


def test_a_new_theme(panel):
    """The panel takes its colors, and the conversation stays."""
    write_and_send(panel, "Hello").fail("Try again.")
    text, light = panel.conversation.toPlainText(), panel.styleSheet()
    palette = QPalette(QColor("#31363b"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#232629"))
    before = QApplication.palette()
    try:
        QApplication.setPalette(palette)
        QTest.qWait(50)
        assert panel.styleSheet() != light and panel.conversation.toPlainText() == text
    finally:
        QApplication.setPalette(before)


def test_the_help_page():
    """It has the examples and the models of the panel. That the "?" opens it: see ``open_it``."""
    page = HELP_PAGE.read_text(encoding="utf-8")
    examples = re.findall(r"<tr><td>(.+?)</td><td>", page)
    assert [unescape(text) for text in examples[: len(EXAMPLES)]] == [e.text for e in EXAMPLES]
    assert all(model.name in page for model in MODELS)
    for name in re.findall(r'(?:src|href)="([^":#]+)"', page):
        assert (HELP_PAGE.parent / name).is_file(), name
    index = (HELP_PAGE.parent / "index.html").read_text(encoding="utf-8")
    assert f'href="{HELP_PAGE.name}"' in index


def test_without_an_application(monkeypatch):
    """Scripts look for the widgets too."""
    monkeypatch.setattr(assistant_dock.QApplication, "instance", lambda: None)
    monkeypatch.setattr(assistant_dock, "_installer", None)
    assistant_dock.install_assistant()
    assert assistant_dock._installer is None


# --------------------------------------------------------------------------
# In Orange's windows


def run_orange(home: Path, step: str) -> None:
    """Start Orange with its settings in ``home``, and take ``step`` there."""
    settings = home / ".config" / "biolab.si" / "Orange.ini"
    if not settings.exists():
        settings.parent.mkdir(parents=True)
        # Without these, Orange asks its own server for news.
        settings.write_text(
            "[startup]\ncheck-updates=false\n[notifications]\ncheck-notifications=false\n"
        )
    env = dict(
        os.environ,
        HOME=str(home),
        CFFIXED_USER_HOME=str(home),
        XDG_CONFIG_HOME=str(home / ".config"),
        XDG_DATA_HOME=str(home / "data"),
        XDG_CACHE_HOME=str(home / "cache"),
        QT_QPA_PLATFORM="offscreen",
    )
    process = subprocess.run(
        [sys.executable, __file__, step],
        env=env,
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert process.returncode == 0, f"{process.stdout}\n{process.stderr}"
    assert f"{step}: done" in process.stdout, f"{process.stdout}\n{process.stderr}"


def test_the_panel_in_two_windows_and_after_a_restart(tmp_path):
    AssistantSettings(key_saved=True).save()
    for step in ("open", "still open", "still closed"):
        run_orange(tmp_path, step)


def test_an_error_leaves_orange_and_the_cloud_widgets_working(tmp_path):
    run_orange(tmp_path, "broken panel")
    run_orange(tmp_path, "no panel")


# --------------------------------------------------------------------------
# The other process: Orange


def dock_of(window):
    return window.findChild(assistant_dock.AssistantDock)


def choose_in_view_menu(window) -> None:
    (action,) = [a for a in window.view_menu.actions() if a.text() == "Assistant"]
    action.trigger()
    QTest.qWait(50)


def add(window, name: str):
    """Add the widget to the canvas, as a click in the toolbox does; returns its node."""
    document = window.current_document()
    document.createNewNode(document.registry().widget(name))
    QTest.qWait(50)
    return document.scheme().nodes[-1]


def button_of(window):
    """The one button that shows or hides the panel, and where it is in the window."""
    (button,) = [b for b in window.findChildren(PanelButton) if b.isVisible()]
    return button, button.mapTo(window, QPoint(0, 0))


def use_button(window) -> None:
    """It hides the panel and shows it again, and stays in its place."""
    from fake_claude import wait_until

    dock, view = dock_of(window), window.current_document().view()
    button, place = button_of(window)
    assert dock.isAncestorOf(button)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert not dock.isVisible() and QApplication.focusWidget() is view
    button, _ = button_of(window)
    assert view.isAncestorOf(button)
    wait_until(lambda: QTest.qWait(10) or button_of(window)[1] == place, 5)  # Qt moves the docks
    window.resize(window.width() + 100, window.height())
    wait_until(lambda: QTest.qWait(10) or button_of(window)[1] == place + QPoint(100, 0), 5)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert dock.isVisible() and QApplication.focusWidget() is dock.panel.box
    assert button_of(window)[0] is not button


class Browser(QObject):
    """Keeps the addresses that it should open."""

    def __init__(self):
        super().__init__()
        self.opened = []

    @Slot(QUrl)
    def open(self, url):
        self.opened.append(url)


def quit_orange(window) -> None:
    window.current_document().setModified(False)  # as if saved
    window.quit_action.trigger()


def open_it(window) -> None:
    """In the first window, then in a second one. Each has its own panel."""
    from orangecanvas.scheme import Scheme

    from orangecontrib.cloud.gui.quit_question import canvas_windows

    dock = dock_of(window)
    assert not dock.isVisible()  # until the user opens it
    choose_in_view_menu(window)
    assert dock.isVisible() and QApplication.focusWidget() is dock.panel.box
    assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
    use_button(window)
    browser = Browser()
    QDesktopServices.setUrlHandler("file", browser, "open")
    dock.panel.help_button.click()
    assert [Path(url.toLocalFile()) for url in browser.opened] == [HELP_PAGE]

    assistant_dock.install_assistant()  # again: still one panel in each window
    window.new_action.trigger()
    (second,) = [w for w in canvas_windows() if w.isVisible() and w is not window]
    assert len(second.findChildren(assistant_dock.AssistantDock)) == 1
    other = dock_of(second)
    assert other.isVisible()  # as the window it comes from
    choose_in_view_menu(second)
    assert dock.isVisible() and not other.isVisible()

    registry = window.current_document().registry()
    assert all(registry.has_widget(n) for n in (GRADIENT_BOOSTING, *COMPARISONS, *LOCAL_FILES))
    pictures = [dock.panel.canvas.picture(example.widget) for example in EXAMPLES]
    assert all(p.color.isValid() and not p.icon.isNull() for p in pictures)
    node, table = add(window, FILE), add(window, "Orange.widgets.data.owtable.OWTable")
    window.current_document().scheme().new_link(node, "Data", table, "Data")
    QTest.qWait(50)
    assert shown_examples(dock.panel) == [WHAT, IN_THE_CLOUD]
    assert shown_examples(other.panel) == EMPTY
    window.current_document().selectAll()
    dock.panel.conversation.setFocus()
    dock.panel.box.setFocus()
    press(dock.panel, Qt.Key.Key_Backspace, Qt.KeyboardModifier.ControlModifier)
    assert len(window.current_document().scheme().nodes) == 2  # the key isn't for the canvas

    window.set_scheme(Scheme())  # as when a file is opened
    QTest.qWait(50)
    assert shown_examples(dock.panel) == EMPTY

    dock.panel.assistant = FakeAssistant()
    turn = write_and_send(dock.panel, "Hello")
    second.close()
    assert dock.panel.is_waiting
    quit_orange(window)
    assert turn.over and dock.panel.assistant.calls == ["stop"]


def still_open(window) -> None:
    """Then draw a workflow, and quit while Claude is answering."""
    from fake_claude import FakeClaude, draws, is_silent, wait_until

    from orangecontrib.cloud.client import claude
    from orangecontrib.cloud.client.session import CloudSession, SessionState

    panel, document = dock_of(window).panel, window.current_document()
    assert panel.isVisible() and dock_of(window).isAncestorOf(button_of(window)[0])
    assert "anthropic" not in sys.modules  # it would hold up Orange's start
    cloud = draws("file: Cloud File, table: Cloud Data Table", "file.Data > table.Data")
    with FakeClaude(cloud, is_silent) as api:
        claude.API_URL = api.url
        panel.account.claude = claude.Claude(SecretStr("made-up"))
        panel.setFocus()
        QTest.keyClicks(panel.box, "Show me my table.")
        press(panel, Qt.Key.Key_Return)
        wait_until(lambda: QTest.qWait(10) or not panel.is_waiting, 60)
        assert panel.conversation.entries[-1].text.startswith("2 widgets added")
        scheme = document.scheme()
        made = [type(scheme.widget_for_node(node)).__name__ for node in scheme.nodes]
        assert made == ["OWCloudFile", "OWCloudDataTable"] and len(scheme.links) == 1
        assert [w for w in QApplication.topLevelWidgets() if w.isVisible()] == [window]
        assert CloudSession.instance().state is SessionState.DISCONNECTED
        assert QApplication.focusWidget() is panel.box  # where Undo takes it back too
        QTest.keySequence(panel.box, QKeySequence(QKeySequence.StandardKey.Undo))
        assert scheme.nodes == []
        QTest.keySequence(panel.box, QKeySequence(QKeySequence.StandardKey.Redo))
        assert len(scheme.nodes) == 2 and len(scheme.links) == 1
        assert (
            panel.undo_button.isVisible() and "Assistant's workflow" in panel.undo_button.toolTip()
        )
        QTest.mouseClick(panel.undo_button, Qt.MouseButton.LeftButton)
        assert scheme.nodes == [] and not panel.undo_button.isEnabled()
        QTest.mouseClick(panel.redo_button, Qt.MouseButton.LeftButton)
        assert len(scheme.nodes) == 2 and len(scheme.links) == 1

        panel.box.setPlainText("Hello")
        panel.send_button.click()
        wait_until(lambda: QTest.qWait(10) or api.is_holding.is_set(), 20)
        choose_in_view_menu(window)
        assert panel.is_waiting
        quit_orange(window)
        assert api.was_left.wait(5)


def still_closed(window) -> None:
    assert not dock_of(window).isVisible() and button_of(window)
    quit_orange(window)


def with_broken_panel(window) -> None:
    QTest.mouseClick(button_of(window)[0], Qt.MouseButton.LeftButton)
    dock = dock_of(window)
    assert dock.isVisible() and dock.panel is None
    assert "no luck" in dock.findChild(QLabel).text()
    use_cloud_widget(window)


def without_panel(window) -> None:
    assert dock_of(window) is None
    use_cloud_widget(window)


def use_cloud_widget(window) -> None:
    node = add(window, "orangecontrib.cloud.widgets.owclouddatainfo.OWCloudDataInfo")
    widget = window.current_document().scheme().widget_for_node(node)
    assert type(widget).__name__ == "OWCloudDataInfo"
    quit_orange(window)


#: What the other process does once Orange's window is open.
STEPS = {
    "open": open_it,
    "still open": still_open,
    "still closed": still_closed,
    "broken panel": with_broken_panel,
    "no panel": without_panel,
}


def orange(step: str) -> None:
    """Start Orange as its users do, and take the step."""
    from Orange.canvas.__main__ import OMain

    def broken(*_):
        raise RuntimeError("no luck")

    if step == "broken panel":
        assistant_dock.make_assistant = broken
    if step == "no panel":
        assistant_dock.install_assistant = broken

    def take_step(window) -> None:
        try:
            STEPS[step](window)
            print(f"{step}: done", file=sys.__stdout__, flush=True)
        except BaseException:  # noqa: BLE001 - shown by the test; Orange would only log it
            traceback.print_exc(file=sys.__stderr__)
            os._exit(1)

    class TestedOrange(OMain):
        def setup_main_window(self):
            window = super().setup_main_window()
            QTimer.singleShot(200, lambda: take_step(window))
            return window

    TestedOrange().run([sys.argv[0], "--no-welcome", "--no-splash"])


if __name__ == "__main__":
    orange(sys.argv[1])
