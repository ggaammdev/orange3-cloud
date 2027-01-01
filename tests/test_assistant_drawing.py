"""The assistant draws and changes workflows on Orange's real canvas, with a fake Claude: what
Claude gets (``gui/assistant_instructions.py``), what its workflow changes and what is wrong
with it (``gui/assistant_plan.py``), and how it is drawn (``gui/assistant_drawing.py``).

The canvas has a plain ``Scheme``, which never makes the widgets themselves. What Orange does
with them is in the real Orange in ``test_assistant_panel.py``.
"""

import gc
import weakref

import fake_claude
import pytest
from AnyQt.QtCore import QSettings
from AnyQt.QtTest import QTest
from AnyQt.QtWidgets import QAction
from fake_claude import answers, draws
from Orange.canvas.config import Config
from orangecanvas.document.schemeedit import SchemeEditWidget
from orangecanvas.registry import CategoryDescription, WidgetDescription
from orangecanvas.registry.qt import QtRegistryHandler, QtWidgetRegistry
from orangecanvas.scheme import Scheme, SchemeLink, SchemeTextAnnotation

from orangecontrib.cloud.gui import assistant_claude, assistant_layout, assistant_widgets
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_canvas import Canvas
from orangecontrib.cloud.gui.assistant_claude import AS_IT_WAS, ClaudeAssistant
from orangecontrib.cloud.gui.assistant_drawing import _room_of
from orangecontrib.cloud.gui.assistant_layout import Box, arrange
from orangecontrib.cloud.gui.assistant_panel import AssistantPanel
from orangecontrib.cloud.gui.assistant_plan import OTHER
from orangecontrib.cloud.gui.assistant_widgets import offered_widgets
from orangecontrib.cloud.settings import AssistantSettings

#: Stands for a widget of another add-on that has the name of one of Orange's own.
OTHER_TREE = "Orange.base.TreeModel"
FILE, TABLE = "Orange.widgets.data.owfile.OWFile", "Orange.widgets.data.owtable.OWTable"


@pytest.fixture(scope="module")
def registry():
    registry = QtWidgetRegistry()
    orange = Config()
    orange.widget_discovery(QtRegistryHandler(registry=registry)).run(orange.widgets_entry_points())
    registry.register_category(CategoryDescription("Some Add-on"))
    registry.register_widget(
        WidgetDescription("Tree", OTHER_TREE, category="Some Add-on", qualified_name=OTHER_TREE)
    )
    return registry


@pytest.fixture
def panel(registry, claude_api, password_store):
    """The assistant's panel next to a canvas."""
    AssistantSettings(key_saved=True).save()
    password_store.entries["orange3-cloud", "Anthropic API key"] = "sk-ant-api03-made-up"
    document = SchemeEditWidget()
    document.setRegistry(registry)
    document.setScheme(Scheme())
    document.resize(700, 500)
    document.show()
    canvas, account = Canvas(document), ClaudeAccount()
    panel = AssistantPanel(ClaudeAssistant(account, canvas), canvas, account)
    panel.show()
    yield panel
    panel.stop()
    for widget in (panel, document):
        widget.close()
        widget.deleteLater()


def wait_for(condition):
    fake_claude.wait_until(lambda: QTest.qWait(5) or condition(), 20)


def ask(panel, claude_api, text, *answers):
    """Send ``text``, and wait until the turn is over or the user has to decide. Returns the
    texts that are new in the conversation, without the user's."""
    before = len(panel.conversation.entries)
    claude_api.answers += answers
    panel.box.setPlainText(text)
    panel.send_button.click()
    wait_for(lambda: not panel.is_waiting or panel.choice.isVisible())
    return [entry.text for entry in panel.conversation.entries[before + 1 :]]


def drawn(panel):
    """Everything on the canvas that undo has to give back."""
    scheme = panel.canvas.document.scheme()
    nodes = scheme.nodes
    return (
        [(node.description.name, node.title, node.position) for node in nodes],
        {
            (
                nodes.index(link.source_node),
                link.source_channel.name,
                nodes.index(link.sink_node),
                link.sink_channel.name,
                link.enabled,
            )
            for link in scheme.links
        },
    )


def names(panel):
    return [name for name, _, _ in drawn(panel)[0]]


def sent(claude_api, number=-1):
    """The last message of a request."""
    return claude_api.requests[number][1]["messages"][-1]["content"]


FIRST = ("file: File, km: k-Means, plot: Scatter Plot", "file.Data > km.Data, km.Data > plot.Data")


def test_what_claude_gets(registry, monkeypatch, tmp_path):
    settings = QSettings(str(tmp_path / "Orange.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(assistant_widgets, "QSettings", lambda: settings)
    widgets = offered_widgets(registry)
    assert widgets["Tree"].qualified_name == "Orange.widgets.model.owtree.OWTreeLearner"
    assert widgets["Tree (Some Add-on)"].qualified_name == OTHER_TREE
    assert widgets["Data Table"].qualified_name == TABLE  # not the obsolete one
    text = assistant_claude.instructions(widgets)
    assert "\nFile: Read data from an input file" in text and "{" not in text
    assert "Test Data, Learner*, Preprocessor | " in text
    form = assistant_claude.answer_form(widgets)
    names = form["properties"]["widgets"]["items"]["properties"]["widget"]["enum"]
    assert names == [*widgets, OTHER] and len(set(names)) == len(names) > 170

    # The user hid the section in Orange's settings.
    settings.setValue("mainwindow/categories/Some Add-on/visible", False)
    assert "Tree (Some Add-on)" not in offered_widgets(registry)


def test_draw_change_and_undo(panel, claude_api):
    document = panel.canvas.document
    assert ask(panel, claude_api, "Cluster my customers.", draws(*FIRST)) == [
        "Here it is.",
        "3 widgets added. Undo takes it back.",
    ]
    assert sent(claude_api) == "The canvas is empty.\n\nCluster my customers."
    assert names(panel) == ["File", "k-Means", "Scatter Plot"]
    assert document.undoStack().count() == 1

    # What the user does by hand: Claude gets it, but not the titles and texts.
    file, clusters, plot = document.scheme().nodes
    file.title = "Private words"
    document.addAnnotation(SchemeTextAnnotation((0, 300, 200, 50), "Private words"))
    document.removeNode(plot)
    table = document.createNewNode(document.registry().widget(TABLE), position=(400, 300))
    document.addLink(SchemeLink(clusters, "Data", table, "Data"))
    before = drawn(panel)
    answer = draws(
        "file: File, columns: Select Columns, km: k-Means, data_table: Data Table, b: Box Plot",
        "file.Data > columns.Data, columns.Data > km.Data, km.Data > data_table.Data, "
        "km.Data > b.Data",
    )
    texts = ask(panel, claude_api, "Choose the columns first.", answer)
    assert texts == ["Here it is.", "2 widgets added. Undo takes it back."]
    assert sent(claude_api) == (
        "On the canvas now, as id: widget\n"
        "- file: File\n- km: k-Means\n- data_table: Data Table\n"
        "Connections\n- file.Data > km.Data\n- km.Data > data_table.Data\n\n"
        "Choose the columns first."
    )
    after = drawn(panel)
    assert after[0][:3] == before[0] and after[1] == {
        (0, "Data", 3, "Data", True),
        (3, "Data", 1, "Data", True),
        (1, "Data", 2, "Data", True),
        (1, "Data", 4, "Data", True),
    }
    document.undoStack().undo()
    assert drawn(panel) == before and document.scheme().nodes[0] is file
    document.undoStack().redo()
    assert drawn(panel) == after

    answer = draws("file: File", removed=["columns", "km", "data_table", "b"], reply="Gone.")
    assert ask(panel, claude_api, "Start again.", answer)[1].startswith("4 widgets removed.")
    assert names(panel) == ["File"]
    assert ask(panel, claude_api, "What is 1 + 2?", answers("3")) == ["3"]
    assert names(panel) == ["File"]


def test_the_undo_and_redo_buttons(panel, claude_api):
    document, button, redo = panel.canvas.document, panel.undo_button, panel.redo_button
    assert button.isVisible() and not button.isEnabled() and not redo.isEnabled()
    assert not panel.new_button.isVisible()

    ask(panel, claude_api, "Cluster my customers.", draws(*FIRST))
    first = drawn(panel)
    document.createNewNode(document.registry().widget(TABLE), position=(0, 400))
    by_hand = drawn(panel)
    ask(
        panel, claude_api, "Start again.", draws("file: File", removed=["km", "plot", "data_table"])
    )
    assert names(panel) == ["File"] and "Assistant's workflow" in button.toolTip()
    last = drawn(panel)
    assert not redo.isEnabled()
    for before in (by_hand, first):  # its own change, and then the user's
        button.click()
        assert drawn(panel) == before and button.isEnabled()
    button.click()
    assert names(panel) == [] and not button.isEnabled()
    assert "Assistant's workflow" in redo.toolTip()
    for after in (first, by_hand, last):
        redo.click()
        assert drawn(panel) == after
    assert not redo.isEnabled()

    panel.new_button.click()  # forgets the messages, not what is on the canvas
    button.click()
    assert button.isVisible() and drawn(panel) == by_hand
    redo.click()

    # While the user places a text on the canvas, Orange turns its own Undo and Redo off.
    button.click()
    assert button.isEnabled() and redo.isEnabled()
    document.findChild(QAction, "new-text-action").trigger()
    assert not button.isEnabled() and not redo.isEnabled()


def test_what_claude_leaves_out_by_accident_stays(panel, claude_api):
    """A widget that isn't in its list, and a link that the user turned off."""
    ask(panel, claude_api, "Cluster my customers.", draws(*FIRST))
    document = panel.canvas.document
    old = next(w for w in document.registry().widgets() if w.category == "Orange Obsolete")
    node = document.createNewNode(old)
    file, _, plot = document.scheme().nodes[:3]
    document.addLink(SchemeLink(file, "Data", node, node.input_channels()[0].name))
    next(k for k in document.scheme().links if k.sink_node is plot).set_enabled(False)
    widgets, links = drawn(panel)
    answer = draws(FIRST[0] + ", b: Box Plot", "file.Data > km.Data, km.Data > b.Data")
    ask(panel, claude_api, "Add a box plot.", answer)
    assert f": {OTHER}, called {old.name}\n" in sent(claude_api)
    assert "- km.Data > plot.Data (turned off by the person)\n" in sent(claude_api)
    now = drawn(panel)
    assert now[0][:-1] == widgets and now[1] == links | {(1, "Data", 4, "Data", True)}


def test_a_mistake_goes_back_once(panel, claude_api):
    wrong = draws(FIRST[0], "file.Data > km.Data, km.Data > plot.Features")
    ask(panel, claude_api, "Cluster them.", wrong, draws(*FIRST))
    assert "What fits: Data to Data" in sent(claude_api) and len(names(panel)) == 3
    before = drawn(panel)
    into_one = draws("f2: File, km: k-Means", "f2.Data > km.Data, file.Data > km.Data", ["plot"])
    in_the_cloud = draws(
        "file: File, km: k-Means, plot: Scatter Plot, cloud: Cloud File, b: Box Plot",
        "file.Data > km.Data, km.Data > plot.Data, cloud.Data > b.Data",
    )
    (text,) = ask(panel, claude_api, "And now?", into_one, in_the_cloud)
    assert "A connection names file" in sent(claude_api)
    assert text.startswith(assistant_claude.WRONG)
    assert "Box Plot can't read the cloud data from Cloud File" in text
    assert drawn(panel) == before and panel.box.toPlainText() == "And now?"
    ask(panel, claude_api, "Once more.", draws(*FIRST))
    messages = claude_api.requests[-1][1]["messages"]
    assert not any("And now?" in str(message["content"]) for message in messages)
    assert panel.conversation.entries[-1].text == AS_IT_WAS


def test_groups_of_columns_are_on_this_computer(panel, claude_api):
    """Between columns, Cloud Hierarchical Clustering sends a local table, else a cloud table."""
    widgets = "f: Cloud File, d: Cloud Distances, h: Cloud Hierarchical Clustering, "
    links = "f.Data > d.Data, d.Distances > h.Distances, h.Data > t.Data"
    for table in ("Data Table", "Cloud Data Table"):
        workflow = draws(f"{widgets}t: {table}", links)
        texts = ask(panel, claude_api, "Which columns are alike?", workflow)
        assert texts[1].startswith("4 widgets added")
        panel.new_button.click()
        panel.canvas.document.setScheme(Scheme())


def test_the_other_thread_holds_nothing_of_qt(panel, claude_api):
    """It would delete it, if it were the last one to hold it."""
    panel.box.setPlainText("Hi")
    claude_api.answers.append(fake_claude.is_silent)
    panel.send_button.click()
    wait_for(claude_api.is_holding.is_set)
    turn = weakref.ref(panel._turn)
    request = panel.assistant._request
    panel.stop_button.click()
    gc.collect()
    assert turn() is None and request.cancelled()


def test_the_question_before_removing(panel, claude_api):
    ask(panel, claude_api, "Cluster them.", draws(*FIRST))
    before = drawn(panel)
    panel.canvas.document.scheme().nodes[2].title = "My plot"
    before = drawn(panel)
    shorter = draws("file: File, km: k-Means", "file.Data > km.Data", ["plot?"])
    assert ask(panel, claude_api, "Make it better.", shorter) == []
    assert "My plot" in panel.choice.label.text() and panel.focusWidget() is panel.choice.no_button
    assert drawn(panel) == before and panel.stop_button.isVisible()
    panel.choice.no_button.click()
    assert drawn(panel) == before and not panel.is_waiting and not panel.choice.isVisible()
    assert AS_IT_WAS in panel.conversation.entries[-1].text

    unnamed = draws("file: File, km: k-Means", "file.Data > km.Data")
    ask(panel, claude_api, "Better!", unnamed)
    panel.stop_button.click()
    assert drawn(panel) == before and not panel.choice.isVisible()
    ask(panel, claude_api, "Better!", unnamed)
    panel.choice.yes_button.click()
    assert names(panel) == ["File", "k-Means"]
    panel.canvas.document.undoStack().undo()
    assert drawn(panel) == before


def test_the_canvas_changes_while_claude_thinks(panel, claude_api, monkeypatch):
    document = panel.canvas.document
    ask(panel, claude_api, "Cluster them.", draws(*FIRST))
    widgets, links = FIRST[0] + ", b: Box Plot", FIRST[1] + ", km.Data > b.Data"

    def ask_and_meanwhile(do, more):
        """The user does something after Claude got the message."""
        look = panel.canvas.is_in_use
        monkeypatch.setattr(panel.canvas, "is_in_use", lambda: do() or look())
        texts = ask(panel, claude_api, "A box plot, please.", more)
        monkeypatch.setattr(panel.canvas, "is_in_use", look)
        return texts

    def add_table():
        table = document.createNewNode(document.registry().widget(TABLE), position=(0, 400))
        document.addLink(SchemeLink(document.scheme().nodes[0], "Data", table, "Data"))

    ask_and_meanwhile(add_table, draws(widgets, links))
    assert names(panel) == ["File", "k-Means", "Scatter Plot", "Data Table", "Box Plot"]
    document.undoStack().undo()
    before = drawn(panel)
    assert before[0][3][0] == "Data Table"  # one step back: the user's own widget stays

    more = draws(f"{widgets}, data_table: Data Table", f"{links}, file.Data > data_table.Data")
    (text,) = ask_and_meanwhile(lambda: document.removeNode(document.scheme().nodes[1]), more)
    assert text.startswith(assistant_claude.DOESNT_FIT)
    assert names(panel) == ["File", "Scatter Plot", "Data Table"]

    # Undo brings back a widget whose id Claude uses again: two would have the same one.
    ask(panel, claude_api, "No plot.", draws("file: File", removed=["plot", "data_table"]))
    again = draws("file: File, plot: Scatter Plot", "file.Data > plot.Data")
    undone = iter([document.undoStack().undo])
    (text,) = ask_and_meanwhile(lambda: next(undone, lambda: None)(), again)
    assert text.startswith(assistant_claude.DOESNT_FIT)
    assert names(panel) == ["File", "Scatter Plot", "Data Table"]
    (text,) = ask_and_meanwhile(lambda: document.setScheme(Scheme()), draws("f: File"))
    assert "Another workflow is open" in text and names(panel) == []


def test_a_failure_in_the_middle(panel, claude_api, monkeypatch):
    document = panel.canvas.document
    ask(panel, claude_api, "Cluster them.", draws(*FIRST))
    before = drawn(panel)

    def broken(_):
        raise RuntimeError("no luck")

    answer = draws("km: k-Means, b: Box Plot", "km.Data > b.Data", ["file", "plot"])
    with monkeypatch.context() as patch:
        patch.setattr(document, "addLink", broken)
        (text,) = ask(panel, claude_api, "Only a box plot.", answer)
    assert text.startswith(assistant_claude.NOT_DRAWN) and "no luck" in text
    assert drawn(panel) == before
    assert document.undoStack().count() == 1 and not document.undoStack().canRedo()
    ask(panel, claude_api, "Only a box plot.", answer)
    assert names(panel) == ["k-Means", "Box Plot"]


def test_a_long_workflow_is_in_view(panel, claude_api):
    """The view scrolls to all new widgets, also when it needn't zoom."""
    document = panel.canvas.document
    document.view().setZoomLevel(68)
    names = ["File", "Impute", "Select Columns", "Select Rows", "Group by", "Rank", "Data Table"]
    widgets = ", ".join(f"w{number}: {name}" for number, name in enumerate(names))
    links = ", ".join(f"w{n}.Data > w{n + 1}.Data" for n in range(len(names) - 1))
    links = links.replace("w3.Data >", "w3.Matching Data >").replace(
        "w5.Data >", "w5.Reduced Data >"
    )
    ask(panel, claude_api, "Count my rows", draws(widgets, links))
    view, scene = document.view(), document.scene()
    seen = view.mapToScene(view.viewport().rect()).boundingRect()
    rooms = [_room_of(scene, node) for node in document.scheme().nodes]
    assert len(rooms) == len(names) and all(seen.contains(room) for room in rooms)


def test_places():
    """From left to right, nothing on top of another, and what isn't linked goes below."""
    links = [("file", "rows"), ("rows", "test"), ("lr", "test"), ("rf", "test"), ("rows", "plot")]
    places = arrange(["file", "rows", "test", "lr", "rf", "plot"], links, {}, {})
    assert all(places[b][0] - places[a][0] >= 100 for a, b in links)
    assert all(type(value) is float for place in places.values() for value in place)  # is saved
    boxes = {key: Box(x - 50, y - 36, x + 50, y + 60) for key, (x, y) in places.items()}
    more = arrange(["box", "other"], [*links, ("rows", "box")], places, boxes)
    everything = list({**places, **more}.values())
    assert len({(round(x / 100), round(y / 60)) for x, y in everything}) == len(everything)
    for i, (x, y) in enumerate(everything):
        assert not any(abs(x - u) < 100 and abs(y - v) < 96 for u, v in everything[:i])
    assert more["other"][1] > max(y for _, y in places.values())


def test_a_large_canvas_is_quick():
    """What is there already never moves, so it hardly counts."""
    places = {n: (120.0 + 150 * (n % 12), 100.0 + 120 * (n // 12)) for n in range(120)}
    boxes = {n: Box(x - 58, y - 36, x + 58, y + 68) for n, (x, y) in places.items()}
    links = [(n, n + 1) for n in range(119)]
    board = assistant_layout._Board(["a", "b"], [*links, (60, "a"), ("a", "b")], places, boxes)
    assert [part.tolist() for part in board.movable] == [[0], [1], [0, 1]]
