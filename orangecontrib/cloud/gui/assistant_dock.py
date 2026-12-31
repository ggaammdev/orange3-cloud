"""Puts the assistant's panel into Orange's windows: a dock on the right side of each canvas
window, closed until the user opens it with the button in the corner of the canvas or with
"Assistant" in Orange's View menu.

Orange has no place for an add-on's panels, but it announces its windows: the
``WindowListManager``, which keeps the Window menu, emits ``windowAdded`` while a window is
made. The panel is added then, before Orange restores the window's docks as the user left
them, so Orange itself remembers whether the panel was open and how wide it was, as for its
own docks. :func:`install_assistant` is called when Orange looks for the add-on's widgets
(``widget_discovery`` in ``widgets/sections.py``), which is before it makes its first window.

Nothing here may stop Orange. If the panel can't be made, its dock says why; if there is no
place for the dock, Orange's log does.
"""

from __future__ import annotations

import logging

from AnyQt.QtCore import QObject, Qt
from AnyQt.QtCore import pyqtSlot as Slot
from AnyQt.QtWidgets import (
    QAction,
    QApplication,
    QDockWidget,
    QLabel,
    QMainWindow,
    QMenu,
    QWidget,
)
from AnyQt.sip import isdeleted
from orangecanvas.gui.windowlistmanager import WindowListManager

from orangecontrib.cloud.gui.assistant import Assistant
from orangecontrib.cloud.gui.assistant_account import claude_account
from orangecontrib.cloud.gui.assistant_button import CornerButton, TitleBar
from orangecontrib.cloud.gui.assistant_canvas import Canvas
from orangecontrib.cloud.gui.assistant_claude import ClaudeAssistant
from orangecontrib.cloud.gui.assistant_panel import AssistantPanel
from orangecontrib.cloud.gui.assistant_parts import error_text
from orangecontrib.cloud.gui.quit_question import canvas_windows

__all__ = ["AssistantDock", "install_assistant", "make_assistant"]

log = logging.getLogger(__name__)

#: The dock's name in Orange's saved window state. Another name would forget what the user chose.
NAME = "orange3-cloud-assistant-dock"
#: Orange's names for its View menu, and for the end of the entries that show and hide parts.
VIEW_MENU, END_OF_PARTS = "view-menu", "view-visible-actions-separator"

_installer: _Installer | None = None


def install_assistant() -> None:
    """Give each canvas window that Orange makes from now on the assistant's panel. Calling it
    again changes nothing, and without an application there are no windows."""
    global _installer
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        return
    if _installer is None or isdeleted(_installer):
        _installer = _Installer(app)


def make_assistant(canvas: Canvas) -> Assistant:
    """What answers the messages in the panel of a window with this ``canvas``."""
    return ClaudeAssistant(claude_account(), canvas)


class AssistantDock(QDockWidget):
    """The assistant's place in a canvas window."""

    def __init__(self, window: QMainWindow):
        super().__init__("Assistant", window)
        self.setObjectName(NAME)
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
        )
        self.panel: AssistantPanel | None = None
        try:
            canvas = Canvas(window.current_document(), self)
            self.panel = AssistantPanel(make_assistant(canvas), canvas, claude_account())
            self.setWidget(self.panel)
        except Exception as exc:  # noqa: BLE001 - shown in the dock
            log.exception("The assistant's panel can't be made")
            self.setWidget(self._problem(error_text(exc)))
        self.setTitleBarWidget(TitleBar(self.windowTitle(), self.toggleViewAction()))
        self._view = window.current_document().view()
        self.toggleViewAction().triggered.connect(self._on_chosen)

    def _problem(self, text: str) -> QWidget:
        """What the dock shows in place of the panel."""
        label = QLabel(text, wordWrap=True, margin=8, textFormat=Qt.TextFormat.PlainText)
        label.setAlignment(Qt.AlignmentFlag.AlignTop)
        return label

    @Slot(bool)
    def _on_chosen(self, opened: bool) -> None:
        """The user clicked the button, or chose the entry in the View menu: when that opens the
        panel, they can write, and when it closes the panel, their keys are for the canvas."""
        if not opened:
            self._view.setFocus()
        elif self.panel is not None:
            self.panel.setFocus()


class _Installer(QObject):
    """Adds the docks to Orange's windows. There is one."""

    def __init__(self, parent: QObject):
        super().__init__(parent)
        manager = WindowListManager.instance()
        manager.windowAdded.connect(self._on_added)
        manager.windowRemoved.connect(self._on_removed)

    @Slot(QWidget, QAction)
    def _on_added(self, window: QWidget, _: QAction) -> None:
        if window not in canvas_windows():  # the windows of widgets are announced too
            return
        try:
            add_dock(window)
        except Exception:  # noqa: BLE001 - logged: the window works without the panel
            log.exception("The assistant's panel can't be added to Orange's window")

    @Slot(QWidget, QAction)
    def _on_removed(self, window: QWidget, _: QAction) -> None:
        """A window was closed: nobody waits for its answer any more."""
        dock = window.findChild(AssistantDock)
        if dock is not None and dock.panel is not None:
            dock.panel.stop()


def add_dock(window: QMainWindow) -> AssistantDock:
    """Add the dock to ``window``, closed, with its button and its entry in the View menu."""
    menu = window.menuBar().findChild(QMenu, VIEW_MENU)
    end = next(action for action in menu.actions() if action.objectName() == END_OF_PARTS)
    dock = AssistantDock(window)
    window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    dock.hide()
    menu.insertAction(end, dock.toggleViewAction())
    CornerButton(dock.toggleViewAction(), window.current_document().view())
    return dock
