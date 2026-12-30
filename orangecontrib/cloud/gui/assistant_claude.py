"""The assistant that answers with Claude: it sends the messages of one panel's conversation
from the background thread, and draws the workflows that come back.

What happens to a message (:class:`_Work`):

1. It goes to Claude with what is on the canvas.
2. If Claude answers with a workflow, it is compared with that canvas and checked
   (:mod:`~orangecontrib.cloud.gui.assistant_plan`). What is wrong goes back to Claude, once.
3. The change is fitted to the canvas as it is by then. If widgets would go that the user
   didn't ask to remove, the user decides.
4. It is drawn in one step (:mod:`~orangecontrib.cloud.gui.assistant_drawing`).

Only then does the message belong to the conversation. One that failed or was stopped leaves no
trace, neither there nor on the canvas.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass

from AnyQt.QtCore import QTimer

from orangecontrib.cloud.client.background import run_in_background
from orangecontrib.cloud.client.claude import Answer, Conversation
from orangecontrib.cloud.client.claude_errors import KeyMissingError
from orangecontrib.cloud.gui.assistant import Assistant, Choice, Turn
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_canvas import Canvas, Snapshot, WidgetIds
from orangecontrib.cloud.gui.assistant_drawing import DrawingError, draw
from orangecontrib.cloud.gui.assistant_instructions import (
    answer_form,
    canvas_message,
    correction_message,
    instructions,
)
from orangecontrib.cloud.gui.assistant_parts import error_text
from orangecontrib.cloud.gui.assistant_plan import (
    Change,
    Namer,
    Plan,
    PlanError,
    change_to,
    problems_of,
    rebased,
)
from orangecontrib.cloud.gui.assistant_widgets import WidgetList, in_a_row, offered_widgets
from orangecontrib.cloud.gui.relay import receiver

__all__ = ["ClaudeAssistant"]

log = logging.getLogger(__name__)

NO_KEY = "There is no API key. Enter one in Settings."
NO_WORKFLOW = "There is no workflow open in this window."
CORRECTING = "Claude is correcting its workflow…"
CANVAS_IN_USE = "Orange draws the workflow as soon as you finish what you are doing there…"
WRONG = "Claude's workflow has a mistake, so nothing was drawn."
CONFUSED = "Its widgets and its links don't belong together."
DOESNT_FIT = (
    "The canvas changed while Claude was working, and Claude's workflow doesn't fit it any "
    "more. Nothing was drawn."
)
NOT_DRAWN = "Orange couldn't draw the workflow, and the canvas is as it was."
AS_IT_WAS = "Nothing on the canvas changed."
UNDO = "Undo takes it back."
#: Milliseconds between two looks at whether the user is still busy on the canvas.
PATIENCE = 150


@dataclass
class _Work:
    """A message on its way."""

    turn: Turn
    canvas: Snapshot
    #: Claude's list of widgets.
    listed: WidgetList
    #: The conversation with everything that was sent for this message.
    conversation: Conversation
    #: Claude has corrected its workflow already.
    is_corrected: bool = False
    #: The user agrees that widgets go which they didn't ask to remove.
    may_remove: bool = False
    reply: str = ""


class ClaudeAssistant(Assistant):
    """Answers with the key and the model of ``account``, and draws on ``canvas``."""

    def __init__(self, account: ClaudeAccount, canvas: Canvas):
        self.account = account
        self.canvas = canvas
        #: The turns that Claude answered; ``None`` before the first one.
        self.conversation: Conversation | None = None
        self._listed = WidgetList(())
        self._ids = WidgetIds()
        #: The message that is on its way to Claude, and its request.
        self._work: _Work | None = None
        self._request: Future[Answer] | None = None

    def send(self, turn: Turn) -> None:
        """Ask Claude."""
        if self.account.claude is None:
            turn.fail(NO_KEY)
            return
        if self.conversation is None:
            # Made now, because a new window gets its widgets after its panel.
            self._listed = offered_widgets(self.canvas.document.registry())
            self.conversation = Conversation(instructions(self._listed), answer_form(self._listed))
        canvas = self.canvas.snapshot(self._ids)
        if canvas is None:
            turn.fail(NO_WORKFLOW)
            return
        work = _Work(turn, canvas, self._listed, self.conversation)
        self._ask_claude(work, canvas_message(canvas, self._listed, turn.message))

    def _ask_claude(self, work: _Work, text: str) -> None:
        """Send ``text`` as the next message, and go on with :meth:`_on_done`."""
        claude = self.account.claude
        if claude is None:  # removed since
            work.turn.fail(NO_KEY)
            return
        # The other thread must not be the last to hold the assistant, the turn or the workflow,
        # which belong to Qt. So it gets none of them.
        self._work, me = work, weakref.ref(self)

        def on_done(turn: Turn, answer: Answer | None, error: Exception | None) -> None:
            assistant = me()
            work = assistant._work if assistant is not None else None
            if work is not None and work.turn is turn:
                assistant._work = None
                assistant._go_on(turn, lambda: assistant._on_done(work, answer, error))

        request = work.conversation.send(claude, text, self.account.model)
        self._request = run_in_background(request, receiver(work.turn, on_done))

    def _go_on(self, turn: Turn, step: Callable[[], None]) -> None:
        """Take the next step for ``turn``, unless it is over. An error ends it."""
        if turn.over:
            return
        try:
            step()
        except Exception as exc:  # noqa: BLE001 - shown in place of the answer, and logged
            log.exception("The assistant can't use Claude's answer")
            turn.fail(error_text(exc))

    def _on_done(self, work: _Work, answer: Answer | None, error: Exception | None) -> None:
        if answer is None:
            work.turn.fail(str(error))
            if isinstance(error, KeyMissingError):
                self.account.lose_key(str(error))
            return
        work.conversation, work.reply = answer.conversation, answer.content["reply"]
        kind = answer.content["kind"]
        if kind == "workflow":
            self._check(work, Plan.from_answer(answer.content))
            return
        self.conversation = work.conversation
        if kind == "question":
            work.turn.ask(work.reply)
        else:
            work.turn.answer(work.reply)

    # ------------------------------------------------------------------
    # A workflow

    def _check(self, work: _Work, plan: Plan) -> None:
        """Send Claude what is wrong with its workflow, the first time, or go on."""
        change, wrong = change_to(plan, work.canvas, work.listed)
        names = _names_for_claude(work.canvas, change, work.listed)
        problems = wrong or problems_of(change, work.canvas, names)
        if problems and not work.is_corrected:
            log.info("Claude's workflow has problems: %s", problems)
            work.is_corrected = True
            work.turn.progress(CORRECTING)
            self._ask_claude(work, correction_message(problems))
        elif problems:
            names = _names_for_user(work.canvas, change)
            problems = [CONFUSED] if wrong else problems_of(change, work.canvas, names)
            work.turn.fail("\n".join([WRONG, *problems]))
        else:
            self._draw(work, change)

    def _draw(self, work: _Work, change: Change) -> None:
        """Draw ``change`` on the canvas as it is now, once the user is done there."""
        if self.canvas.is_in_use():
            work.turn.progress(CANVAS_IN_USE)
            self._draw_later(work, change)
            return
        self._ids.reserve(change.added)
        now = self.canvas.snapshot(self._ids)
        try:
            if now is None:
                raise PlanError(NO_WORKFLOW)
            fitted = rebased(change, work.canvas, now, _names_for_user(now, change))
        except PlanError as exc:
            work.turn.fail(f"{DOESNT_FIT}\n{exc}")
            return
        if fitted.not_asked and not work.may_remove:
            self._ask_user(work, change, [now.nodes[i].title for i in fitted.not_asked])
            return
        if fitted:
            try:
                drawn = draw(self.canvas.document, fitted, now)
            except DrawingError as exc:
                log.exception("The assistant's workflow can't be drawn")
                work.turn.fail(f"{NOT_DRAWN}\n{exc}")
                return
            for widget_id, node in drawn.items():
                self._ids.give(node, widget_id)
        self.conversation = work.conversation
        work.turn.answer(work.reply, _what_changed(fitted))

    def _draw_later(self, work: _Work, change: Change) -> None:
        me = weakref.ref(self)

        def again() -> None:
            assistant = me()
            if assistant is not None:
                assistant._go_on(work.turn, lambda: assistant._draw(work, change))

        QTimer.singleShot(PATIENCE, again)

    def _ask_user(self, work: _Work, change: Change, titles: list[str]) -> None:
        """Let the user decide about the widgets that they didn't ask to remove."""
        goes = in_a_row(titles)
        it = "it" if len(titles) == 1 else "them"

        def on_decided(yes: bool) -> None:
            if yes:
                work.may_remove = True
                self._go_on(work.turn, lambda: self._draw(work, change))
            else:
                self.conversation = work.conversation
                work.turn.answer("", f"Claude's workflow leaves out {goes}. {AS_IT_WAS}")

        text = f"Claude's workflow leaves out {goes}. You didn't ask to remove {it}."
        choice = Choice(text, yes=f"Remove {it}", no="Don't change anything")
        work.turn.confirm(choice, on_decided)

    # ------------------------------------------------------------------

    def stop(self) -> None:
        """End the request, also while it still connects or waits for another try. What else is
        going on ends with the turn, which is over."""
        self._work = None
        if self._request is not None:
            self._request.cancel()

    def new_conversation(self) -> None:
        """Forget the messages so far, and the names that Claude gave to widgets."""
        self.conversation = None
        self._ids = WidgetIds()


def _names_for_claude(canvas: Snapshot, change: Change, listed: WidgetList) -> Namer:
    """Widgets by their ids, and by their names in Claude's list."""

    def name(widget_id: str) -> str:
        node = canvas.nodes.get(widget_id)
        widget = node.description if node is not None else change.added.get(widget_id)
        known = listed.name_of(widget.qualified_name) if widget is not None else None
        return f"{widget_id} ({known})" if known else widget_id

    return name


def _names_for_user(canvas: Snapshot, change: Change) -> Namer:
    """Widgets as they are called on the canvas."""

    def name(widget_id: str) -> str:
        if widget_id in canvas.nodes:
            return canvas.nodes[widget_id].title
        widget = change.added.get(widget_id)
        return widget.name if widget is not None else widget_id

    return name


def _what_changed(change: Change) -> str:
    """What is different on the canvas, for the user."""
    counts = [("added", len(change.added)), ("removed", len(change.removed))]
    kind = "widget"
    if not change.added and not change.removed:
        counts = [("added", len(change.new_links)), ("removed", len(change.cut_links))]
        kind = "link"
    parts = [
        f"{n} {kind}{'' if n == 1 else 's'} {what}" if i == 0 else f"{n} {what}"
        for i, (what, n) in enumerate((what, n) for what, n in counts if n)
    ]
    return f"{', '.join(parts)}. {UNDO}" if parts else AS_IT_WAS
