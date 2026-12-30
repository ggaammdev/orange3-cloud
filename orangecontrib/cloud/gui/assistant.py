"""What the assistant's panel talks to, one :class:`Assistant` per canvas window, and how the
answer to a message comes back, a :class:`Turn`.

The panel (:mod:`~orangecontrib.cloud.gui.assistant_panel`) shows the conversation and knows
nothing about how it is answered. It gives each message to :meth:`Assistant.send` as a turn,
and the assistant reports on that turn: what it is doing (:meth:`Turn.progress`) and then,
once, how it ends (:meth:`Turn.answer`, :meth:`Turn.ask` or :meth:`Turn.fail`). In between it
can let the user decide something with a click (:meth:`Turn.confirm`).

Everything here runs in the GUI thread. An assistant that works in another thread reports
through :func:`~orangecontrib.cloud.gui.relay.receiver`, for example
``receiver(turn, Turn.answer)``, and the other thread gets only that and ``turn.message``, not
the turn, which Qt wants to be deleted in the GUI thread. What comes after Stop is ignored.

A turn that failed or was stopped isn't part of the conversation: the panel gives the user
the message back, so that they can send it again.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
from typing import NamedTuple

from AnyQt.QtCore import QObject
from AnyQt.QtCore import pyqtSignal as Signal

__all__ = ["Assistant", "Choice", "Reply", "ReplyKind", "Turn"]


class ReplyKind(Enum):
    """How a turn ended."""

    #: Claude's answer: also what it drew, or why it can't.
    ANSWER = "answer"
    #: Claude needs an answer from the user first.
    QUESTION = "question"
    #: There is no answer; the text says why.
    ERROR = "error"


class Reply(NamedTuple):
    """What came back for a message, as plain text."""

    kind: ReplyKind
    text: str
    #: A remark that isn't Claude's own, such as what is different on the canvas.
    note: str = ""


class Choice(NamedTuple):
    """Something that the user decides with one of two buttons."""

    text: str
    #: What the buttons say.
    yes: str
    no: str


class Turn(QObject):
    """One message of the user, and what comes back for it (see the module's documentation)."""

    #: What the assistant is doing, in a few words.
    progressed = Signal(str)
    #: The user has to decide this :class:`Choice` before the turn goes on: see :meth:`decide`.
    asked = Signal(object)
    #: The turn is over, with this :class:`Reply`.
    ended = Signal(object)

    def __init__(self, message: str):
        super().__init__()
        self.message = message
        #: Whether it has ended or was stopped: nothing more is reported.
        self.over = False
        self._on_decided: Callable[[bool], None] | None = None

    def progress(self, text: str) -> None:
        """Say what the assistant is doing, in place of what it said before."""
        if not self.over:
            self.progressed.emit(text)

    def confirm(self, choice: Choice, on_decided: Callable[[bool], None]) -> None:
        """Let the user decide. ``on_decided`` gets whether it is a yes, unless the turn is over
        before that."""
        if not self.over:
            self._on_decided = on_decided
            self.asked.emit(choice)

    def decide(self, yes: bool) -> None:
        """The user has decided."""
        on_decided, self._on_decided = self._on_decided, None
        if on_decided is not None and not self.over:
            on_decided(yes)

    def answer(self, text: str, note: str = "") -> None:
        """End the turn with Claude's answer, and a ``note`` below it. Either can be empty."""
        self._end(ReplyKind.ANSWER, text, note)

    def ask(self, text: str) -> None:
        """End the turn with a question that Claude has. The user's next message answers it."""
        self._end(ReplyKind.QUESTION, text)

    def fail(self, text: str) -> None:
        """End the turn without an answer; ``text`` says why, and what the user can do."""
        self._end(ReplyKind.ERROR, text)

    def cancel(self) -> None:
        """End the turn without a word: the user doesn't wait for it any more."""
        self.over = True
        self._on_decided = None

    def _end(self, kind: ReplyKind, text: str, note: str = "") -> None:
        if not self.over:
            self.over = True
            self.ended.emit(Reply(kind, text, note))


class Assistant(ABC):
    """Answers the messages of one conversation, and draws on its window's canvas."""

    @abstractmethod
    def send(self, turn: Turn) -> None:
        """Start to answer ``turn.message``, and return at once: long work belongs on another
        thread. The panel sends the next message only when this turn is over."""

    @abstractmethod
    def stop(self) -> None:
        """End the work on the turn, which is over already: the user pressed Stop, started a
        new conversation or closed the window."""

    @abstractmethod
    def new_conversation(self) -> None:
        """Forget the messages so far. What is on the canvas stays."""
