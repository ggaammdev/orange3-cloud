"""What the assistant's panel talks to, one :class:`Assistant` per canvas window, and how the
answer to a message comes back, a :class:`Turn`.

The panel (:mod:`~orangecontrib.cloud.gui.assistant_panel`) shows the conversation and knows
nothing about how it is answered. It gives each message to :meth:`Assistant.send` as a turn,
and the assistant reports on that turn: what it is doing (:meth:`Turn.progress`) and then,
once, how it ends (:meth:`Turn.answer`, :meth:`Turn.ask` or :meth:`Turn.fail`).

Everything here runs in the GUI thread. An assistant that works in another thread reports
through :func:`~orangecontrib.cloud.gui.relay.receiver`, for example
``receiver(turn, Turn.answer)``, and the other thread gets only that and ``turn.message``, not
the turn, which Qt wants to be deleted in the GUI thread. What comes after Stop is ignored.

A turn that failed or was stopped isn't part of the conversation: the panel gives the user
the message back, so that they can send it again.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import NamedTuple

from AnyQt.QtCore import QObject
from AnyQt.QtCore import pyqtSignal as Signal

__all__ = ["Assistant", "NotConnected", "Reply", "ReplyKind", "Turn"]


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


class Turn(QObject):
    """One message of the user, and what comes back for it (see the module's documentation)."""

    #: What the assistant is doing, in a few words.
    progressed = Signal(str)
    #: The turn is over, with this :class:`Reply`.
    ended = Signal(object)

    def __init__(self, message: str):
        super().__init__()
        self.message = message
        #: Whether it has ended or was stopped: nothing more is reported.
        self.over = False

    def progress(self, text: str) -> None:
        """Say what the assistant is doing, in place of what it said before."""
        if not self.over:
            self.progressed.emit(text)

    def answer(self, text: str) -> None:
        """End the turn with Claude's answer."""
        self._end(ReplyKind.ANSWER, text)

    def ask(self, text: str) -> None:
        """End the turn with a question that Claude has. The user's next message answers it."""
        self._end(ReplyKind.QUESTION, text)

    def fail(self, text: str) -> None:
        """End the turn without an answer; ``text`` says why, and what the user can do."""
        self._end(ReplyKind.ERROR, text)

    def cancel(self) -> None:
        """End the turn without a word: the user doesn't wait for it any more."""
        self.over = True

    def _end(self, kind: ReplyKind, text: str) -> None:
        if not self.over:
            self.over = True
            self.ended.emit(Reply(kind, text))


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


class NotConnected(Assistant):
    """The assistant without a connection to Claude: it says so."""

    MESSAGE = "The assistant isn't connected to Claude yet, so it can't answer."

    def send(self, turn: Turn) -> None:
        """Say that nothing can answer."""
        turn.fail(self.MESSAGE)

    def stop(self) -> None:
        """Nothing to end."""

    def new_conversation(self) -> None:
        """Nothing to forget."""
