"""The assistant that answers with Claude: it sends the messages of one panel's conversation
from the background thread, and reports back to the panel."""

from __future__ import annotations

import logging
import weakref
from concurrent.futures import Future

from orangecontrib.cloud.client.background import run_in_background
from orangecontrib.cloud.client.claude import Answer, Conversation
from orangecontrib.cloud.client.claude_errors import KeyMissingError
from orangecontrib.cloud.gui.assistant import Assistant, Turn
from orangecontrib.cloud.gui.assistant_account import ClaudeAccount
from orangecontrib.cloud.gui.assistant_parts import error_text
from orangecontrib.cloud.gui.relay import receiver

__all__ = ["ClaudeAssistant"]

log = logging.getLogger(__name__)

INSTRUCTIONS = (
    "You are the assistant inside Orange Data Mining, a program where people analyze data by "
    "connecting widgets into a workflow. Answer their questions about analyzing data in Orange. "
    "You can't see the canvas or the data, and you can't draw or change a workflow. If they want "
    "that, say so, and explain which widgets to connect. Many of them are new to data analysis. "
    "Write short, plain text in their language, without Markdown."
)
SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}},
    "required": ["reply"],
    "additionalProperties": False,
}


class ClaudeAssistant(Assistant):
    """Answers with the key and the model of ``account``."""

    def __init__(self, account: ClaudeAccount):
        self.account = account
        #: The turns that Claude answered. One that failed or was stopped isn't in it.
        self.conversation = Conversation(INSTRUCTIONS, SCHEMA)
        self._request: Future[Answer] | None = None

    def send(self, turn: Turn) -> None:
        """Ask Claude."""
        claude = self.account.claude
        if claude is None:
            turn.fail("There is no API key. Enter one in Settings.")
            return
        request = self.conversation.send(claude, turn.message, self.account.model)
        me = weakref.ref(self)  # the other thread must not be the last to hold the assistant

        def on_done(turn: Turn, answer: Answer | None, error: Exception | None) -> None:
            assistant = me()
            if assistant is None or turn.over:
                return
            try:
                assistant._on_done(turn, answer, error)
            except Exception as exc:  # noqa: BLE001 - shown in place of the answer, and logged
                log.exception("The assistant can't use Claude's answer")
                turn.fail(error_text(exc))

        self._request = run_in_background(request, receiver(turn, on_done))

    def _on_done(self, turn: Turn, answer: Answer | None, error: Exception | None) -> None:
        if answer is not None:
            reply = answer.content["reply"]
            self.conversation = answer.conversation
            turn.answer(reply)
            return
        turn.fail(str(error))
        if isinstance(error, KeyMissingError):
            self.account.lose_key(str(error))

    def stop(self) -> None:
        """End the request, also while it still connects or waits for another try."""
        if self._request is not None:
            self._request.cancel()

    def new_conversation(self) -> None:
        """Forget the messages so far."""
        self.conversation = Conversation(INSTRUCTIONS, SCHEMA)
