"""The user's Anthropic API key and their choice of Claude model, the same in all of Orange's
windows (:func:`claude_account`).

The key is in the computer's password store (:mod:`~orangecontrib.cloud.client.claude_key`),
and Orange's settings only say that there is one. So nothing reads the key when Orange starts
or the panel opens: the first message does, and the system may then ask the user for
permission. All work with the password store and with Anthropic is done in the background.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any

from AnyQt.QtCore import QCoreApplication, QObject
from AnyQt.QtCore import pyqtSignal as Signal
from AnyQt.sip import isdeleted
from pydantic import SecretStr

from orangecontrib.cloud.client.background import run_in_background
from orangecontrib.cloud.client.claude import (
    CheckedKey,
    Claude,
    Model,
    check_and_save,
    model_of,
)
from orangecontrib.cloud.client.claude_errors import KEY_REFUSED, KeyRefusedError
from orangecontrib.cloud.client.claude_key import problem_with, remove_key
from orangecontrib.cloud.gui.assistant_parts import shows_errors
from orangecontrib.cloud.gui.relay import receiver
from orangecontrib.cloud.settings import AssistantSettings

__all__ = ["ClaudeAccount", "claude_account"]

SAVED = "The key is in this computer's password store."
CHECKING = "Checking the key…"
WORKS = "The key works."
NOT_CHECKED = "The key couldn't be checked."
NOT_SAVED = "It isn't saved."
TEMPORARY = "The key is kept only until Orange closes."
REMOVED = "The key is removed from this computer. It still exists in the Claude Console."


class ClaudeAccount(QObject):
    """The key and the model, and what is going on with them."""

    #: Something here is different.
    changed = Signal()
    #: Anthropic accepted a new key.
    accepted = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        settings = AssistantSettings.load()
        self.model = model_of(settings.model)
        #: The connection with the user's key; ``None`` without one.
        self.claude: Claude | None = Claude() if settings.key_saved else None
        #: A new key is being checked, or the key removed.
        self.is_busy = False
        #: What the user should know about the key, and whether it is a problem.
        self.message, self.is_problem = self._where_the_key_is(), False

    @property
    def has_key(self) -> bool:
        """Whether there is a key to use."""
        return self.claude is not None

    def choose(self, model: Model) -> None:
        """Use ``model`` from the next message on."""
        if model != self.model:
            self.model = model
            self._save_settings()
            self.changed.emit()

    def use_key(self, key: SecretStr) -> None:
        """Check ``key``, and save it unless Anthropic refuses it."""
        problem = problem_with(key)
        if problem is not None:
            self.show_error(problem)
            return
        self._start(CHECKING, check_and_save(key, self.model), ClaudeAccount._on_checked)

    def remove_key(self) -> None:
        """Delete the key from this computer."""
        self._start("Removing the key…", asyncio.to_thread(remove_key), ClaudeAccount._on_removed)

    def lose_key(self, why: str) -> None:
        """The key isn't where it was."""
        self.claude = None
        self._save_settings()
        self.show_error(f"{why} Enter it again.")

    def _where_the_key_is(self) -> str:
        if not self.has_key:
            return ""
        return SAVED if AssistantSettings.load().key_saved else TEMPORARY

    def forget_message(self) -> None:
        """The user has read what happened: say only where the key is."""
        if not self.is_busy:
            self._say(self._where_the_key_is())

    def show_error(self, text: str) -> None:
        """Tell the user about a problem with the key."""
        self._say(text, is_problem=True)

    def _start(
        self, message: str, work: Coroutine[Any, Any, Any], done: Callable[..., None]
    ) -> None:
        self.is_busy = True
        self._say(message)
        run_in_background(work, receiver(self, done))

    @shows_errors
    def _on_checked(self, checked: CheckedKey | None, error: Exception | None) -> None:
        self.is_busy = False
        if checked is None:
            refused = isinstance(error, KeyRefusedError)
            self.show_error(f"{KEY_REFUSED} {NOT_SAVED}" if refused else str(error))
            return
        self.claude = checked.claude
        self._save_settings(key_saved=checked.not_saved is None)
        parts = [WORKS] if checked.problem is None else [f"{NOT_CHECKED} {checked.problem}"]
        parts += [checked.not_saved] if checked.not_saved is not None else []
        parts.append(self._where_the_key_is())
        self._say("\n".join(parts), is_problem=checked.problem is not None)
        self.accepted.emit()

    @shows_errors
    def _on_removed(self, _: None, error: Exception | None) -> None:
        self.is_busy = False
        if error is not None:
            self.show_error(str(error))
            return
        self.claude = None
        self._save_settings()
        self._say(REMOVED)

    def _say(self, message: str, is_problem: bool = False) -> None:
        self.message, self.is_problem = message, is_problem
        self.changed.emit()

    def _save_settings(self, key_saved: bool | None = None) -> None:
        """Save the model, and whether there is a key in the password store."""
        if key_saved is None:
            key_saved = self.has_key and AssistantSettings.load().key_saved
        AssistantSettings(self.model.family, key_saved).save()


_account: ClaudeAccount | None = None


def claude_account() -> ClaudeAccount:
    """The account that all of Orange's windows share, made when it is needed."""
    global _account
    if _account is None or isdeleted(_account):
        _account = ClaudeAccount(QCoreApplication.instance())
    return _account
