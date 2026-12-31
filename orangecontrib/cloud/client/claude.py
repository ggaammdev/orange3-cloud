"""Claude, for the assistant: the models, the connection with the user's API key, and the
conversation.

**A new version of a model** changes :data:`MODELS` and no other code: its id, its name, its
prices and what it cost in the tests. The README and the help page name the models and costs too.

**The connection** (:class:`Claude`) uses Anthropic's library, which is imported only when the
first request is made: that takes a second, and Orange makes the panel at every start. Only the
key that the user entered counts, and it goes only to :data:`API_URL`. The library would also
take a key, a sign-in, another address or more headers from the environment, and
:func:`connect` rules out each of them. The system's proxy settings do count.

**A conversation** (:class:`Conversation`) never changes. Each :class:`Answer` brings the longer
one, ``answer.conversation``, for the next message. So a message that failed or was stopped
leaves no trace, and a second message in the same turn, such as what is wrong with an answer, is
one more :meth:`Conversation.send`. Claude's thinking is valid only after exactly what came
before it, and Anthropic refuses a request in which that changed. So the instructions stay as
they were at the start, what Claude sent goes back as it came, empty thinking included, and
only the end grows. The model may change in between.

**Nothing here needs a beta feature of Anthropic's**, because it would stop working in released
versions of the add-on when the beta ends. That is why a refused message isn't sent to another
model (``fallbacks``).

Everything raises :class:`~orangecontrib.cloud.client.claude_errors.ClaudeError`, whose text is
for the user. The coroutines run with
:func:`~orangecontrib.cloud.client.background.run_in_background`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from pydantic import SecretStr

from orangecontrib.cloud.client.claude_errors import (
    BAD_FORM,
    INCOMPLETE,
    STOP_REASONS,
    TOO_SLOW,
    UNKNOWN_STOP,
    ClaudeError,
    KeyMissingError,
    KeyRefusedError,
    explain,
    retry_after,
)
from orangecontrib.cloud.client.claude_key import KeyStoreError, read_key, save_key, without_key

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic
    from anthropic.types import Message

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "Answer",
    "CheckedKey",
    "Claude",
    "Conversation",
    "Model",
    "Usage",
    "check_and_save",
    "connect",
    "model_of",
]

log = logging.getLogger(__name__)

API_URL = "https://api.anthropic.com"
#: How hard Claude thinks, as in the tests that chose the model.
EFFORT = "medium"
#: The longest answer, in tokens, with its thinking. The longest in the tests had 4,800.
MAX_TOKENS = 16_000
#: Seconds for a whole answer. The slowest in the tests took 30.
ANSWER_LIMIT = 240.0
#: Seconds without a sign of life. While Claude thinks, Anthropic sends one every 30 seconds.
IDLE_LIMIT = 75.0
#: Seconds to connect, for each of the tries.
CONNECT_LIMIT = 5.0
#: Seconds for the check of a key.
CHECK_LIMIT = 30.0
#: The library's further tries when Anthropic is busy or the network fails, seconds apart.
RETRIES = 2
#: The longest wait before such a try that Anthropic may ask for.
LONGEST_WAIT = 10.0


@dataclass(frozen=True)
class Usage:
    """The tokens of a request, as Anthropic bills them."""

    #: Read at the full price.
    input: int = 0
    output: int = 0
    cache_write: int = 0
    cache_read: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


@dataclass(frozen=True)
class Model:
    """A Claude model, with its prices in USD for a million tokens."""

    #: What Orange's settings keep, so that the choice outlives a version.
    family: str
    id: str
    name: str
    input: float
    output: float
    cache_read: float
    #: What a complex request cost in the tests, in US cents: the first one, and the next one
    #: within 5 minutes, while Anthropic remembers the instructions.
    first_cents: float
    next_cents: float

    def cost(self, usage: Usage) -> float:
        """What ``usage`` costs, in USD. What Anthropic is to remember costs a quarter more."""
        return (
            usage.input * self.input
            + usage.cache_write * self.input * 1.25
            + usage.cache_read * self.cache_read
            + usage.output * self.output
        ) / 1_000_000


SONNET = Model("sonnet", "claude-sonnet-5-6", "Claude Sonnet 5.6", 2.0, 10.0, 0.10, 5.0, 2.3)
OPUS = Model("opus", "claude-opus-5-6", "Claude Opus 5.6", 4.0, 20.0, 0.20, 8.8, 3.4)
#: The models that the user can choose from.
MODELS = (SONNET, OPUS)
DEFAULT_MODEL = SONNET


def model_of(family: str) -> Model:
    """The model of ``family``, or the default one if there is none."""
    return next((model for model in MODELS if model.family == family), DEFAULT_MODEL)


# --------------------------------------------------------------------------
# The connection


async def _no_long_waits(request: Any, call_next: Any) -> Any:
    """A step in each of the library's tries: the user hears about a long wait at once. There is
    no other try after a server that said nothing, or that asks to wait before the next one."""
    import httpx2
    from anthropic import APITimeoutError

    try:
        response = await call_next(request)
    except APITimeoutError as exc:
        if isinstance(exc.__cause__, httpx2.ReadTimeout):
            raise ClaudeError(TOO_SLOW) from None
        raise
    if response.status_code >= 400 and (retry_after(response.headers) or 0) > LONGEST_WAIT:
        response.http_response.headers["x-should-retry"] = "false"  # which the library follows
    return response


def connect(key: SecretStr) -> AsyncAnthropic:
    """Anthropic's client with ``key`` and nothing from the environment but the proxy."""
    import anthropic

    client = anthropic.AsyncAnthropic(
        api_key=key.get_secret_value(),  # so it looks for no other key or sign-in
        base_url=API_URL,
        timeout=anthropic.Timeout(IDLE_LIMIT, connect=CONNECT_LIMIT),
        max_retries=RETRIES,
        open_telemetry={"traces": False, "propagation": False},
        middleware=[_no_long_waits],
    )
    # It adds the headers of ANTHROPIC_CUSTOM_HEADERS, whatever it is given. A test checks that
    # this still removes them.
    client._custom_headers = {}
    return client


class Claude:
    """The connection to Claude with one API key: ``key``, or else the one in the computer's
    password store, which is read for the first request. For another key, make another one.

    ``client`` is a ready client of Anthropic's library, for development and tests.
    """

    def __init__(self, key: SecretStr | None = None, *, client: AsyncAnthropic | None = None):
        self._key = key
        self._client = client

    async def check(self, model: Model) -> None:
        """Check that the key works and may use ``model``. It costs nothing."""
        try:
            client = await self._connected()
            async with asyncio.timeout(CHECK_LIMIT):
                found = await client.models.retrieve(model.id)
        except Exception as exc:  # noqa: BLE001 - explained to the user
            raise self._explain(exc, model) from None
        if getattr(found, "id", None) is None:  # not Anthropic's answer
            raise ClaudeError(INCOMPLETE)

    async def request(
        self, model: Model, conversation: Conversation, messages: Sequence[Mapping[str, Any]]
    ) -> Message:
        """Claude's whole answer to ``messages``, with the instructions and the form of
        ``conversation``."""
        try:
            client = await self._connected()
            async with (
                asyncio.timeout(ANSWER_LIMIT),
                client.messages.stream(
                    model=model.id,
                    max_tokens=MAX_TOKENS,
                    system=[
                        {
                            "type": "text",
                            "text": conversation.instructions,
                            # All conversations share what is remembered up to here.
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    messages=messages,
                    # And up to the last message, for the next one.
                    cache_control={"type": "ephemeral"},
                    output_config={
                        "effort": EFFORT,
                        "format": {"type": "json_schema", "schema": conversation.schema},
                    },
                ) as stream,
            ):
                is_complete = False
                async for event in stream:
                    is_complete = event.type == "message_stop"
                if not is_complete:
                    raise ClaudeError(INCOMPLETE)
                message = await stream.get_final_message()
        except Exception as exc:  # noqa: BLE001 - explained to the user
            raise self._explain(exc, model) from None
        return message

    async def _connected(self) -> AsyncAnthropic:
        """The client. Making it takes a second, and more if the system asks the user first."""
        if self._client is None:
            self._client = await asyncio.to_thread(self._connect)
        return self._client

    def _connect(self) -> AsyncAnthropic:
        try:
            self._key = self._key or read_key()
        except KeyStoreError as exc:
            raise ClaudeError(f"{exc} Allow Orange to read it, or enter it in Settings.") from None
        if self._key is None:
            raise KeyMissingError("The key isn't in this computer's password store any more.")
        return connect(self._key)

    def _explain(self, error: Exception, model: Model) -> ClaudeError:
        """``error`` for the user, and for the log. The key is in neither."""
        explained = explain(error, model.name)
        reason = without_key(f"{type(error).__name__}: {error}", self._key)
        log.warning("No answer from Claude: %s", reason)
        return type(explained)(without_key(str(explained), self._key))


class CheckedKey(NamedTuple):
    """A new key that Anthropic didn't refuse."""

    claude: Claude
    #: Why Claude can't be used with it at the moment, for example without a connection.
    problem: str | None
    #: Why it isn't in the password store, so that it can be used only until Orange closes.
    not_saved: str | None


async def check_and_save(key: SecretStr, model: Model) -> CheckedKey:
    """Check ``key`` with Anthropic, and save it in the computer's password store. A key that
    Anthropic refuses isn't saved: the one before stays (:class:`KeyRefusedError`)."""
    claude, problem, not_saved = Claude(key), None, None
    try:
        await claude.check(model)
    except KeyRefusedError:
        raise
    except ClaudeError as exc:
        problem = str(exc)
    try:
        await asyncio.to_thread(save_key, key)
    except KeyStoreError as exc:
        not_saved = str(exc)
    return CheckedKey(claude, problem, not_saved)


# --------------------------------------------------------------------------
# The conversation


class Answer(NamedTuple):
    """Claude's answer to a message."""

    #: In the form of the conversation's schema.
    content: dict[str, Any]
    #: The conversation with this message and its answer.
    conversation: Conversation
    usage: Usage
    #: What it cost, in USD.
    usd: float


@dataclass(frozen=True)
class Conversation:
    """The messages so far, and what holds for all of them (see the module's documentation)."""

    instructions: str
    #: The JSON schema of Claude's answers.
    schema: Mapping[str, Any] = field(repr=False)
    messages: tuple[Mapping[str, Any], ...] = field(default=(), repr=False)

    async def send(self, claude: Claude, text: str, model: Model = DEFAULT_MODEL) -> Answer:
        """Send ``text`` as the next message. When the answer doesn't come in the right form,
        which is rare, Claude is asked once more."""
        messages = (*self.messages, {"role": "user", "content": text})
        usage = Usage()
        for _ in range(2):
            message = await claude.request(model, self, messages)
            usage += _usage(message)
            content = _content(message)
            log.info("%s: %s, %s", model.id, message.stop_reason, usage)
            if content is not None:
                messages = (*messages, {"role": "assistant", "content": message.content})
                return Answer(content, replace(self, messages=messages), usage, model.cost(usage))
        raise ClaudeError(BAD_FORM)


def _usage(message: Message) -> Usage:
    used = message.usage
    return Usage(
        used.input_tokens,
        used.output_tokens,
        used.cache_creation_input_tokens or 0,
        used.cache_read_input_tokens or 0,
    )


def _content(message: Message) -> dict[str, Any] | None:
    """What Claude answered, or ``None`` if that isn't in the form of the schema."""
    reason = message.stop_reason
    if reason in STOP_REASONS:
        raise ClaudeError(STOP_REASONS[reason])
    if reason not in ("end_turn", "schema_enforcement_failed"):
        raise ClaudeError(UNKNOWN_STOP.format(reason=reason))
    texts = [block.text for block in message.content if block.type == "text"]
    if reason != "end_turn" or not texts:
        return None
    try:
        content = json.loads(texts[-1])
    except json.JSONDecodeError:
        return None
    return content if isinstance(content, dict) else None
