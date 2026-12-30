"""Why Claude gives no answer, in words for the user: what happened, and what to do next.

:func:`explain` turns the errors of Anthropic's library and of the network into a
:class:`ClaudeError`. It goes by the kind of error that Anthropic names (``error.type``), else
by the HTTP status, because an error in the middle of an answer has no status of its own. Where
only the text of a message tells two problems apart, the text chooses a friendlier sentence,
and Anthropic's own message stays below it: Anthropic may change its texts.
"""

from __future__ import annotations

import email.utils
import json
import ssl
import time
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

from orangecontrib.cloud.protocol.durations import rough_duration

if TYPE_CHECKING:
    from anthropic import APIStatusError

__all__ = [
    "BAD_FORM",
    "INCOMPLETE",
    "KEY_REFUSED",
    "STOP_REASONS",
    "TOO_SLOW",
    "UNKNOWN_STOP",
    "ClaudeError",
    "KeyMissingError",
    "KeyRefusedError",
    "explain",
    "retry_after",
]


class ClaudeError(Exception):
    """There is no answer from Claude; the text tells the user why."""


class KeyMissingError(ClaudeError):
    """There is no API key any more."""


class KeyRefusedError(ClaudeError):
    """Anthropic doesn't accept the API key."""


KEY_REFUSED = (
    "Anthropic doesn't accept this API key. It may be incomplete, expired, disabled or deleted."
)
INCOMPLETE = "The connection to Claude was lost before the answer was complete. Try again."
TOO_SLOW = "Claude took too long to answer. Try again, or ask for less at once."
NO_CREDIT = (
    "Your Anthropic account has no credit, or its payment details have a problem. See Billing "
    "in the Claude Console: platform.claude.com/spending/billing"
)
TOO_LONG = "This conversation is too long for Claude now. Start a new conversation."
ANTHROPIC_DOWN = "Claude isn't available at the moment. The problem is on Anthropic's side."

#: For the kinds of errors that Anthropic names.
_KINDS = {
    "authentication_error": f"{KEY_REFUSED} Enter another one in Settings.",
    "billing_error": NO_CREDIT,
    "permission_error": (
        "Anthropic doesn't allow this with your API key. See what the key and your account may "
        "do in the Claude Console: platform.claude.com"
    ),
    "not_found_error": (
        "Anthropic doesn't offer {model} to your account, or this version of the add-on is too "
        "old for it. Choose the other model in Settings, or update the add-on."
    ),
    "request_too_large": TOO_LONG,
    "overloaded_error": f"{ANTHROPIC_DOWN} Too many people are using it. Try again in a minute.",
    "timeout_error": f"{ANTHROPIC_DOWN} Try again in a few minutes.",
    "api_error": f"{ANTHROPIC_DOWN} Try again in a few minutes.",
}
#: The kind for a status without one that is known here. From 500 on, it is ``api_error``.
_KIND_OF_STATUS = {
    401: "authentication_error",
    402: "billing_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    529: "overloaded_error",
}
#: Refused requests that only their text tells apart, in small letters.
_BY_TEXT = {
    "credit balance is too low": NO_CREDIT,
    "you have reached your specified": (
        "You have reached the spending limit that is set in your Anthropic account. Raise it "
        "in the Claude Console, or wait until it starts again: "
        "platform.claude.com/spending/spend-limits"
    ),
    "not scoped to a workspace": (
        "This API key is for a whole organization, and the assistant needs one for a single "
        "workspace. Make a new key with a workspace as its scope, and enter it in Settings."
    ),
    "prompt is too long": TOO_LONG,
}

#: For the reasons why Claude stopped before its answer was complete.
STOP_REASONS = {
    "refusal": (
        "Claude didn't answer this. Its safety check sometimes stops harmless questions too. "
        "Try again in other words."
    ),
    "max_tokens": "Claude's answer got too long and was cut off. Ask for less at once.",
    "model_context_window_exceeded": TOO_LONG,
}
UNKNOWN_STOP = "Claude stopped before its answer was complete ({reason}). Try again."
BAD_FORM = (
    "Claude's answer came in a form that Orange can't read, twice. Try again, or say it in "
    "other words."
)


def retry_after(headers: Mapping[str, str]) -> float | None:
    """The seconds that a server asks to wait before the next request, if it says so."""
    value = headers.get("retry-after", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        date = email.utils.parsedate_tz(value)
        return None if date is None else max(0.0, email.utils.mktime_tz(date) - time.time())


def explain(error: Exception, model: str) -> ClaudeError:
    """``error``, which came up while talking to ``model``, for the user."""
    import anthropic
    import httpx2

    if isinstance(error, ClaudeError):
        return error
    if isinstance(error, anthropic.APIStatusError):
        return _refused(error, model)
    never_connected = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.ProxyError)
    if any(isinstance(cause, never_connected) for cause in _causes(error)):
        return ClaudeError(_no_connection(error))
    if isinstance(error, TimeoutError | anthropic.APITimeoutError | httpx2.TimeoutException):
        return ClaudeError(TOO_SLOW)
    # A connection that ends in the middle of an answer, and what a proxy cuts off.
    lost = anthropic.APIConnectionError | httpx2.TransportError
    if isinstance(error, lost | json.JSONDecodeError | UnicodeDecodeError):
        return ClaudeError(INCOMPLETE)
    return ClaudeError(f"Something went wrong with Claude's answer: {_name(error)}")


def _name(error: Exception) -> str:
    return f"{type(error).__name__}: {error}" if str(error) else type(error).__name__


def _refused(error: APIStatusError, model: str) -> ClaudeError:
    """For an answer that is an error."""
    status, message = error.status_code, error.api_message
    # Anthropic always names the kind, but not where requests that are too large end already.
    if error.type is None and 400 <= status < 500 and status != 413:
        return ClaudeError(
            f"Something between this computer and Anthropic refused the request (HTTP {status}), "
            "for example a company's proxy or firewall. Ask whoever looks after your network."
        )
    kind = error.type if error.type in _KINDS else _KIND_OF_STATUS.get(status, error.type)
    if kind == "rate_limit_error":
        text = _too_much(error)
    elif kind in _KINDS:
        text = _KINDS[kind].format(model=model)
    elif status >= 500:
        text = _KINDS["api_error"]
    else:
        text = _by_text(message or "")
    if message and kind not in ("authentication_error", "overloaded_error", "api_error"):
        text = f"{text}\nAnthropic's message: {message}"
    return KeyRefusedError(text) if kind == "authentication_error" else ClaudeError(text)


def _by_text(message: str) -> str:
    """For a request that Anthropic refuses for a reason that only its message tells."""
    found = (text for part, text in _BY_TEXT.items() if part in message.lower())
    return next(found, "Anthropic didn't accept the request.")


def _too_much(error: APIStatusError) -> str:
    """For too many requests, or too much money."""
    if error.error_code == "enforced_spend_limit_reached":
        return (
            "Your Anthropic account has reached the monthly limit that Anthropic sets for it. It "
            "works again next month. You can ask for a higher limit in the Claude Console: "
            "platform.claude.com/spending/rate-limits"
        )
    seconds = retry_after(error.response.headers)
    if seconds is None:
        wait = "a minute"
    else:
        wait = f"{max(1, round(seconds))} seconds" if seconds < 90 else rough_duration(seconds)
    return (
        "There were too many requests to Claude from your Anthropic account in a short time. "
        f"Try again in {wait}."
    )


def _no_connection(error: Exception) -> str:
    """For a connection that never came about."""
    import httpx2

    causes = list(_causes(error))
    texts = " ".join(str(cause) for cause in causes)
    if any(isinstance(c, ssl.SSLCertVerificationError) for c in causes) or (
        "CERTIFICATE_VERIFY_FAILED" in texts
    ):
        return (
            "Orange can't be sure that it is talking to Anthropic, because the connection has "
            "another certificate. An antivirus program or a company's proxy can cause this. Ask "
            "whoever looks after your network."
        )
    if any(isinstance(cause, httpx2.ProxyError) for cause in causes):
        return (
            "The proxy that this computer uses didn't let Orange through to Anthropic. Check "
            "the proxy settings."
        )
    return (
        "Orange can't reach Anthropic (api.anthropic.com). Check the internet connection, and "
        "the firewall or proxy if you have one."
    )


def _causes(error: BaseException | None) -> Iterator[BaseException]:
    """``error`` and what it comes from. ``httpcore2`` keeps some causes as arguments."""
    seen: set[int] = set()
    waiting = [error]
    while waiting:
        current = waiting.pop()
        if isinstance(current, BaseException) and id(current) not in seen:
            seen.add(id(current))
            yield current
            waiting += [current.__cause__, current.__context__, *current.args]
