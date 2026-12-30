"""The user's Anthropic API key, in the password store of their computer: the Keychain of macOS,
the Credential Manager of Windows, or the Secret Service or KWallet of a Linux desktop.

The key goes nowhere else. It is never written to Orange's settings, a workflow or the usage
statistics, and it must not show in a log, an error message or Orange's error report, which
lists the variables of the function that failed. So the add-on hands it around as a
:class:`~pydantic.SecretStr`, whose text is hidden when it is printed, and takes the text out
only to give it to the password store or to Anthropic's library. :func:`without_key` removes it
from other libraries' texts.

``keyring`` finds the password store. Orange installs ``keyrings.alt`` with it, which adds plain
or weakly protected files, and with more than one place ``keyring`` chains them all. Only those
of :data:`PASSWORD_STORES` count here, and the first of them is used directly. Without one, the
key can be used until Orange closes (:class:`KeyStoreError`).

These functions can wait long: the system may first ask the user to unlock the store or to
allow Orange to read it.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from pydantic import SecretStr

if TYPE_CHECKING:
    from keyring.backend import KeyringBackend

__all__ = [
    "KeyStoreError",
    "problem_with",
    "read_key",
    "remove_key",
    "save_key",
    "tidy_key",
    "without_key",
]

log = logging.getLogger(__name__)

#: How the entry is called in the password store.
SERVICE, ACCOUNT = "orange3-cloud", "Anthropic API key"

#: The modules of ``keyring`` whose backends are password stores of the operating system.
PASSWORD_STORES = frozenset(
    {
        "keyring.backends.macOS",
        "keyring.backends.Windows",
        "keyring.backends.SecretService",
        "keyring.backends.libsecret",
        "keyring.backends.kwallet",
    }
)

#: How secrets of Anthropic start that aren't keys for Claude, and what they are.
OTHER_KINDS = {
    "sk-ant-admin": "an Admin API key, which manages an organization",
    "sk-ant-oat": "a sign-in token",
}


class KeyStoreError(Exception):
    """The password store can't be used, or there is none; the text says why."""


def tidy_key(text: str) -> SecretStr:
    """The key in what the user pasted: without spaces, line breaks and invisible characters."""
    return SecretStr("".join(c for c in text if c.isprintable() and not c.isspace()))


def problem_with(key: SecretStr) -> str | None:
    """Why ``key`` is plainly not a key for Claude. Unknown forms may be new ones."""
    value = key.get_secret_value()
    if not value or not value.isascii():
        return "This isn't an API key. Copy the whole key from the Claude Console."
    for start, kind in OTHER_KINDS.items():
        if value.startswith(start):
            return f"This is {kind}. The assistant needs an API key."
    return None


def without_key(text: str, key: SecretStr | None = None) -> str:
    """``text`` without ``key`` and what looks like a key, for messages and the log."""
    value = key.get_secret_value() if key is not None else ""
    text = text.replace(value, "[API key]") if value else text
    return re.sub(r"sk-ant-[\w-]+", "[API key]", text)


def _password_store() -> KeyringBackend | None:
    """The computer's password store, if there is one."""
    import keyring  # looks for the backends of all installed packages
    from keyring.backends.chainer import ChainerBackend

    backend = keyring.get_keyring()
    backends = backend.backends if isinstance(backend, ChainerBackend) else [backend]
    return next((b for b in backends if type(b).__module__ in PASSWORD_STORES), None)


def _failed(what: str, exc: Exception, key: SecretStr | None = None) -> KeyStoreError:
    """The error for the user when the password store can't do ``what``."""
    reason = without_key(f"{type(exc).__name__}: {exc}", key)
    log.warning("The password store can't %s the API key: %s", what, reason)
    return KeyStoreError(f"This computer's password store couldn't {what} the key ({reason}).")


def read_key() -> SecretStr | None:
    """The saved key, or ``None`` if there is none."""
    try:
        store = _password_store()
        key = SecretStr((store and store.get_password(SERVICE, ACCOUNT)) or "")
    except Exception as exc:  # noqa: BLE001 - each store has its own errors; shown to the user
        raise _failed("read", exc) from None
    return key if key.get_secret_value() else None


def save_key(key: SecretStr) -> None:
    """Save ``key`` in place of the one before, and check that it can be read again."""
    try:
        store = _password_store()
        if store is not None:
            store.set_password(SERVICE, ACCOUNT, key.get_secret_value())
            is_saved = store.get_password(SERVICE, ACCOUNT) == key.get_secret_value()
    except Exception as exc:  # noqa: BLE001 - each store has its own errors; shown to the user
        raise _failed("save", exc, key) from None
    if store is None:
        raise KeyStoreError("Orange found no password store on this computer.")
    if not is_saved:
        raise KeyStoreError("This computer's password store didn't keep the key.")


def remove_key() -> None:
    """Delete the saved key, if there is one."""
    try:
        store = _password_store()
        if store is None or store.get_password(SERVICE, ACCOUNT) is None:
            return
        store.delete_password(SERVICE, ACCOUNT)
    except Exception as exc:  # noqa: BLE001 - each store has its own errors; shown to the user
        raise _failed("delete", exc) from None
