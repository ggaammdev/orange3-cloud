"""Why a machine stopped by itself, for the user and for the usage statistics."""

from __future__ import annotations

from typing import Literal

from orangecontrib.cloud.protocol.machine import InfoResponse

__all__ = ["explain_stop", "stop_kind"]


def explain_stop(message: str, info: InfoResponse | None, window: float) -> str:
    """Add why a machine stopped by itself when its provider can't tell: the
    last ``/v1/info`` shows that its idle timeout or maximum lifetime was
    due within ``window`` seconds. (A Google Cloud VM's console, which has
    the reason, is cleared when the VM powers off.) With jobs running, the
    idle timeout was due after Orange had been silent for it twice: the
    machine cancels the jobs, then stops when idle."""
    if info is None or ":" in message:  # no info, or the reason is known
        return message
    silent = None
    if info.idle_timeout_seconds and (info.jobs_running or info.jobs_queued):
        silent = 2 * info.idle_timeout_seconds
    reasons = [
        (info.idle_time_left_seconds, "it was idle for longer than the idle timeout"),
        (silent, "Orange hadn't been in touch for longer than its idle timeout"),
        (info.lifetime_left_seconds, "its maximum lifetime ended"),
    ]
    due = [(left, why) for left, why in reasons if left is not None and left <= window]
    return f"The machine stopped: {min(due)[1]}." if due else message


def stop_kind(message: str) -> Literal["idle", "lifetime", "other"]:
    """The kind of stop that ``message`` tells the user about: one of
    :func:`explain_stop`, or a provider's (they use the same words)."""
    if "idle timeout" in message:
        return "idle"
    return "lifetime" if "maximum lifetime" in message else "other"
