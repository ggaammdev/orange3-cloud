"""How long work takes, in words."""

from __future__ import annotations

__all__ = ["rough_duration"]


def rough_duration(seconds: float) -> str:
    """A rough guess of a time as text, such as "about 12 minutes"."""
    minutes = round(seconds / 60)
    if minutes < 2:
        return "about a minute"
    if minutes < 90:
        return f"about {minutes} minutes"
    return f"about {seconds / 3600:,.0f} hours"
