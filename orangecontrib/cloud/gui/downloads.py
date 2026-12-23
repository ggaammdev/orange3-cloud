"""Downloads to this computer: how large they may be before a widget asks, and
the question."""

from __future__ import annotations

import os
import sys

from AnyQt.QtWidgets import QMessageBox, QWidget

__all__ = [
    "CONFIRM_DOWNLOAD_BYTES",
    "computer_memory",
    "confirm_download",
    "large_table_bytes",
]

#: Larger downloads don't start by themselves, and models and evaluation
#: results ask the user first.
CONFIRM_DOWNLOAD_BYTES = 100 * 1024**2

#: A table is large for this computer above this share of its memory: Orange's
#: widgets make several copies of the data they work on.
LARGE_SHARE = 1 / 8


def computer_memory() -> int | None:
    """The memory of this computer (``None``: unknown)."""
    if sys.platform == "win32":
        import ctypes

        kilobytes = ctypes.c_ulonglong(0)
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes))
        return kilobytes.value * 1024 or None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return None


def large_table_bytes() -> int:
    """Above how many bytes in memory a table is large for this computer."""
    memory = computer_memory()
    return CONFIRM_DOWNLOAD_BYTES if memory is None else int(memory * LARGE_SHARE)


def confirm_download(parent: QWidget, title: str, text: str) -> bool:
    """Ask before a large download."""
    answer = QMessageBox.question(
        parent,
        title,
        f"{text}\n\nDownload to this computer?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes
