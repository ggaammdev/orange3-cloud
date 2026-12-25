"""What the status bar of a widget says about a cloud table on its inputs and outputs.

Orange shows a short summary of each input and output (for a table, its number of rows),
and details in the tooltip and after a click. Its own summary of a table would describe the
placeholder row of a :class:`~orangecontrib.cloud.data.remote_table.RemoteTable`, "1".

``widgets/__init__.py`` imports this module, so that the summary is there for Orange's own
widgets too: Orange imports that package whenever it starts, but the Cloud widgets' modules
only when they are used, and a cloud table can come without them (from a file that Orange's
Save Data pickled).
"""

from __future__ import annotations

from html import escape

from AnyQt.QtCore import Qt
from Orange.data import Table
from Orange.widgets.utils.state_summary import format_summary_details
from orangewidget.utils.signals import PartialSummary, summarize

from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table

__all__ = ["summarize_cloud_table"]

#: The number of rows while it isn't known, as Orange shows it for data still to be computed.
UNKNOWN = "?"
NOT_COUNTED = "in the cloud, number of rows not known yet"


@summarize.register
def summarize_cloud_table(data: RemoteTable) -> PartialSummary:
    """The number of rows on the machine, and the columns. Without a preview, which would
    show the placeholder row."""
    if not is_cloud_table(data):  # it holds ordinary local data
        return summarize.dispatch(Table)(data)
    ref = data.ref
    # A widget may have given the table another name (Edit Domain does).
    name = ref.name if data.name == ref.display_name else data.name
    size = f"{ref.size_text}, in the cloud" if ref.size_text else NOT_COUNTED
    # Of the domain alone: of the table, Orange would count the placeholder's missing values.
    columns = format_summary_details(data.domain, format=Qt.RichText)
    return PartialSummary(
        UNKNOWN if ref.n_rows is None else ref.n_rows,
        f"<nobr><b><u>{escape(name)}</u></b>: {size}</nobr><br/>{columns}",
    )
