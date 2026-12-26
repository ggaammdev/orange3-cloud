"""What the status bar of a widget says about a cloud table on its inputs and outputs.

Orange shows a short summary of each input and output (for a table, its number of rows),
and details in the tooltip and after a click. Its own summary of a table would describe the
placeholder row of a :class:`~orangecontrib.cloud.data.remote_table.RemoteTable`, "1".

``widgets/__init__.py`` imports this module, so that the summary is there for Orange's own
widgets too: Orange imports that package whenever it starts, but the Cloud widgets' modules
only when they are used, and a cloud table can come without them (from a file that Orange's
Save Data pickled).

After a filter, nobody knows the number of rows until the machine applies it. A Cloud widget
that has the machine do that shows the number then (:func:`show_counted_rows`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from html import escape

from AnyQt.QtCore import Qt
from Orange.data import Table
from Orange.widgets.utils.state_summary import format_summary_details
from orangewidget.utils.signals import PartialSummary, WidgetSignalsMixin, summarize

from orangecontrib.cloud.data.remote_table import CloudRef, RemoteTable, is_cloud_table

__all__ = ["CloudTableSummary", "show_counted_rows", "summarize_cloud_table"]

#: The number of rows while it isn't known, as Orange shows it for data still to be computed.
UNKNOWN = "?"
NOT_COUNTED = "in the cloud, number of rows not known yet"


class CloudTableSummary(PartialSummary):
    """The summary of a cloud table, which can get the number of rows later."""

    ref: CloudRef
    title: str
    columns: str

    @classmethod
    def of(cls, ref: CloudRef, title: str, columns: str) -> CloudTableSummary:
        """The summary of the table ``ref``, with the texts for its name and its columns."""
        size = f"{ref.size_text}, in the cloud" if ref.size_text else NOT_COUNTED
        summary = cls(
            UNKNOWN if ref.n_rows is None else ref.n_rows,
            f"<nobr><b><u>{escape(title)}</u></b>: {size}</nobr><br/>{columns}",
        )
        summary.ref, summary.title, summary.columns = ref, title, columns
        return summary

    def counted(self, n_rows: int) -> CloudTableSummary:
        """The summary once the number of rows is known."""
        return self.of(replace(self.ref, n_rows=n_rows), self.title, self.columns)


@summarize.register
def summarize_cloud_table(data: RemoteTable) -> PartialSummary:
    """The number of rows on the machine, and the columns. Without a preview, which would
    show the placeholder row."""
    if not is_cloud_table(data):  # it holds ordinary local data
        return summarize.dispatch(Table)(data)
    ref = data.ref
    # A widget may have given the table another name (Edit Domain does).
    title = ref.name if data.name == ref.display_name else data.name
    # Of the domain alone: of the table, Orange would count the placeholder's missing values.
    columns = format_summary_details(data.domain, format=Qt.RichText)
    return CloudTableSummary.of(ref, title, columns)


def show_counted_rows(widget: WidgetSignalsMixin, counted: Iterable[tuple[CloudRef, int]]) -> None:
    """Show the rows that the machine has ``counted`` of cloud tables on the inputs of
    ``widget``, instead of "?"."""
    for ref, n_rows in counted:
        for name, parts in widget.input_summaries.items():
            for key, part in list(parts.items()):
                if isinstance(part, CloudTableSummary) and part.ref is ref:
                    widget.set_partial_input_summary(name, part.counted(n_rows), id=key)
