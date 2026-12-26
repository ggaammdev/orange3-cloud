"""Cloud Data Info: what a cloud table is: its size, its columns, its missing values, its
memory on the machine, where it came from and the steps since then.

Its counterpart in Orange is Data Info. The columns are known here; the machine counts
the missing values on all rows (the ``missing`` statistics) and knows the rest
(``TableInfo``). Orange's widget counts the missing texts of a table with several text
columns more than once; this one doesn't, and its numbers are those of Cloud Feature
Statistics.
"""

from __future__ import annotations

import html
import re
import textwrap
from collections.abc import Iterable, Mapping

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QLabel
from Orange.data import Domain, Variable
from Orange.widgets import gui
from Orange.widgets.utils.widgetpreview import WidgetPreview

from orangecontrib.cloud.client.providers.uploads import UPLOAD_FOLDER
from orangecontrib.cloud.data.estimate import format_bytes
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest, TableInfo
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.viewer import OWCloudViewer

__all__ = [
    "OWCloudDataInfo",
    "column_counts",
    "missing_text",
    "source_text",
    "step_text",
    "target_text",
]

#: Steps that are listed; of more, the first and the last ones.
STEPS_SHOWN = 12
#: Characters in a line, as in Orange, and of a value in all.
LINE, LONGEST = 60, 600

#: The widget that a line of the machine's ``history`` comes from: by the recipe's class
#: (``preprocess: Sample``), or by the job's kind (``job: kmeans``).
WIDGET_NAMES = {
    "AggregatedColumn": "Cloud Aggregate Columns",
    "AnnotatedRows": "All rows, with a selection's column",
    "ByDataIndex": "Cloud Select by Data Index",
    "ColumnCategories": "Cloud Categories",
    "CommunityColumn": "Cloud Louvain Clustering",
    "ComponentColumns": "Cloud PCA: components",
    "Concatenate": "Cloud Concatenate",
    "CreateClass": "Cloud Create Class",
    "CreatedInstance": "Cloud Create Instance: the row",
    "DensityColumns": "Cloud DBSCAN",
    "DiscretizeColumns": "Cloud Discretize",
    "EmbeddingColumns": "Cloud Manifold Learning",
    "MapRows": "Cloud Self-Organizing Map",
    "GroupBy": "Cloud Group By",
    "GroupedData": "Cloud Pivot Table: grouped data",
    "ImputeColumns": "Cloud Impute",
    "Melt": "Cloud Melt",
    "MergeData": "Cloud Merge Data",
    "NeighborRows": "Cloud Neighbors",
    "OutlierColumns": "Cloud Outliers",
    "OutlierRows": "Cloud Outliers: the outliers, or the inliers",
    "PivotTable": "Cloud Pivot Table",
    "ProjectedColumns": "Coordinates of a projection",
    "Remove": "Cloud Purge Domain",
    "Sample": "Cloud Data Sampler",
    "SilhouetteColumn": "Cloud Silhouette Plot: silhouettes",
    "RowsInOrder": "Selected rows",
    "SelectedRows": "Selected rows",
    "ShuffledValues": "Cloud Randomize",
    "SplitColumn": "Cloud Split",
    "TemplateColumns": "Apply Domain",
    "Transpose": "Cloud Transpose",
    "UniqueRows": "Cloud Unique",
    "VennColumns": "Cloud Venn Diagram",
    "VennRows": "Cloud Venn Diagram",
    "WithInstance": "Cloud Create Instance",
    "WithoutTotals": "Cloud Pivot Table: without totals",
    "hclust": "Cloud Hierarchical Clustering",
    "kmeans": "Cloud k-Means",
    "mds": "Cloud MDS",
    "predict": "Cloud Predictions",
    "tsne": "Cloud t-SNE",
}


def _number(n: int, one: str, more: str | None = None) -> str:
    """E.g. "1 row" or "1,000 rows"."""
    return f"{n:,} {one if n == 1 else more or one + 's'}"


def _counts(variables: Iterable[Variable]) -> tuple[int, int, int]:
    """How many are categorical, numeric (also times) and text."""
    variables = list(variables)
    return (
        sum(var.is_discrete for var in variables),
        sum(var.is_continuous for var in variables),
        sum(var.is_string for var in variables),
    )


def column_counts(variables: Iterable[Variable]) -> str:
    """E.g. "7 categorical, 6 numeric"; "" for no columns."""
    counted = zip(_counts(variables), ("categorical", "numeric", "text"), strict=True)
    return ", ".join(f"{count:,} {name}" for count, name in counted if count)


def target_text(domain: Domain) -> str:
    """The targets, in the words of Orange's Data Info; "" without any."""
    target = domain.class_var
    if target is not None:
        if target.is_continuous:
            return "numeric target variable"
        return f"categorical outcome with {_number(len(target.values), 'class', 'classes')}"
    categorical, numeric, _ = _counts(domain.class_vars)
    if not (categorical and numeric):
        n, name = (categorical, "categorical") if categorical else (numeric, "numeric")
        return _number(n, f"{name} target") if n else ""
    return f"multi-target data, {column_counts(domain.class_vars)}"


def missing_text(parts: Mapping[str, Mapping[str, int]]) -> str:
    """The missing values in each part of the table, and their share."""
    texts = []
    for name, label in (
        ("attributes", "features"),
        ("class_vars", "targets"),
        ("metas", "meta variables"),
    ):
        missing, cells = parts[name]["missing"], parts[name]["cells"]
        if missing:
            texts.append(f"{missing:,} ({missing / cells:.1%}) in {label}")
    return ", ".join(texts) or "none"


def step_text(step: str) -> str:
    """A line of the machine's ``history`` in the user's words."""
    kind, _, what = step.partition(": ")
    if kind == "transform":  # of Orange's widgets, such as Select Columns
        return f"Columns changed: {what}"
    if kind == "filter":
        return "Rows filtered"
    if what in WIDGET_NAMES:
        return WIDGET_NAMES[what]
    return f"Cloud Preprocess: {what}" if kind == "preprocess" else step


def _steps_text(history: list[str]) -> list[str]:
    """A line for each step."""
    steps = [f"{i}. {step_text(step)}" for i, step in enumerate(history, 1)]
    if len(steps) <= STEPS_SHOWN:
        return steps or ["none"]
    half = STEPS_SHOWN // 2
    return [*steps[:half], f"… {len(steps) - 2 * half:,} more …", *steps[-half:]]


def source_text(info: TableInfo) -> str:
    """Where the values came from: an address, or words for the machine's names. Files
    from this computer reach a cloud machine through the add-on's storage."""
    if re.search(rf"/{UPLOAD_FOLDER}[0-9a-f]{{16}}/[^/]+$", info.origin):
        return "this computer"
    kind = info.origin.partition(":")[0]
    others = {"upload": "this computer", "table": "another table", "job": "a job on the machine"}
    return others.get(kind, info.origin)


def _as_html(rows: Mapping[str, str | list[str]]) -> str:
    def lines(value: str | list[str]) -> str:
        texts = [value] if isinstance(value, str) else value
        wrapped = [line for text in texts for line in textwrap.wrap(text, LINE) or [""]]
        return "<br/>".join(html.escape(line) for line in wrapped)

    style = (
        "<style>th { text-align: right; vertical-align: top; }"
        "th, td { padding-top: 4px; line-height: 125%}</style>"
    )
    cells = "".join(
        f"<tr><th>{html.escape(label)}: </th><td>{lines(value)}</td></tr>"
        for label, value in rows.items()
    )
    return f"{style}<table>{cells}</table>"


class OWCloudDataInfo(OWCloudViewer):
    """Show what a cloud table is."""

    name = "Cloud Data Info"
    description = "Display basic information about a cloud table, from all its rows."
    icon = "icons/CloudDataInfo.svg"
    category = sections.DATA
    priority = 80
    keywords = "cloud data info, information, inspect, memory, source, steps, missing"
    want_main_area = False
    resizing_enabled = False

    def __init__(self):
        super().__init__()
        #: What is shown, as in Orange's widget.
        self.data_desc: dict[str, str | list[str]] = {}
        self.data_attrs: dict[str, str] = {}
        self.description = self._label("Data table properties")
        self.attributes = self._label("Additional attributes")
        self.replot()

    def _label(self, title: str) -> QLabel:
        label = gui.widgetLabel(gui.vBox(self.controlArea, box=title))
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def refresh(self) -> None:
        """Ask the machine about the table."""
        request = StatsRequest(kind=StatsKind.MISSING)
        self.fetch_stats({"missing": request}, lambda _: self.replot())

    def replot(self) -> None:
        """Show what is known: the columns at once, the rest when the machine answers."""
        data = self.data
        self.data_desc = {} if data is None else self._describe()
        attributes = {} if data is None else data.attributes
        self.data_attrs = {
            str(name): textwrap.shorten(str(value), LONGEST) for name, value in attributes.items()
        }
        self.description.setText(_as_html(self.data_desc) if self.data_desc else "No data.")
        self.attributes.parentWidget().setVisible(bool(self.data_attrs))
        self.attributes.setText(_as_html(self.data_attrs))

    def _describe(self) -> dict[str, str | list[str]]:
        data, result = self.data, self.result
        domain = data.domain
        described: dict[str, str | list[str]] = {
            "Name": data.ref.name,
            "Size": _number(len(domain.variables) + len(domain.metas), "column"),
            "Features": column_counts(domain.attributes),
            "Targets": target_text(domain),
            "Metas": column_counts(domain.metas),
        }
        if result is not None:
            info, parts = result.info, result.stats["missing"]["parts"]
            described["Size"] = f"{_number(info.n_rows, 'row')}, {described['Size']}"
            names = {"attributes": "features", "metas": "meta attributes", "class_vars": "targets"}
            if sparse := [label for name, label in names.items() if parts[name]["sparse"]]:
                described["Size"] += f"; sparse {', '.join(sparse)}"
            described["Missing data"] = missing_text(parts)
            described["Memory"] = f"{format_bytes(info.memory_bytes)} on the machine"
            described["Source"] = source_text(info)
            described["Steps"] = _steps_text(info.history)
        return {label: value for label, value in described.items() if value}

    def send_report(self) -> None:
        """Report what is shown."""
        if self.data_desc:
            rows = {
                label: value if isinstance(value, str) else "; ".join(value)
                for label, value in self.data_desc.items()
            }
            self.report_items("Data table properties", rows)
        if self.data_attrs:
            self.report_items("Additional attributes", self.data_attrs)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDataInfo).run()
