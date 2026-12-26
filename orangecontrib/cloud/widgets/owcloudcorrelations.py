"""Cloud Correlations: how much the numeric columns of a cloud table depend on each other,
computed on all its rows.

The options and the outputs are those of Orange's Correlations: Pearson's or Spearman's
correlation, all pairs of columns or those with one of them, and the column's mean for
missing values or only the rows with both values. The machine compares all pairs in one
``correlations`` job and sorts them (:class:`~orangecontrib.cloud.protocol.correlations.
Correlations`), where Orange computes one pair after the other in an order that a heuristic
gives. The list is a model of its arrays, without Orange's items for each cell, so it shows
a million pairs at once.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from AnyQt.QtCore import QAbstractTableModel, QModelIndex, QSize, Qt
from AnyQt.QtGui import QColor
from AnyQt.QtWidgets import QHeaderView, QLineEdit, QTableView
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.widgets import gui
from Orange.widgets.settings import ContextSetting, Setting
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import AttributeList, Msg, Output

from orangecontrib.cloud.protocol.correlations import Correlations, numeric_columns
from orangecontrib.cloud.protocol.jobs import CorrelationsParams, JobKind
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import OWCloudViewer, ViewerResult

__all__ = ["OWCloudCorrelations", "PairsModel"]

METHODS = ["pearson", "spearman"]
METHOD_NAMES = ["Pearson correlation", "Spearman correlation"]
ALL = "(All combinations)"
#: The colours of the bars, as in Orange.
NEGATIVE_COLOR, POSITIVE_COLOR = QColor(70, 190, 250), QColor(170, 242, 43)
#: The most names of columns in a message.
MAX_NAMES = 5


class PairsModel(QAbstractTableModel):
    """The list of correlations, a row for each pair: the correlation with a bar, and the
    names of the two columns with a colon between them."""

    def __init__(self, parent: Any = None):
        super().__init__(parent)
        self.found: Correlations | None = None
        self._names: dict[int, str] = {}
        self._text = ""
        #: The pairs that are shown, as places in ``found``.
        self.rows = np.zeros(0, dtype=int)

    def show(self, found: Correlations | None, domain: Domain | None = None) -> None:
        """List the pairs of ``found``, columns of ``domain``, or none."""
        self.beginResetModel()
        self.found, self._names = found, {}
        if found is not None:
            columns = np.unique(np.concatenate([found.first, found.second])).tolist()
            self._names = {i: domain[i].name for i in columns}
        self._choose_rows()
        self.endResetModel()

    def filter(self, text: str) -> None:
        """Show only the pairs with ``text`` in one of the names."""
        self.beginResetModel()
        self._text = text.casefold()
        self._choose_rows()
        self.endResetModel()

    def _choose_rows(self) -> None:
        if self.found is None or not self._text:
            self.rows = np.arange(0 if self.found is None else len(self.found))
            return
        chosen = [i for i, name in self._names.items() if self._text in name.casefold()]
        first, second = (np.isin(i, chosen) for i in (self.found.first, self.found.second))
        self.rows = np.flatnonzero(first | second)

    def pair(self, row: int) -> tuple[int, int]:
        """The columns of a shown row, as indices into the domain."""
        place = self.rows[row]
        return int(self.found.first[place]), int(self.found.second[place])

    def names_of(self, columns: np.ndarray) -> np.ndarray:
        """The names of columns of ``found``, given as indices into the domain."""
        different, places = np.unique(columns, return_inverse=True)
        return np.array([self._names[i] for i in different.tolist()], dtype=object)[places]

    def has(self, columns: list[int]) -> bool:
        """Whether there is a pair of these columns, shown or not."""
        if self.found is None or len(columns) != 2:
            return False
        first, second = self.found.first, self.found.second
        return bool((np.isin(first, columns) & np.isin(second, columns)).any())

    def row_of(self, columns: list[int]) -> int | None:
        """Where the pair of these columns is shown, if it is."""
        if self.found is None or len(columns) != 2:
            return None
        first, second = self.found.first[self.rows], self.found.second[self.rows]
        rows = np.flatnonzero(np.isin(first, columns) & np.isin(second, columns))
        return int(rows[0]) if len(rows) else None

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        """How many pairs are shown."""
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: B008
        """The correlation, a name, the colon and the other name."""
        return 0 if parent.isValid() else 4

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """What a cell shows."""
        if not index.isValid():
            return None
        if index.column():
            return self._of_name(index, role)
        r = float(self.found.correlation[self.rows[index.row()]])
        if role == Qt.ItemDataRole.DisplayRole:
            return "N/A" if np.isnan(r) else f"{r:+.3f}"
        if np.isnan(r):
            return None
        if role == gui.TableBarItem.BarRole:
            return abs(r)
        if role == gui.TableBarItem.BarColorRole:
            return NEGATIVE_COLOR if r < 0 else POSITIVE_COLOR
        return None

    def _of_name(self, index: QModelIndex, role: int) -> Any:
        column, align = index.column(), Qt.AlignmentFlag
        if role == Qt.ItemDataRole.TextAlignmentRole:
            sides = {1: align.AlignRight, 2: align.AlignHCenter, 3: align.AlignLeft}
            return sides[column] | align.AlignVCenter
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if column == 2:
                return ":" if role == Qt.ItemDataRole.DisplayRole else None
            return self._names[self.pair(index.row())[column // 2]]
        return None


class OWCloudCorrelations(OWCloudViewer):
    """The correlations between the numeric columns of a cloud table, on all its rows."""

    name = "Cloud Correlations"
    description = "Pairwise correlations of a cloud table's numeric columns, on all its rows."
    icon = "icons/CloudCorrelations.svg"
    category = sections.UNSUPERVISED
    priority = 1106
    keywords = "cloud, correlations, pearson, spearman"

    class Outputs:
        data = Output("Data", Table, doc="The cloud table, unchanged.")
        features = Output("Features", AttributeList, doc="The columns of the selected pair.")
        correlations = Output(
            "Correlations", Table, dynamic=False, doc="A row for each pair: a local table."
        )

    class Error(OWCloudViewer.Error):
        not_enough_vars = Msg("At least two numeric features are needed.")

    class Information(OWCloudViewer.Information):
        removed_cons_feat = Msg("Constant features have been removed: {}.")
        strongest = Msg(
            "The list and the Correlations output have the {:,} strongest of {:,} "
            "correlations. Choose a feature to see all of its correlations."
        )
        undefined = Msg(
            "{:,} pairs have no correlation (N/A). Fewer than two rows have values in both "
            "features, or one feature is constant in these rows or has infinite values."
        )

    want_main_area = False
    want_control_area = True

    correlation_type: int = Setting(0)
    impute_missing: bool = Setting(True)
    feature = ContextSetting(None)
    selection = ContextSetting([])

    def __init__(self):
        super().__init__()
        box = gui.vBox(self.controlArea, "Correlations")
        gui.comboBox(
            box, self, "correlation_type", items=METHOD_NAMES,
            orientation=Qt.Orientation.Horizontal, callback=self.refresh,
        )  # fmt: skip
        self.feature_model = model = DomainModel(
            order=(DomainModel.CLASSES, DomainModel.METAS, DomainModel.ATTRIBUTES),
            separators=False,
            placeholder=ALL,
            valid_types=ContinuousVariable,
        )
        self._column_models["feature"] = model
        gui.comboBox(box, self, "feature", model=model, callback=self.refresh, searchable=True)
        gui.checkBox(
            box, self, "impute_missing", "Impute missing values", callback=self.refresh,
            tooltip="Replace missing values with means;\nif disabled, rows with missing values "
            "for the corresponding variables are ignored",
        )  # fmt: skip
        gui.separator(box)
        self.filter = QLineEdit(placeholderText="Filter ...")
        self.filter.textChanged.connect(self._filter_changed)
        box.layout().addWidget(self.filter)
        self.pairs_model = PairsModel(self)
        self.table = QTableView(
            selectionBehavior=QTableView.SelectionBehavior.SelectRows,
            selectionMode=QTableView.SelectionMode.SingleSelection,
            editTriggers=QTableView.EditTrigger.NoEditTriggers,
            showGrid=False,
        )
        self.table.setItemDelegate(gui.TableBarItem())
        self.table.setModel(self.pairs_model)
        header = self.table.horizontalHeader()
        header.hide()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        box.layout().addWidget(self.table)

    @staticmethod
    def sizeHint() -> QSize:
        """As high as is useful for a list."""
        return QSize(400, 600)

    # ------------------------------------------------------------------
    # From the machine

    def clear_view(self) -> None:
        self.selection = []

    def choose_columns(self, domain: Domain) -> None:
        """At first the pairs with a numeric target, as in Orange."""
        if domain.has_continuous_class:
            self.feature = domain.class_var

    def refresh(self) -> None:
        """Compute the correlations with the present options."""
        self.result, self.up_to_date = None, False
        self.replot()
        data = self.data
        enough = data is not None and len(numeric_columns(data.domain)) > 1
        self.Error.not_enough_vars(shown=data is not None and not enough)
        if not enough:
            self.show_nothing()
            return
        params = CorrelationsParams(
            method=METHODS[self.correlation_type],
            impute=self.impute_missing,
            feature=None if self.feature is None else data.domain.index(self.feature),
        )

        def work(task: CloudTask) -> ViewerResult:
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            inputs = {"data": table_id}
            found = task.job_object(
                JobKind.CORRELATIONS, inputs, params.model_dump(), "correlations"
            )
            return ViewerResult(info, {"correlations": found})

        self.fetch(work, lambda _: self.replot())

    @property
    def found(self) -> Correlations | None:
        """The correlations that are shown."""
        return None if self.result is None else self.result.stats["correlations"]

    def replot(self) -> None:
        """List the correlations."""
        found, domain = self.found, None if self.data is None else self.data.domain
        self.pairs_model.show(found, domain)
        constant = () if found is None else [domain[i].name for i in found.constant]
        names = ", ".join(constant[:MAX_NAMES])
        if len(constant) > MAX_NAMES:
            names += f" and {len(constant) - MAX_NAMES:,} more"
        self.Information.removed_cons_feat(names, shown=bool(constant))
        cut = found is not None and len(found) < found.n_pairs
        self.Information.strongest(*(len(found), found.n_pairs) if cut else (0, 0), shown=cut)
        undefined = 0 if found is None else found.n_undefined
        self.Information.undefined(undefined, shown=undefined > 0)
        self._choose_pair()
        self._select_pair()

    # ------------------------------------------------------------------
    # The selected pair

    def _filter_changed(self, text: str) -> None:
        self.pairs_model.filter(text)
        if self._choose_pair():
            self._send_features()
        self._select_pair()

    def _choose_pair(self) -> bool:
        """Choose the first pair in the list if the chosen one isn't among the correlations,
        or none if the filter hides them all. Whether that changed something."""
        model, before = self.pairs_model, self.selection
        if self.found is None or model.has(self._selected_columns()):
            return False
        domain = self.data.domain
        self.selection = [domain[i] for i in model.pair(0)] if model.rowCount() else []
        return self.selection != before

    def _select_pair(self) -> None:
        """Select the chosen pair in the list again, if it is there."""
        row = self._selected_row()
        if row is not None:
            self.table.selectRow(row)
            self.table.scrollTo(self.pairs_model.index(row, 0))

    def _selected_row(self) -> int | None:
        return self.pairs_model.row_of(self._selected_columns())

    def _selected_columns(self) -> list[int]:
        """The chosen pair, as indices into the domain."""
        domain = None if self.data is None else self.data.domain
        return [] if domain is None else [domain.index(v) for v in self.selection if v in domain]

    def _selection_changed(self) -> None:
        """The user selected a pair."""
        rows = self.table.selectionModel().selectedRows()
        pair = [self.data.domain[i] for i in self.pairs_model.pair(rows[0].row())] if rows else []
        if pair and pair != self.selection:
            self.selection = pair
            self._send_features()

    # ------------------------------------------------------------------
    # Outputs

    def send_results(self) -> None:
        """Send the table, the selected pair and all correlations."""
        self.Outputs.data.send(self.data)
        self._send_features()
        self.Outputs.correlations.send(None if self.found is None else self._table())

    def _send_features(self) -> None:
        chosen = self.found is not None and self.selection
        self.Outputs.features.send(AttributeList(self.selection) if chosen else None)

    def _table(self) -> Table:
        """The correlations as Orange's widget gives them."""
        found = self.found
        numbers = [ContinuousVariable(name) for name in ("Correlation", "uncorrected p", "FDR")]
        domain = Domain(numbers, metas=[StringVariable(f"Feature {i}") for i in (1, 2)])
        names = [self.pairs_model.names_of(columns) for columns in (found.first, found.second)]
        table = Table.from_numpy(
            domain,
            np.column_stack([found.correlation, found.p_value, found.fdr]),
            metas=np.column_stack(names),
        )
        table.name = "Correlations"
        return table

    def send_report(self) -> None:
        """Report the options and the first pairs of the list."""
        if self.data is None:
            return
        self.report_items((
            ("Feature", ALL if self.feature is None else self.feature.name),
            ("Missing values", "replaced with means" if self.impute_missing else "ignored"),
        ))  # fmt: skip
        self.report_table(METHOD_NAMES[self.correlation_type], self.table)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudCorrelations).run()
