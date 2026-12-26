"""The base class of the Cloud viewers.

A viewer gets a cloud table (a ``RemoteTable``) and shows statistics that
the machine computes on all its rows (``POST /v1/tables/{id}/stats``), never
anything computed on this computer from the placeholder row. In the worker
thread it resolves the table (the machine replays recorded steps, if any)
and asks for the statistics; the GUI thread draws them.

Writing a viewer: its choices of columns, the statistics it needs, and how it
draws them (:mod:`.plots` has what plots share)::

    class OWCloudSomething(OWCloudViewer):
        name = "Cloud Something"
        var = ContextSetting(None)
        group = ContextSetting(None)

        def __init__(self):
            super().__init__()
            box = gui.vBox(self.controlArea, "Columns")
            self.var_model = DomainModel(valid_types=ContinuousVariable)
            self.add_column_choice(box, "var", self.var_model)
            self.add_group_choice(box, "group", "Split by")
            self.plot = MousePlot()
            self.mainArea.layout().addWidget(self.plot)

        def choose_columns(self, domain):  # for a new cloud table
            self.var = first_column(domain, self.var_model)

        def refresh(self):  # ask the machine for what the view shows
            if self.data is None or self.var is None:
                return
            domain = self.data.domain
            request = StatsRequest(kind=StatsKind.QUANTILES, columns=[domain.index(self.var)],
                                   group_by=column_index(domain, self.group))
            self.fetch_stats({"stats": request}, lambda _: self.replot())

        def replot(self):  # draw self.result; nothing without one
            self.plot.clear()
            if self.result is not None:
                ...  # self.result.column("stats"), self.result.info.n_rows

The base class takes the Data input (:meth:`OWCloudViewer.set_data`) and
starts the status line with "From all N rows.". A viewer whose selection goes
on as cloud tables subclasses ``OWCloudSelectionViewer`` (:mod:`.selection`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QWidget
from Orange.data import DiscreteVariable, Domain, Table, Variable
from Orange.widgets import gui
from Orange.widgets.settings import DomainContextHandler
from Orange.widgets.utils.itemmodels import DomainModel
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.data.remote_table import LOCAL_DATA, is_cloud_table
from orangecontrib.cloud.protocol.tables import MAX_PAGE_ROWS, StatsRequest, TableInfo
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = [
    "OWCloudViewer",
    "TwoInputFeatures",
    "ViewerResult",
    "all_rows",
    "column_index",
    "first_column",
]


@dataclass
class ViewerResult:
    """What a viewer gets back from the machine."""

    info: TableInfo  #: the resolved table (``n_rows`` is the number of all rows)
    stats: dict[str, Any] = field(default_factory=dict)  #: answers, by request name
    #: All rows, when asked for and the table has at most that many.
    rows: Table | None = None

    def column(self, name: str) -> dict[str, Any]:
        """The answer to the request ``name`` for its only column."""
        return next(iter(self.stats[name]["columns"].values()))


def column_index(domain: Domain, var: Any) -> int | None:
    """The variable's index in the domain, as the stats requests take it."""
    return None if var is None else domain.index(var)


def first_column(domain: Domain, model: DomainModel) -> Variable | None:
    """The column of ``model`` to show first: the first one after the targets,
    which it lists first; a target if there is no other."""
    return model[min(len(domain.class_vars), len(model) - 1)] if model else None


def all_rows(task: CloudTask, table_id: str, n_rows: int) -> Table:
    """The ``n_rows`` rows of a small table on the machine."""
    pages = []
    for start in range(0, max(1, n_rows), MAX_PAGE_ROWS):
        pages.append(task.client.table_rows(table_id, start, min(start + MAX_PAGE_ROWS, n_rows)))
    return pages[0] if len(pages) == 1 else Table.concatenate(pages)


class ColumnsContextHandler(DomainContextHandler):
    """Remembers the chosen columns for tables with the same ones, as Orange does, but only
    of the choices that had something to offer: else a table without numeric columns, say,
    would leave its empty choice to the next table that has some."""

    def settings_from_widget(self, widget: OWCloudViewer, *args: Any) -> None:
        """Take the chosen columns into the open context."""
        super().settings_from_widget(widget, *args)
        if widget.current_context is not None:
            for name in widget.nothing_to_choose():
                widget.current_context.values.pop(name, None)

    def settings_to_widget(self, widget: OWCloudViewer, *args: Any) -> None:
        """Choose the open context's columns. One that an earlier version saved may have an
        empty choice where there must be a column: then the first one stays chosen."""
        first = {name: getattr(widget, name) for name in widget.columns_needed()}
        super().settings_to_widget(widget, *args)
        for name, column in first.items():
            if getattr(widget, name) is None:
                setattr(widget, name, column)


class OWCloudViewer(OWCloudBaseWidget, openclass=True):
    """Base class of the Cloud viewers (see the module's documentation)."""

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")

    class Error(OWCloudBaseWidget.Error):
        too_many_groups = Msg(
            "'{}' has {:,} values, and at most {:,} groups can be drawn. "
            "Choose another column, or merge its rare values with Cloud Categories."
        )

    settingsHandler = ColumnsContextHandler()

    def __init__(self):
        super().__init__()
        #: The cloud table; ``None`` for no data or local data.
        self.data: Table | None = None
        #: The last result, ``None`` until it arrives.
        self.result: ViewerResult | None = None
        #: Whether the last result is for the current choices: not while the
        #: machine computes the next one, or after that failed.
        self.up_to_date = False
        #: The settings that hold the chosen columns, and the columns to choose from.
        self._column_models: dict[str, DomainModel] = {}
        self._group_setting: str | None = None

    # ------------------------------------------------------------------
    # The choices of columns

    def add_column_choice(
        self,
        box: QWidget,
        name: str,
        model: DomainModel,
        label: str | None = None,
        callback: Callable[[], None] | None = None,
    ) -> None:
        """Add a combo box for the setting ``name`` (a ``ContextSetting``) with
        the columns of ``model``. New data fills the model and clears the
        setting (:meth:`choose_columns` chooses the first column), and a
        choice refreshes the view, or calls ``callback``."""
        gui.comboBox(
            box, self, name, label=label, orientation=Qt.Orientation.Horizontal,
            model=model, callback=callback or self.refresh,
        )  # fmt: skip
        self._column_models[name] = model

    def add_group_choice(
        self,
        box: QWidget,
        name: str,
        label: str | None = None,
        none: str = "None",
        callback: Callable[[], None] | None = None,
    ) -> None:
        """Add a combo box for the setting ``name`` with the categorical column
        that splits or colours the view, or ``none``. New data chooses its
        categorical target."""
        model = DomainModel(placeholder=none, valid_types=DiscreteVariable)
        self.add_column_choice(box, name, model, label, callback)
        self._group_setting = name

    def nothing_to_choose(self) -> list[str]:
        """The settings for chosen columns for which the table has none. Extend it for
        choices without :meth:`add_column_choice`."""
        nothing = (None, DomainModel.Separator)
        return [
            name
            for name, model in self._column_models.items()
            if all(any(item is none for none in nothing) for item in model)
        ]

    def columns_needed(self) -> list[str]:
        """The settings that always have a column if the table has one to choose."""
        return [
            name
            for name, model in self._column_models.items()
            if len(model) and all(item is not None for item in model)
        ]

    # ------------------------------------------------------------------
    # Input

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input: choose the columns to show (the user's, when
        the workflow has them for this data) and ask for the statistics."""
        self.closeContext()
        self.clear_view()
        for name in self._column_models:
            setattr(self, name, None)
        domain = data.domain if self.set_cloud_data(data) else None
        for model in self._column_models.values():
            model.set_domain(domain)
        if domain is not None:
            if self._group_setting is not None and domain.has_discrete_class:
                setattr(self, self._group_setting, domain.class_var)
            self.choose_columns(domain)
            self.openContext(domain)
        self.replot()
        self.send_results()
        self.refresh()

    def set_cloud_data(self, data: Table | None) -> bool:
        """Take a new input. Returns whether it's a cloud table; for local
        data it shows an error."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.too_many_groups.clear()
        self._set_cloud_status("")
        self.result, self.up_to_date = None, False
        self.data = data if is_cloud_table(data) else None
        if data is not None and self.data is None:
            self._show_error(self.Error.cloud_error, LOCAL_DATA)
        return self.data is not None

    def clear_view(self) -> None:
        """Forget what the viewer keeps of the last input besides the chosen
        columns and the result. Override, e.g. to clear a selection."""

    def choose_columns(self, domain: Domain) -> None:
        """Choose the columns to show first of a new cloud table. Override."""

    def refresh(self) -> None:
        """Ask the machine for what the viewer shows. Override."""

    def replot(self) -> None:
        """Draw the last result with the current options, or nothing without
        one. Override."""

    def redraw(self) -> None:
        """Draw the last result with changed options, unless another result,
        for other choices, is on its way."""
        if self.up_to_date:
            self.replot()

    def show_nothing(self) -> None:
        """Clear the view and the outputs: what is chosen can't be shown."""
        self.cancel()
        self.result, self.up_to_date = None, False
        self._set_cloud_status("")
        self.replot()
        self.send_results()

    def refuse_groups(self, var: Variable | None, most: int) -> bool:
        """Whether the column ``var`` has more than ``most`` values, too many for a
        plot with something for each of them. It then shows an error, and nothing else."""
        n_groups = 0 if var is None else len(var.values)
        refused = n_groups > most
        self.Error.too_many_groups(var, n_groups, most, shown=refused)
        if refused:
            self.show_nothing()
        return refused

    def send_results(self) -> None:
        """Send the outputs made from the last result, or clear them without
        one: for new data, and after each result. Override."""

    def fetch_stats(
        self,
        requests: Mapping[str, StatsRequest],
        on_done: Callable[[ViewerResult], None],
        *,
        rows_up_to: int = 0,
    ) -> bool:
        """Compute ``requests`` on all rows of the cloud table, off the GUI
        thread, and pass the :class:`ViewerResult` to ``on_done``. With
        ``rows_up_to``, a table with at most that many rows also comes
        whole. Returns False without a cloud table or a machine."""
        data, requests = self.data, dict(requests)

        def work(task: CloudTask) -> ViewerResult:
            task.set_status("Computing on all rows on the machine")
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            stats = {name: task.client.stats(table_id, r) for name, r in requests.items()}
            rows = None
            if 0 < info.n_rows <= rows_up_to:
                task.set_status("Fetching the rows")
                rows = all_rows(task, table_id, info.n_rows)
            return ViewerResult(info, stats, rows)

        return self.fetch(work, on_done)

    def fetch(
        self, work: Callable[[CloudTask], ViewerResult], on_done: Callable[[ViewerResult], None]
    ) -> bool:
        """Get the view's result with ``work(task)``, off the GUI thread, and pass it to
        ``on_done``: :meth:`fetch_stats` for a viewer that shows something else than
        statistics, such as a table that a recipe makes. Returns False without a cloud
        table or a machine."""
        if self.data is None:
            return False
        self.up_to_date = False

        def done(result: ViewerResult) -> None:
            self.result, self.up_to_date = result, True
            rows = result.info.n_rows
            self._set_cloud_status(f"From all {rows:,} rows. {self.cloud_status}")
            on_done(result)
            self.send_results()

        return self.run_cloud(work, on_done=done)

    def drop_results(self) -> None:
        """Draw and send nothing: the last result was for other choices."""
        self.result, self.up_to_date = None, False
        self.replot()
        self.send_results()

    def still_used(self) -> set[str]:
        """Nothing: what the viewers' jobs answer is deleted once it is here. Override in one
        whose job leaves something on the machine."""
        return set()

    def on_cloud_connected(self) -> None:
        """Refresh a view that waited for the machine."""
        if self.waits_for_machine and self.data is not None:
            self.refresh()


class TwoInputFeatures:
    """A mixin for a viewer that shows two columns, ``attr_x`` and ``attr_y``, chosen in the
    box ``attr_box`` or by the input Features, such as Cloud Correlations' selected pair. The
    viewer has the input, the warning ``no_input_features``, and calls
    :meth:`use_input_features` in ``refresh``."""

    #: What the Features input got; nothing: the user chooses the columns.
    input_features: list[Variable] | None = None

    def use_input_features(self) -> bool:
        """Show the first two of the Features input's columns that the table has, if any.
        Returns whether they are others than before."""
        self.Warning.no_input_features.clear()
        self.attr_box.setEnabled(True)
        if self.data is None or not self.input_features:
            return False
        known = self._column_models["attr_x"]
        columns = [var for var in self.input_features if var in known]
        if not columns:
            self.Warning.no_input_features()
            return False
        self.attr_box.setEnabled(False)
        before = [self.attr_x, self.attr_y]
        self.attr_x, self.attr_y = (columns * 2)[:2]
        return before != [self.attr_x, self.attr_y]
