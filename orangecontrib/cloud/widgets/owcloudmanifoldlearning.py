"""Cloud Manifold Learning: places the rows of a cloud table in a few dimensions, on the machine
and with all its rows.

The methods, their parameters (Orange's own editors) and the output are those of Orange's
Manifold Learning. The machine finds the places in a ``manifold`` job and keeps them; the output
is a recorded step that uses them (:mod:`~orangecontrib.cloud.protocol.recipes.embedding`).

Most methods compare all rows with each other, so their memory grows with the square of the
rows. The widget checks it before the job starts, and names the smallest machine that has
enough, as Cloud Distances does. It says how long a long run takes, and the user can stop it
(:mod:`~orangecontrib.cloud.widgets.finding`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

from AnyQt.QtWidgets import QLabel
from Orange.data import Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting, SettingProvider

# Not its widget class: Orange would register it again, as this module's widget.
from Orange.widgets.unsupervised import owmanifoldlearning
from Orange.widgets.unsupervised.owmanifoldlearning import (
    IsomapParametersEditor,
    LocallyLinearEmbeddingParametersEditor,
    MDSParametersEditor,
    SpectralEmbeddingParametersEditor,
    TSNEParametersEditor,
)
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.client.providers.sizes import DISK_DEFAULT_GB, MachineType
from orangecontrib.cloud.data.cloud_distances import DistancesTooLargeError, check_embedding_memory
from orangecontrib.cloud.data.remote_table import RemoteTable, recorded
from orangecontrib.cloud.gui.machine_size import SizeNeed, size_hints
from orangecontrib.cloud.protocol.jobs import JobKind, ManifoldParams
from orangecontrib.cloud.protocol.recipes.embedding import EmbeddingColumns
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.finding import OWCloudFindingWidget
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudManifoldLearning"]

#: The methods of the job, in the order of Orange's.
METHODS = ("tsne", "mds", "isomap", "lle", "spectral")
#: The job's names for parameters that Orange's editors call otherwise.
NAMES = {"n_iter": "max_iter", "init_type": "initialization", "method": "lle_method"}


class _Request(NamedTuple):
    """What the machine has to do."""

    params: ManifoldParams
    wanted: int  #: the components that the user wants, also if there are fewer features
    name: str  #: of the method
    #: The machines to suggest if this one is too small.
    sizes: list[MachineType]


class _Found(NamedTuple):
    """The output, and the job's object and values."""

    table: RemoteTable
    object_id: str
    machine_id: str | None
    values: dict[str, Any]
    request: _Request


class OWCloudManifoldLearning(OWCloudFindingWidget):
    """Embeds the rows of a cloud table in a few dimensions."""

    name = "Cloud Manifold Learning"
    description = (
        "Nonlinear dimensionality reduction of a cloud table with all its rows, on the cloud "
        "machine."
    )
    icon = "icons/CloudManifoldLearning.svg"
    category = sections.UNSUPERVISED
    priority = 2200
    keywords = "cloud manifold learning, isomap, lle, spectral embedding, tsne, mds, embedding"
    working_text = "Embedding all rows"

    class Outputs:
        transformed_data = Output(
            "Transformed Data",
            Table,
            doc="The cloud table with a new meta column for each component.",
        )

    class Warning(OWCloudFindingWidget.Warning):
        less_components = Msg(
            "Creating {} components\n"
            "The number of components is limited by the number of variables."
        )
        graph_not_connected = Msg(
            "Disconnected graph, embedding may not work: {:,} groups of rows aren't connected "
            "with each other.{}"
        )
        undetermined = Msg(
            "The neighbors of some rows don't tell where they are, so the embedding is only one "
            "of many. Choose more neighbors, or another method."
        )
        not_placed = Msg(
            "Rows that aren't neighbors of another row have no place with this method, but missing "
            "values: {:,}. Choose more neighbors."
        )

    tsne_editor = SettingProvider(TSNEParametersEditor)
    mds_editor = SettingProvider(MDSParametersEditor)
    isomap_editor = SettingProvider(IsomapParametersEditor)
    lle_editor = SettingProvider(LocallyLinearEmbeddingParametersEditor)
    spectral_editor = SettingProvider(SpectralEmbeddingParametersEditor)

    manifold_method_index: int = Setting(0)
    n_components: int = Setting(2)
    auto_apply: bool = Setting(True)

    def __init__(self):
        super().__init__()
        box = gui.vBox(self.controlArea, "Method")
        methods = owmanifoldlearning.OWManifoldLearning.MANIFOLD_METHODS
        self.method_names = [method.name for method in methods]
        gui.comboBox(
            box, self, "manifold_method_index", items=self.method_names,
            callback=self._method_changed,
        )  # fmt: skip
        self.tsne_editor = TSNEParametersEditor(self)
        self.mds_editor = MDSParametersEditor(self)
        self.isomap_editor = IsomapParametersEditor(self)
        self.lle_editor = LocallyLinearEmbeddingParametersEditor(self)
        self.spectral_editor = SpectralEmbeddingParametersEditor(self)
        self.editors = (
            self.tsne_editor, self.mds_editor, self.isomap_editor, self.lle_editor,
            self.spectral_editor,
        )  # fmt: skip
        for editor in self.editors:
            box.layout().addWidget(editor)
        box = gui.vBox(self.controlArea, "Output")
        gui.spin(
            box, self, "n_components", 1, 10, label="Components:", controlWidth=80,
            callback=self.settings_changed,
        )  # fmt: skip
        self.info_label = QLabel()
        box = gui.vBox(self.controlArea, "Result")
        box.layout().addWidget(self.info_label)
        self.add_run_button(box)
        gui.auto_apply(self.buttonsArea, self)
        self._show_editor()
        self._update_info()

    def _show_editor(self) -> None:
        for method, editor in enumerate(self.editors):
            editor.setVisible(method == self.manifold_method_index)

    def _method_changed(self) -> None:
        self._show_editor()
        self.commit.deferred()

    def settings_changed(self) -> None:
        """Called by Orange's editors when the user changes a parameter."""
        self.commit.deferred()

    # ------------------------------------------------------------------
    # The run

    @property
    def act_components(self) -> int:
        """The components to make: not more than there are features, as in Orange."""
        return max(1, min(self.n_components, len(self.data.domain.attributes)))

    def data_changed(self) -> None:
        super().data_changed()
        size_hints().set(self, None)

    def check(self) -> bool:
        size_hints().set(self, None)
        return super().check()

    def recipe(self) -> _Request:
        """The job for the settings."""
        method = self.manifold_method_index
        given = {
            NAMES.get(name, name): value.lower() if isinstance(value, str) else value
            for name, value in self.editors[method].get_parameters().items()
            if name != "n_init"  # the job knows it
        }
        params = ManifoldParams(method=METHODS[method], n_components=self.act_components, **given)
        sizes = self.size_choices()[1]
        return _Request(params, self.n_components, self.method_names[method], sizes)

    def compute(self, task: CloudTask, data: RemoteTable, recipe: _Request) -> _Found:
        """Embed the rows, and record the output's step."""
        inputs = {"data": task.resolve(data)}
        n_rows, info = task.n_rows(data), task.client.info()
        check_embedding_memory(
            recipe.params, recipe.name, (n_rows, data.domain), info, recipe.sizes
        )

        def takes(duration: str, _: dict[str, Any]) -> str:
            return f"{recipe.name} takes {duration} for {n_rows:,} rows"

        result = self.find(task, JobKind.MANIFOLD, inputs, recipe.params, takes)
        object_id = result.objects["embedding"].id
        step = EmbeddingColumns(object_id, recipe.params.n_components)
        table = recorded(data, step, step.domain(data.domain), result.values["rows"])
        return _Found(table, object_id, task.machine_id, result.values, recipe)

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        if isinstance(ex, DistancesTooLargeError):
            # The Cloud settings' size picker suggests a machine that fits.
            need = SizeNeed(ex.needed_bytes, ex.needed_bytes, DISK_DEFAULT_GB, self.name)
            size_hints().set(self, need)

    def onDeleteWidget(self) -> None:
        size_hints().set(self, None)
        super().onDeleteWidget()

    # ------------------------------------------------------------------
    # The result

    def show_result(self, result: _Found) -> None:
        """Send the output, and say what the user should know about it."""
        self.run_ended()
        self.send_output(result.table, result)
        values, params, wanted = result.values, result.request.params, result.request.wanted
        n_components, n_groups = params.n_components, values.get("groups", 1)
        self.Warning.less_components(n_components, shown=n_components < wanted)
        hint = " Choose more neighbors." if params.method in ("isomap", "lle") else ""
        self.Warning.graph_not_connected(n_groups, hint, shown=n_groups > 1)
        undetermined = values.get("undetermined", False)
        self.Warning.undetermined(shown=undetermined and n_groups == 1)
        not_placed = values.get("not_placed", 0)
        self.Warning.not_placed(not_placed, shown=not_placed > 0)

    def send_output(self, table: Table | None, found: _Found | None = None) -> None:
        """Send the table with what a job ``found``, or nothing."""
        self.forget_found()
        self.output, self.found = table, found
        self.Outputs.transformed_data.send(table)
        self._update_info()

    def _update_info(self) -> None:
        text = "No embedding yet."
        if self.found is not None:
            n_new = self.found.request.params.n_components
            names = [var.name for var in self.found.table.domain.metas[-n_new:]]
            text = f"{self.found.values['rows']:,} rows embedded with {self.found.request.name}."
            text += "\nNew columns: "
            text += ", ".join(names) if n_new < 4 else f"{names[0]} to {names[-1]}"
        self.info_label.setText(text)

    def send_report(self) -> None:
        """Report the method and its parameters, as Orange's Manifold Learning does."""
        editor = self.editors[self.manifold_method_index]
        self.report_items((("Method", self.method_names[self.manifold_method_index]),))
        n_components = self.n_components if self.data is None else self.act_components
        parameters = {"Number of components": n_components, **editor.get_report_parameters()}
        self.report_items("Method parameters", parameters)
        if self.found is not None:
            self.report_items("Data", (("Input instances", self.found.values["rows"]),))


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudManifoldLearning).run()
