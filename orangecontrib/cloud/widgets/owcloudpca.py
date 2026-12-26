"""Cloud PCA: the principal components of a cloud table, found on all its rows.

The options, the plot and the outputs are those of Orange's PCA. The machine finds up to 100
components of all rows in one ``pca`` job
(:class:`~orangecontrib.cloud.protocol.principal_components.PrincipalComponents`), for new
data and when the user turns normalizing on or off. Everything else follows from these
numbers here: the plot of the variances, the table of components, and the two cloud tables,
whose step holds the numbers of the chosen components
(:class:`~orangecontrib.cloud.protocol.recipes.components.ComponentColumns`). So another
number of components needs no job, and the machine computes the rows' components when a
widget needs them.

It differs from Orange's widget where that goes wrong: "All" components are all (Orange
sends tables without any), and the number of components can be larger than what the plot
shows (Orange takes it back).
"""

from __future__ import annotations

import numpy as np
from AnyQt.QtCore import QSignalBlocker, Qt
from AnyQt.QtWidgets import QFormLayout
from Orange.data import ContinuousVariable, Domain, StringVariable, Table
from Orange.data.util import get_unique_names
from Orange.preprocess import Normalize
from Orange.projection import PCA
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.slidergraph import SliderGraph
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output
from orangewidget.report import bool_str

from orangecontrib.cloud.data.remote_table import recorded
from orangecontrib.cloud.protocol.jobs import JobKind, PCAParams
from orangecontrib.cloud.protocol.principal_components import (
    MAX_COMPONENTS,
    PrincipalComponents,
    numeric_features,
)
from orangecontrib.cloud.protocol.recipes.components import ComponentColumns, component_names
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.task import CloudTask
from orangecontrib.cloud.widgets.viewer import OWCloudViewer, ViewerResult

__all__ = ["OWCloudPCA"]

LINE_NAMES = ["component variance", "cumulative variance"]
#: About how many numbers of components the plot's axis shows.
AXIS_LABELS = 10
#: Sums of shares that differ by less are equal: 0.9999999999999998 is all of the variance.
ROUNDING = 1e-9


class OWCloudPCA(OWCloudViewer):
    """Principal components of all rows of a cloud table."""

    name = "Cloud PCA"
    description = (
        "Principal component analysis of a cloud table, computed on all its rows, "
        "with a scree diagram."
    )
    icon = "icons/CloudPCA.svg"
    category = sections.UNSUPERVISED
    priority = 3050
    keywords = "cloud, pca, principal component analysis, linear transformation, scree"

    class Outputs:
        transformed_data = Output(
            "Transformed Data", Table, doc="The components of each row, a cloud table."
        )
        data = Output(
            "Data", Table, default=True, doc="The cloud table with the components of each row."
        )
        components = Output(
            "Components", Table, dynamic=False, doc="What each column adds to each component."
        )
        pca = Output("PCA", PCA, dynamic=False, doc="Orange's PCA with these settings.")

    class Error(OWCloudViewer.Error):
        no_features = Msg("At least 1 feature is required")

    class Warning(OWCloudViewer.Warning):
        trivial_components = Msg(
            "All components of the PCA are trivial (explain 0 variance). "
            "Input data is constant (or near constant)."
        )

    class Information(OWCloudViewer.Information):
        times = Msg(
            "Times aren't normalized, so they outweigh the other features: {}. "
            "Leave them out with Select Columns if you don't want this."
        )

    ncomponents: int = Setting(2)  # 0: all
    variance_covered: int = Setting(100)
    auto_commit: bool = Setting(True)
    normalize: bool = Setting(True)
    maxp: int = Setting(20)

    graph_name = "plot.plotItem"

    def __init__(self):
        super().__init__()
        #: Whether the user is not the one who moves the plot's line.
        self._moving_line = False
        #: The settings of the projector that was sent last.
        self._sent_projector: tuple[int, bool] | None = None
        form = QFormLayout()
        box = gui.widgetBox(self.controlArea, "Components Selection", orientation=form)
        self.components_spin = gui.spin(
            box, self, "ncomponents", 0, MAX_COMPONENTS, callback=self._number_changed,
            keyboardTracking=False, addToLayout=False,
        )  # fmt: skip
        self.components_spin.setSpecialValueText("All")
        self.variance_spin = gui.spin(
            box, self, "variance_covered", 1, 100, callback=self._variance_changed,
            keyboardTracking=False, addToLayout=False,
        )  # fmt: skip
        self.variance_spin.setSuffix("%")
        form.addRow("Components:", self.components_spin)
        form.addRow("Explained variance:", self.variance_spin)

        box = gui.vBox(self.controlArea, "Options")
        gui.checkBox(
            box, self, "normalize", "Normalize variables", callback=self.refresh,
            attribute=Qt.WidgetAttribute.WA_LayoutUsesWidgetRect,
        )  # fmt: skip
        self.maxp_spin = gui.spin(
            box, self, "maxp", 1, MAX_COMPONENTS, label="Show only first",
            callback=self.replot, keyboardTracking=False,
        )  # fmt: skip
        gui.rubber(self.controlArea)
        gui.auto_apply(self.buttonsArea, self, "auto_commit")

        self.plot = SliderGraph("Principal Components", "Proportion of variance", self._line_moved)
        self.mainArea.layout().addWidget(self.plot)
        self._send_projector()

    # ------------------------------------------------------------------
    # From the machine

    def refresh(self) -> None:
        """Find the components of the table with the present options."""
        self.result, self.up_to_date = None, False
        self.replot()
        data = self.data
        features = () if data is None else data.domain.attributes
        times = [var.name for var in features if var.is_time]
        self.Information.times(
            ", ".join(times), shown=self.normalize and 0 < len(times) < len(features)
        )
        self.Error.no_features(shown=data is not None and not features)
        if not features:
            self.show_nothing()
            return
        params = PCAParams(components=MAX_COMPONENTS, normalize=self.normalize)

        def work(task: CloudTask) -> ViewerResult:
            table_id = task.resolve(data)
            info = task.client.table_info(table_id)
            inputs = {"data": table_id}
            found = task.job_object(JobKind.PCA, inputs, params.model_dump(), "components")
            return ViewerResult(info, {"components": found})

        self.fetch(work, self._show)

    @property
    def components(self) -> PrincipalComponents | None:
        """All components that the machine found, if they explain anything."""
        found = None if self.result is None else self.result.stats["components"]
        return found if found is not None and np.isfinite(found.variance_ratio).all() else None

    @property
    def explained(self) -> np.ndarray:
        """The share of the variance that the first 1, 2, … components explain together."""
        return np.cumsum(self.components.variance_ratio)

    @property
    def n_chosen(self) -> int:
        """How many components are chosen."""
        n = len(self.components)
        return n if self.ncomponents == 0 else min(self.ncomponents, n)

    def _show(self, _: ViewerResult) -> None:
        """Fit the choices to a new result, and draw it."""
        if self.components is not None:
            n = len(self.components)
            with QSignalBlocker(self.components_spin):
                self.components_spin.setRange(0, n)
            self.ncomponents = min(self.ncomponents, n)
            everything = self.explained[self.n_chosen - 1] > 1 - ROUNDING
            if self.variance_covered == 100 and everything and self.ncomponents:
                # As in Orange: no more components than it takes to explain everything.
                self.ncomponents = self._least_for(100)
            self._say_variance()
        self.replot()

    # ------------------------------------------------------------------
    # Choosing components

    def _least_for(self, percent: int) -> int:
        """The least number of components that explain so much of the variance."""
        found = int(np.searchsorted(self.explained, percent / 100 - ROUNDING)) + 1
        return min(found, len(self.components))

    def _say_variance(self) -> None:
        explained = self.explained[self.n_chosen - 1]
        self.variance_covered = max(1, int(100 * (explained + ROUNDING)))

    def _number_changed(self) -> None:
        if self.components is not None:
            self._say_variance()
            self._move_line()
        self.commit.deferred()

    def _variance_changed(self) -> None:
        if self.components is None:
            return
        self.ncomponents = self._least_for(self.variance_covered)
        self._move_line()
        self.commit.deferred()

    def _line_moved(self, n: int) -> None:
        if self._moving_line or self.components is None or n == self.n_chosen:
            return
        self.ncomponents = n
        self._say_variance()
        self.commit.deferred()

    def _move_line(self) -> None:
        """Put the plot's line at the chosen number, or at the end of what is shown."""
        self._moving_line = True
        try:
            self.plot.set_cut_point(min(self.n_chosen, self.maxp))
        finally:
            self._moving_line = False

    # ------------------------------------------------------------------
    # The plot

    def replot(self) -> None:
        """Draw how much of the variance the components explain."""
        self.Warning.trivial_components(shown=self.result is not None and self.components is None)
        if self.components is None:
            self.plot.clear_plot()
            return
        shown = min(len(self.components), self.maxp)
        self.plot.update(
            np.arange(1, shown + 1),
            [self.components.variance_ratio[:shown], self.explained[:shown]],
            [Qt.GlobalColor.red, Qt.GlobalColor.darkYellow],
            cutpoint_x=min(self.n_chosen, shown),
            names=LINE_NAMES,
        )
        step = max((shown - 1) // (AXIS_LABELS - 1), 1)
        ticks = [(i, str(i)) for i in range(1, shown + 1, step)]
        self.plot.getAxis("bottom").setTicks([ticks])

    # ------------------------------------------------------------------
    # Outputs

    def _send_projector(self) -> None:
        """Send Orange's PCA with the widget's settings, which scores features in Cloud Rank,
        if they changed: Cloud Rank would score everything again."""
        settings = self.ncomponents, self.normalize
        if settings == self._sent_projector:
            return
        self._sent_projector = settings
        projector = PCA(n_components=MAX_COMPONENTS, random_state=0)
        projector.component = self.ncomponents
        if self.normalize:
            projector.preprocessors = [*PCA.preprocessors, Normalize(center=False)]
        self.Outputs.pca.send(projector)

    def send_results(self) -> None:
        self.commit.now()

    @gui.deferred
    def commit(self) -> None:
        """Send the chosen components, and the cloud table with them."""
        transformed = data = components = None
        if self.components is not None:
            domain, n_rows = self.data.domain, self.result.info.n_rows
            chosen = self.components.first(self.n_chosen)
            names = component_names(domain, self.components)[: self.n_chosen]
            transformed, data = (
                recorded(self.data, recipe, recipe.domain(domain), n_rows)
                for recipe in (
                    ComponentColumns(domain, chosen, names, as_features)
                    for as_features in (True, False)
                )
            )
            components = self._components_table(chosen)
        self.Outputs.transformed_data.send(transformed)
        self.Outputs.data.send(data)
        self.Outputs.components.send(components)
        self._send_projector()

    def _components_table(self, chosen: PrincipalComponents) -> Table:
        """What each column adds to the chosen components, as Orange's table of them."""
        features = numeric_features(self.data.domain)
        names = [features[i].name for i in chosen.columns]
        metas = [
            StringVariable(get_unique_names(names, "components")),
            ContinuousVariable(get_unique_names(names, "variance")),
        ]
        rows = [[f"PC{i}", ratio] for i, ratio in enumerate(chosen.variance_ratio, 1)]
        table = Table.from_numpy(
            Domain([ContinuousVariable(name) for name in names], metas=metas),
            chosen.loadings,
            metas=np.array(rows, dtype=object),
        )
        table.name = "components"
        return table

    def send_report(self) -> None:
        """Report the choices and the plot, as Orange's PCA does."""
        if self.data is None:
            return
        self.report_items((
            ("Normalize data", bool_str(self.normalize)),
            ("Selected components", self.ncomponents or "All"),
            ("Explained variance", f"{self.variance_covered} %"),
        ))  # fmt: skip
        self.report_plot()


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudPCA).run()
