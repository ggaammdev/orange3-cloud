"""Cloud Data Sampler: Orange's Data Sampler for a cloud table.

The options, their names and defaults, the texts and the report are those of
Orange's widget (``Orange/widgets/data/owdatasampler.py``, Orange 3.41,
GPL-3.0-or-later), which on a cloud table samples the empty placeholder row and
gives local data. The machine draws the rows from all rows: each output is the
cloud table with one more step
(:class:`~orangecontrib.cloud.protocol.recipes.sampling.Sample`) that holds the
settings and the seed, not the rows. With "Replicable (deterministic) sampling"
these are the rows that Orange's widget gives.

"Data Sample" is computed at once: whether it could be stratified depends on
the data, and the machine says so (``messages``). "Remaining Data", often most of
the table, only when a widget needs it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QFormLayout, QWidget
from Orange.data import Domain, Table
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.localization import pl
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Msg, Output

from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table, recorded
from orangecontrib.cloud.protocol.recipes.sampling import (
    SAMPLING_SEED,
    Sample,
    Sampling,
    SamplingType,
)
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.step import OWCloudStepWidget, RandomSeed
from orangecontrib.cloud.widgets.task import CloudTask

__all__ = ["OWCloudDataSampler"]

#: Orange's largest sample size.
MAX_SAMPLE_SIZE = 2**31 - 1


@dataclass
class _Sampled:
    """What the machine gave for a press of "Sample Data"."""

    n_rows: int  #: of the input
    problem: str | None = None  #: the name of the widget's error, if there is one
    sample: RemoteTable | None = None
    remaining: RemoteTable | None = None


def _problem(sampling: Sampling, n_rows: int, domain: Domain) -> str | None:
    """Why a table with ``n_rows`` rows can't be sampled so: the name of Orange's
    error, or ``None``."""
    if not n_rows:
        return "no_data"
    if sampling.type == SamplingType.FOLDS:
        return "too_many_folds" if n_rows < sampling.folds else None
    n_classes = len(domain.class_var.values) if domain.has_discrete_class else 0
    if sampling.stratified and not sampling.repeats_rows and n_rows <= n_classes:
        return "not_enough_to_stratify"
    return None


class OWCloudDataSampler(RandomSeed, OWCloudStepWidget):
    """Draws a sample of a cloud table's rows, on the machine."""

    name = "Cloud Data Sampler"
    description = (
        "Randomly draw a subset of the rows of a cloud table, as Orange's Data "
        "Sampler does, from all rows on the machine."
    )
    icon = "icons/CloudDataSampler.svg"
    category = sections.TRANSFORM
    priority = 100
    keywords = "cloud data sampler, random, sample, bootstrap, cross validation"
    working_text = "Sampling all rows"

    class Outputs:
        data_sample = Output(
            "Data Sample", Table, default=True, doc="The rows in the sample, as a cloud table."
        )
        remaining_data = Output(
            "Remaining Data", Table, doc="The rows that aren't in the sample, as a cloud table."
        )

    class Warning(OWCloudBaseWidget.Warning):
        could_not_stratify = Msg("Stratification failed.\n{}")
        bigger_sample = Msg("Sample is bigger than input.")

    class Error(OWCloudBaseWidget.Error):
        too_many_folds = Msg("Number of subsets exceeds data size.")
        not_enough_to_stratify = Msg("Data is too small to stratify.")
        no_data = Msg("Dataset is empty.")

    # Orange's Data Sampler's settings, with its names.
    use_seed: bool = Setting(True)
    replacement: bool = Setting(False)
    stratify: bool = Setting(False)
    sampling_type: int = Setting(int(SamplingType.PROPORTION))
    sampleSizeNumber: int = Setting(1)
    sampleSizePercentage: int = Setting(70)
    number_of_folds: int = Setting(10)
    selectedFold: int = Setting(1)

    def __init__(self):
        super().__init__()
        #: The rows of the input, ``None`` until they are known.
        self.n_rows: int | None = None
        self.remaining: Table | None = None

        box = gui.vBox(self.controlArea, "Sampling Type")
        sampling = gui.radioButtons(box, self, "sampling_type", callback=self._update_max_size)
        gui.appendRadioButton(sampling, "Fixed proportion of data:")
        gui.hSlider(
            gui.indentedBox(sampling), self, "sampleSizePercentage",
            minValue=0, maxValue=100, ticks=10, labelFormat="%d %%",
            callback=lambda: self._choose(SamplingType.PROPORTION),
        )  # fmt: skip
        gui.appendRadioButton(sampling, "Fixed sample size")
        self._init_size(gui.indentedBox(sampling))
        gui.appendRadioButton(sampling, "Cross validation")
        self._init_folds(sampling)
        gui.appendRadioButton(sampling, "Bootstrap")

        box = gui.vBox(self.controlArea, "Options", addSpaceBefore=False)
        gui.checkBox(box, self, "use_seed", "Replicable (deterministic) sampling")
        gui.checkBox(box, self, "stratify", "Stratify sample (when possible)")
        gui.button(self.buttonsArea, self, "Sample Data", callback=self.commit.now)

    def _init_size(self, box: QWidget) -> None:
        def choose() -> None:
            self._choose(SamplingType.SIZE)

        self.size_spin = gui.spin(
            box, self, "sampleSizeNumber", label="Instances: ",
            minv=0, maxv=MAX_SAMPLE_SIZE, controlWidth=90, callback=choose,
        )  # fmt: skip
        gui.checkBox(box, self, "replacement", "Sample with replacement", callback=choose)

    def _init_folds(self, sampling: QWidget) -> None:
        form = QFormLayout(
            formAlignment=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            labelAlignment=Qt.AlignmentFlag.AlignLeft,
            fieldGrowthPolicy=QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow,
        )
        box = gui.indentedBox(sampling, orientation=form)
        folds = gui.spin(
            box, self, "number_of_folds", 2, 100, addToLayout=False, callback=self._folds_changed
        )
        self.fold_spin = gui.spin(
            box, self, "selectedFold", 1, self.number_of_folds, addToLayout=False,
            callback=lambda: self._choose(SamplingType.FOLDS),
        )  # fmt: skip
        form.addRow("Number of subsets:", folds)
        form.addRow("Unused subset:", self.fold_spin)

    # ------------------------------------------------------------------
    # Options

    def _choose(self, sampling_type: SamplingType) -> None:
        """An option of a sampling type changed: choose that type."""
        self.sampling_type = int(sampling_type)
        self._update_max_size()

    def _folds_changed(self) -> None:
        self.fold_spin.setMaximum(self.number_of_folds)
        self._choose(SamplingType.FOLDS)

    def _update_max_size(self) -> None:
        """At most as many instances as the input has, unless with replacement."""
        limited = self.n_rows and not self.replacement
        self.size_spin.setMaximum(self.n_rows if limited else MAX_SAMPLE_SIZE)

    def data_changed(self) -> None:
        self.n_rows = self.data.ref.n_rows if is_cloud_table(self.data) else None
        self._update_max_size()

    def recipe(self) -> Sample:
        """The step that gives "Data Sample"."""
        return Sample(
            Sampling(
                SamplingType(self.sampling_type),
                SAMPLING_SEED if self.use_seed else self.draw_seed(),
                percentage=self.sampleSizePercentage,
                size=self.sampleSizeNumber,
                replacement=self.replacement,
                folds=self.number_of_folds,
                unused_fold=self.selectedFold,
                stratified=self.stratify,
            )
        )

    # ------------------------------------------------------------------
    # Running

    def compute(self, task: CloudTask, data: RemoteTable, recipe: Sample) -> _Sampled:
        """The sample and the other rows, or why there are none."""
        n_rows, sampling = task.n_rows(data), recipe.sampling
        if not sampling.repeats_rows:  # as the widget limits it when it knows the rows
            sampling = replace(sampling, size=min(sampling.size, n_rows))
        problem = _problem(sampling, n_rows, data.domain)
        if problem is not None:
            return _Sampled(n_rows, problem)
        sample = task.preprocessed(data, Sample(sampling))
        others = None if sampling.repeats_rows else n_rows - sample.ref.n_rows
        remaining = recorded(data, Sample(sampling, remaining=True), data.domain, others)
        return _Sampled(n_rows, None, sample, remaining)

    def show_result(self, result: _Sampled) -> None:
        self.n_rows = result.n_rows
        self._update_max_size()
        if result.problem is not None:
            getattr(self.Error, result.problem)()
        elif result.sample.messages:
            self.Warning.could_not_stratify(result.sample.messages[0])
        if result.sample is not None:
            self.Warning.bigger_sample(shown=result.sample.ref.n_rows > result.n_rows)
        self.send_output(result.sample, result.remaining)

    def send_output(self, table: Table | None, remaining: Table | None = None) -> None:
        self.output, self.remaining = table, remaining
        self.Outputs.data_sample.send(table)
        self.Outputs.remaining_data.send(remaining)

    # ------------------------------------------------------------------

    def _sampling_text(self) -> str:
        size = self.sampleSizeNumber
        if self.sampling_type == SamplingType.PROPORTION:
            text = f"Random sample with {self.sampleSizePercentage} % of data"
        elif self.sampling_type == SamplingType.SIZE:
            text = "Random data instance"
            if size != 1:
                text = f"Random sample with {size} data instances"
                text += ", with replacement" if self.replacement else ""
        elif self.sampling_type == SamplingType.FOLDS:
            text = f"{self.number_of_folds}-fold cross-validation without subset "
            text += f"#{self.selectedFold}"
        else:
            text = "Bootstrap"
        text += ", stratified (if possible)" if self.stratify else ""
        return text + (", deterministic" if self.use_seed else "")

    def send_report(self) -> None:
        """Report the options and the numbers of rows, as Orange's widget."""
        items = [("Sampling type", self._sampling_text())]
        if self.output is not None:
            counts = {
                "Input": self.n_rows,
                "Sample": self.output.ref.n_rows,
                "Remaining": self.remaining.ref.n_rows,
            }
            items += [
                (label, f"{n} {pl(n, 'instance')}") for label, n in counts.items() if n is not None
            ]
        self.report_items(items)


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDataSampler).run()
