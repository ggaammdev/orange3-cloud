"""Cloud Distance Transformation: the distances of a matrix that stays on the machine,
normalized and inverted.

The options are those of Orange's Distance Transformation, and so are the numbers. The machine
makes a second matrix (a ``transform_distances`` job), next to the one that the widget got, so
the widget first compares its size with the machine's free memory. Without a normalization and
an inversion, the distances go on as they are, and no job runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, NamedTuple

from AnyQt.QtWidgets import QLabel
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview
from Orange.widgets.widget import Input, Msg

from orangecontrib.cloud.client.providers.sizes import MachineType
from orangecontrib.cloud.data.cloud_distances import (
    CloudDistances,
    check_transformation_memory,
    reading_matrix,
)
from orangecontrib.cloud.protocol.distances import TransformDistancesParams
from orangecontrib.cloud.protocol.jobs import JobKind
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.base import OWCloudBaseWidget
from orangecontrib.cloud.widgets.distances_output import OWCloudDistancesOutput, matrix_size
from orangecontrib.cloud.widgets.task import CloudTask, free

__all__ = ["INVERSIONS", "NORMALIZATIONS", "OWCloudDistanceTransformation"]


class Choice(NamedTuple):
    """An option of the widget."""

    text: str  #: as Orange's widget has it
    key: str  #: the job's param
    done: str = ""  #: what it did to the distances, for their name


#: In the order of Orange's widget, so the settings mean the same.
NORMALIZATIONS = (
    Choice("No normalization", "none"),
    Choice("To interval [0, 1]", "unit", "to [0, 1]"),
    Choice("To interval [-1, 1]", "symmetric", "to [-1, 1]"),
    Choice("Sigmoid function: 1/(1+exp(-X))", "sigmoid", "sigmoid"),
)
INVERSIONS = (
    Choice("No inversion", "none"),
    Choice("-X", "negative", "-X"),
    Choice("1 - X", "one_minus", "1 - X"),
    Choice("max(X) - X", "largest_minus", "max(X) - X"),
    Choice("1/X", "reciprocal", "1/X"),
)


class _Transformed(NamedTuple):
    """A finished ``transform_distances`` job."""

    values: dict[str, Any]
    distances: CloudDistances


def _transform(
    task: CloudTask,
    distances: CloudDistances,
    params: TransformDistancesParams,
    metric: str,
    sizes: Sequence[MachineType],
) -> _Transformed:
    """Check the memory, then run the job (worker thread). ``metric``: what the new distances
    are called; ``sizes``: the machine sizes to suggest if the matrix doesn't fit."""
    task.set_status("Checking the machine's memory")
    object_id = distances.resolve(task.machine_id)
    check_transformation_memory(distances, task.client.info(), sizes)
    with reading_matrix():
        inputs = {"distances": object_id}
        result = task.run_job(JobKind.TRANSFORM_DISTANCES, inputs, params.model_dump())
    info = result.objects["distances"]
    new = replace(distances, object_id=info.id, metric=metric, size_bytes=info.size_bytes)
    return _Transformed(result.values, new)


class OWCloudDistanceTransformation(OWCloudDistancesOutput):
    """Normalize and invert distances that stay on the machine."""

    name = "Cloud Distance Transformation"
    description = "Normalize and invert the distances of a matrix on the cloud machine."
    icon = "icons/CloudDistanceTransformation.svg"
    category = sections.UNSUPERVISED
    priority = 3130
    keywords = "cloud distance transformation, normalize distances, similarity"
    want_main_area = False
    resizing_enabled = False

    class Inputs:
        distances = Input(
            "Distances", CloudDistances, doc="Distances kept on the machine (Cloud Distances)."
        )

    class Warning(OWCloudBaseWidget.Warning):
        infinite = Msg(
            "{:,} of the distances are infinite, because 1/X of 0 is. Cloud Distance Matrix "
            "shows them, but the other widgets can't use them."
        )
        still_infinite = Msg("{:,} of the distances are infinite or were made from infinite ones.")

    normalization_method: int = Setting(0)
    inversion_method: int = Setting(0)
    autocommit: bool = Setting(True)

    def __init__(self):
        super().__init__()
        self.distances: CloudDistances | None = None
        self.values: dict[str, Any] = {}
        for name, choices in (
            ("normalization", NORMALIZATIONS),
            ("inversion", INVERSIONS),
        ):
            gui.radioButtons(
                self.controlArea,
                self,
                f"{name}_method",
                box=name.capitalize(),
                btnLabels=[choice.text for choice in choices],
                callback=self._invalidate,
            )
        self.info_label = QLabel()
        gui.vBox(self.controlArea, "Result").layout().addWidget(self.info_label)
        gui.auto_apply(self.buttonsArea, self, "autocommit")
        self._update_info()

    @property
    def _chosen(self) -> tuple[Choice, Choice]:
        return NORMALIZATIONS[self.normalization_method], INVERSIONS[self.inversion_method]

    def _invalidate(self) -> None:
        self.commit.deferred()

    # ------------------------------------------------------------------
    # Input

    @Inputs.distances
    def set_distances(self, distances: CloudDistances | None) -> None:
        """Receive the Distances input."""
        self.cancel()
        self.distances = distances
        self.commit.now()

    def on_cloud_connected(self) -> None:
        if self.waits_for_machine:
            self.commit.now()

    # ------------------------------------------------------------------
    # Running

    @gui.deferred
    def commit(self) -> None:
        """Have the machine transform the distances."""
        self.cancel()
        self.values = {}
        self.clear_output()
        self.Warning.clear()
        distances = self.distances
        done = [choice.done for choice in self._chosen if choice.done]
        if distances is not None and not done:
            self.send_distances(distances, is_own=False)
        elif distances is not None:
            normalization, inversion = (choice.key for choice in self._chosen)
            params = TransformDistancesParams(normalization=normalization, inversion=inversion)
            metric = f"{distances.metric} ({', '.join(done)})"
            stale, (_, sizes) = self.take_stale(), self.size_choices()

            def work(task: CloudTask) -> _Transformed:
                free(task.client, stale)
                return _transform(task, distances, params, metric, sizes)

            self.run_cloud(work, on_done=self._transformed)
        self._update_info()

    def _transformed(self, transformed: _Transformed) -> None:
        self.values = transformed.values
        if infinite := self.values["infinite"]:
            is_reciprocal = INVERSIONS[self.inversion_method].key == "reciprocal"
            (self.Warning.infinite if is_reciprocal else self.Warning.still_infinite)(infinite)
        self.send_distances(transformed.distances)
        self._update_info()

    def on_exception(self, ex: Exception) -> None:
        super().on_exception(ex)
        self._update_info()

    def cancel(self) -> None:
        super().cancel()
        self._update_info()

    def _update_info(self) -> None:
        distances = self.distances
        if distances is None:
            text = "No distances."
        elif self.task is not None:
            text = "Computing on the cloud machine…"
        elif self.output is None:
            text = "Not computed."
        else:
            n = distances.n_items
            text = f"Distances between {n:,} {distances.axis},\n"
            if self.values:
                seconds = self.values["seconds"]
                text += (
                    f"a second matrix ({matrix_size(n)}) on the machine,\nmade in {seconds:.1f} s."
                )
            else:
                text += "as they came."
        self.info_label.setText(text)

    def send_report(self) -> None:
        normalization, inversion = self._chosen
        parts = []
        if inversion.done:
            parts.append(f"inversion ({inversion.text})")
        if normalization.done:
            parts.append(f"normalization ({normalization.text})")
        text = ", ".join(parts).capitalize() or "None"
        self.report_items("Model parameters", {"Transformation": text})


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudDistanceTransformation).run()
