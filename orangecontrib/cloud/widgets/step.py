"""The base class of the Cloud widgets that change a cloud table with one step:
options, "Apply" and the changed table.

Such a widget turns its settings into a recipe, which the machine computes on
all rows (:mod:`orangecontrib.cloud.protocol.recipes`). It says how to make the
recipe and how to describe it, and :class:`OWCloudStepWidget` does the rest::

    class OWCloudSomething(OWCloudStepWidget):
        name = "Cloud Something"
        working_text = "Doing something with all rows"
        amount = Setting(3)
        auto_apply = Setting(True)

        def __init__(self):
            super().__init__()
            box = gui.vBox(self.controlArea, "Options")
            gui.spin(box, self, "amount", 0, 9, callback=self.commit.deferred)
            gui.auto_apply(self.buttonsArea, self)

        def recipe(self):  # None: nothing to change, the table passes through
            return Something(self.amount) if self.amount else None

It takes the Data input, sends Data, applies the step when data arrives, when
a machine connects and when the user applies the settings, and sends nothing
while there is no valid result. When a widget needs more:

* :meth:`~OWCloudStepWidget.data_changed` fits the controls to new data
  (columns to choose from, contexts);
* :meth:`~OWCloudStepWidget.check` shows the widget's own errors and warnings
  about the settings, and stops with False;
* :meth:`~OWCloudStepWidget.compute` runs in the worker thread: override it to
  ask the machine for more than the step's result;
* :meth:`~OWCloudStepWidget.show_result` gets what ``compute`` returned: the
  table's ``messages`` are what only the data could tell the recipe;
* a second input is a handler that only stores the table (the base class
  applies the step after all inputs arrived), and its recipe is a
  ``TablesRecipe``; a second output is one more argument of
  :meth:`~OWCloudStepWidget.send_output`;
* a step with random numbers takes its seed from :class:`RandomSeed`.
"""

from __future__ import annotations

import secrets
from functools import partial
from typing import Any

from Orange.data import Table
from Orange.preprocess.preprocess import Preprocess
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.widget import Input, Output

from orangecontrib.cloud.data.remote_table import LocalDataError, RemoteTable, is_cloud_table
from orangecontrib.cloud.widgets.base import CloudTask, OWCloudBaseWidget

__all__ = ["OWCloudStepWidget", "RandomSeed"]


class OWCloudStepWidget(OWCloudBaseWidget, openclass=True):
    """Base class of widgets that change a cloud table with one step (see the
    module's documentation)."""

    want_main_area = False
    resizing_enabled = False

    class Inputs:
        data = Input("Data", Table, doc="A cloud table (from Cloud File).")

    class Outputs:
        data = Output("Data", Table, doc="The changed cloud table.")

    #: The status while the machine computes.
    working_text = "Computing on all rows"

    def __init__(self):
        super().__init__()
        self.data: Table | None = None
        #: The table sent last, ``None`` for nothing.
        self.output: Table | None = None
        #: Whether the step is applied to new data or on a new machine, and not
        #: because the user changed or applied the settings.
        self.for_new_data = False
        self.commit.now = self.commit.call  # gui.auto_apply puts its own there

    # ------------------------------------------------------------------
    # What a widget says about its step

    def data_changed(self) -> None:
        """Fit the controls to the new ``self.data`` (or ``None``). Override."""

    def check(self) -> bool:
        """Whether the settings work for ``self.data``. Override to show why
        not in the widget's own messages, which are cleared before."""
        return True

    def recipe(self) -> Preprocess | None:
        """The step for the settings; ``None`` if it would change nothing."""
        raise NotImplementedError("Subclasses make their recipe")

    def compute(self, task: CloudTask, data: RemoteTable, recipe: Preprocess) -> Any:
        """The result of the step, in the worker thread. Read no settings here:
        the user may be changing them."""
        return task.preprocessed(data, recipe)

    def show_result(self, result: Any) -> None:
        """Show and send what :meth:`compute` returned, in the GUI thread."""
        self.send_output(result)

    def send_output(self, table: Table | None) -> None:
        """Send the result, or ``None`` for nothing."""
        self.output = table
        self.Outputs.data.send(table)

    # ------------------------------------------------------------------

    @Inputs.data
    def set_data(self, data: Table | None) -> None:
        """Receive the Data input."""
        self.data = data

    def handleNewSignals(self) -> None:
        """Apply the step to the new inputs."""
        self.cancel()
        self.send_output(None)
        self.data_changed()
        self._apply_to_new_data()

    def on_cloud_connected(self) -> None:
        if self.output is None and self.task is None and self.data is not None:
            self._apply_to_new_data()

    def _apply_to_new_data(self) -> None:
        self.for_new_data = True
        try:
            self.commit.now()
        finally:
            self.for_new_data = False

    @gui.deferred
    def commit(self) -> None:
        """Compute the step on all rows on the machine and send the result."""
        self.cancel()
        self._clear_cloud_messages()
        self.Error.clear()
        self.Warning.clear()
        data = self.data
        try:
            if data is not None and not is_cloud_table(data):
                raise LocalDataError()
            if data is None or not self.check():
                self.send_output(None)
                return
            recipe = self.recipe()
        except LocalDataError as exc:
            self.send_output(None)
            self._show_error(self.Error.cloud_error, exc.message)
            return
        if recipe is None:
            self.send_output(data)
        elif not self.run_cloud(partial(self._compute, data, recipe), on_done=self.show_result):
            self.send_output(None)

    def _compute(self, data: RemoteTable, recipe: Preprocess, task: CloudTask) -> Any:
        task.set_status(self.working_text)
        return self.compute(task, data, recipe)

    def on_exception(self, ex: Exception) -> None:
        self.send_output(None)
        super().on_exception(ex)


class RandomSeed:
    """The seed of a step with random numbers: a mixin for a step widget.

    The recipe holds the seed, because the machine may have to compute the step
    again and must then get the same rows and values. The seed is saved with
    the workflow, so that it gives the same results when it is opened again."""

    #: The last seed that :meth:`draw_seed` drew.
    seed: int | None = Setting(None, schema_only=True)

    def draw_seed(self) -> int:
        """A new seed each time the user changes or applies the settings, and
        the last one again for new data."""
        if self.seed is None or not self.for_new_data:
            self.seed = secrets.randbelow(2**32)
        return self.seed
