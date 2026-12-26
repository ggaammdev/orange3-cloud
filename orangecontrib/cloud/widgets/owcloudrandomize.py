"""Cloud Randomize: Orange's Randomize for a cloud table.

The options, their names and defaults, the texts and the report are those of
Orange's widget (``Orange/widgets/data/owrandomize.py``, Orange 3.41,
GPL-3.0-or-later), which on a cloud table shuffles the empty placeholder row and
gives local data. The step is a recipe
(:class:`~orangecontrib.cloud.protocol.recipes.sampling.ShuffledValues`) with the
options and the seed, and the machine shuffles the values with Orange's own
``Randomize``: "Replicable shuffling" gives the values that Orange's widget gives.
"""

from __future__ import annotations

from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QSizePolicy
from Orange.preprocess import Randomize
from Orange.widgets import gui
from Orange.widgets.settings import Setting
from Orange.widgets.utils.widgetpreview import WidgetPreview

from orangecontrib.cloud.protocol.recipes.sampling import SHUFFLING_SEED, ShuffledValues
from orangecontrib.cloud.widgets import sections
from orangecontrib.cloud.widgets.step import OWCloudStepWidget, RandomSeed

__all__ = ["OWCloudRandomize"]


class OWCloudRandomize(RandomSeed, OWCloudStepWidget):
    """Shuffles the values of classes, features or metas of a cloud table, on the machine."""

    name = "Cloud Randomize"
    description = (
        "Shuffle the values of the classes, features or metas of a cloud table, "
        "as Orange's Randomize does, on the machine."
    )
    icon = "icons/CloudRandomize.svg"
    category = sections.TRANSFORM
    priority = 2200
    keywords = "cloud randomize, random, shuffle, permute"
    working_text = "Shuffling values"

    # Orange's Randomize's settings, with its names.
    shuffle_class: bool = Setting(True)
    shuffle_attrs: bool = Setting(False)
    shuffle_metas: bool = Setting(False)
    scope_prop: int = Setting(80)
    random_seed: bool = Setting(False)
    auto_apply: bool = Setting(True)

    #: The settings of the parts of a table, and Orange's names of them.
    parts = {
        "shuffle_class": (Randomize.RandomizeClasses, "Classes"),
        "shuffle_attrs": (Randomize.RandomizeAttributes, "Features"),
        "shuffle_metas": (Randomize.RandomizeMetas, "Metas"),
    }

    def __init__(self):
        super().__init__()
        box = gui.hBox(self.controlArea, "Shuffled columns")
        box.layout().setSpacing(20)
        for setting, (_, label) in self.parts.items():
            gui.checkBox(box, self, setting, label, callback=self.commit.deferred)

        box = gui.vBox(self.controlArea, "Shuffled rows")
        hbox = gui.hBox(box)
        gui.widgetLabel(hbox, "None")
        gui.hSlider(
            hbox, self, "scope_prop", minValue=0, maxValue=100, width=140, createLabel=False,
            callback=self._scope_changed, callback_finished=self.commit.deferred,
        )  # fmt: skip
        gui.widgetLabel(hbox, "All")
        self.scope_label = gui.widgetLabel(
            box, "", alignment=Qt.AlignmentFlag.AlignCenter,
            sizePolicy=(QSizePolicy.Policy.MinimumExpanding, QSizePolicy.Policy.Fixed),
        )  # fmt: skip
        self._scope_changed()
        gui.checkBox(
            box, self, "random_seed", "Replicable shuffling", callback=self.commit.deferred
        )
        gui.auto_apply(self.buttonsArea, self)

    def _scope_changed(self) -> None:
        self.scope_label.setText(f"{self.scope_prop}%")

    def recipe(self) -> ShuffledValues | None:
        """The step for the options; ``None`` if they shuffle nothing."""
        parts = sum(part for setting, (part, _) in self.parts.items() if getattr(self, setting))
        if not parts or not self.scope_prop:
            return None
        seed = SHUFFLING_SEED if self.random_seed else self.draw_seed()
        return ShuffledValues(parts, self.scope_prop, seed)

    def send_report(self) -> None:
        """Report the options, as Orange's widget."""
        names = [
            label.lower() for setting, (_, label) in self.parts.items() if getattr(self, setting)
        ]
        text = " and ".join(filter(None, (", ".join(names[:-1]), names[-1]))) if names else "none"
        self.report_items(
            "Settings",
            [
                ("Shuffled columns", text),
                ("Proportion of shuffled rows", f"{self.scope_prop}%"),
                ("Replicable", "yes" if self.random_seed else "no"),
            ],
        )


if __name__ == "__main__":  # pragma: no cover
    WidgetPreview(OWCloudRandomize).run()
