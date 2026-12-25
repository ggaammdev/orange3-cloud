"""Orange's security warning: orange-canvas-core 0.2.11 and newer asks before
it opens a workflow whose settings are a pickle with classes that aren't
listed as safe. The Cloud widgets' settings don't cause it, and in the demo
workflows only Orange's Feature Constructor does, as the README says.
"""

import base64
import importlib
import pickle
import pkgutil

import pytest
from AnyQt.QtCore import Qt
from Orange.data import StringVariable
from Orange.widgets.data.owdiscretize import Methods, VarHint
from Orange.widgets.tests import base  # not WidgetTest itself: pytest would collect it
from orangecanvas.scheme import readwrite
from orangecanvas.scheme.readwrite import parse_ows_stream
from test_demo import ROOT

from orangecontrib.cloud import widgets
from orangecontrib.cloud.widgets.owclouddiscretize import OWCloudDiscretize
from orangecontrib.cloud.widgets.owcloudfeaturestatistics import OWCloudFeatureStatistics
from orangecontrib.cloud.widgets.owcloudmelt import OWCloudMelt

pytestmark = pytest.mark.skipif(
    not hasattr(readwrite, "PickleFallback"), reason="this Orange has no security warning"
)


def open_safely(widget_class, payload):
    """The settings in a workflow file's pickle, read as Orange reads them
    before it asks; ``UnsafeUnpicklingError`` is when it asks."""
    allowed = widget_class.get_widget_description()["allowed_property_types"]
    return readwrite.default_deserializer_with_pickle_fallback(payload, "pickle", allowed=allowed)


def saved(settings):
    return base64.encodebytes(pickle.dumps(settings, protocol=4)).decode("ascii")


CLOUD_WIDGETS = [
    widget
    for module in pkgutil.iter_modules(widgets.__path__, f"{widgets.__name__}.")
    for name, widget in vars(importlib.import_module(module.name)).items()
    if name.startswith("OWCloud") and widget.__module__ == module.name and "name" in vars(widget)
]


class TestCloudWidgets(base.WidgetTest):
    def test_defaults(self):
        """A widget that was only added to the workflow: plain values, no enum for example."""
        assert len(CLOUD_WIDGETS) >= 51
        for cls in CLOUD_WIDGETS:
            with self.subTest(cls.__name__):
                w = self.create_widget(cls)
                settings = w.settingsHandler.pack_data(w)
                open_safely(cls, saved(settings))

    def test_discretize(self):
        hints = {
            None: VarHint(Methods.EqualFreq, (3,)),
            ("a", False): VarHint(Methods.Custom, ("8, 12",)),
        }
        w = self.create_widget(OWCloudDiscretize, stored_settings={"var_hints": hints})
        settings = open_safely(OWCloudDiscretize, saved(w.settingsHandler.pack_data(w)))
        assert settings["var_hints"] == hints

    def test_feature_statistics(self):
        """The sort order is saved as a number; workflows that 1.0.3 and
        older saved, with Qt's enum, still open."""
        w = self.create_widget(OWCloudFeatureStatistics)
        w.on_header_click()
        assert [type(value) for value in w.sorting] == [int, int]
        readwrite.literal_dumps(w.settingsHandler.pack_data(w))  # needs no pickle
        old = {"sorting": (0, Qt.SortOrder.DescendingOrder)}
        assert open_safely(OWCloudFeatureStatistics, saved(old)) == old

    def test_melt(self):
        """Its contexts are those of Orange's Melt, which hold a set."""
        w = self.create_widget(OWCloudMelt)
        w.openContext([StringVariable("id")])
        (context,) = open_safely(OWCloudMelt, saved(w.settingsHandler.pack_data(w)))[
            "context_settings"
        ]
        assert context.potential_ids == {"id"}


@pytest.mark.parametrize("path", sorted((ROOT / "examples").glob("*.ows")), ids=lambda p: p.stem)
def test_demo_workflows(path):
    with open(path, "rb") as f:
        nodes = [n for n in parse_ows_stream(f).nodes if n.data and n.data.format == "pickle"]
    asks = set()
    for node in nodes:
        module, _, name = node.qualified_name.rpartition(".")
        try:
            open_safely(getattr(importlib.import_module(module), name), node.data.data)
        except readwrite.UnsafeUnpicklingError:
            asks.add(node.title)
    assert asks == ({"Feature Constructor"} if path.stem.startswith("taxi-demo") else set())
