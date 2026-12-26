"""The second NYC taxi demo (``examples/taxi-flat-fare.ows``): what is the line at $70 in the
plot of distance and fare? The workflow file, a run on made-up trips on a machine in this
process, and an opt-in run on a real cloud, as a user runs it (``ORANGE3_CLOUD_TAXI=gcp``,
with the settings that ``test_taxi_demo.py`` describes).
"""

import time

import numpy as np
from Orange.widgets.tests import base  # not WidgetTest itself: pytest would collect it
from orangecanvas.scheme.readwrite import parse_ows_stream
from test_demo import ROOT, WidgetWatch, cloud_widgets, trusted_settings
from test_taxi_demo import YEAR_URL, MadeUpTrips, RealTaxi, StepLog, on_a_cloud

WORKFLOW = ROOT / "examples" / "taxi-flat-fare.ows"
SAMPLE = 100_000
LINKS = {
    ("Cloud File", "Names for Codes"),
    ("Names for Codes", "Trips by Meter"),
    ("Trips by Meter", "Group by Rate"),
    ("Group by Rate", "Fares by Rate"),
    ("Trips by Meter", "Tips by Rate and Payment"),
    ("Trips by Meter", "Sample of 100,000"),
    ("Sample of 100,000", "Distance and Fare"),
    ("Distance and Fare", "Target: Selected"),
    ("Target: Selected", "Cloud Learner"),
    ("Tree", "Cloud Learner"),
    ("Cloud Learner", "What the Line Is"),
}


def test_workflow_file():
    """The workflow has the demo's widgets and links, reads the year from the TLC, has the
    line at $70 selected, and holds no connection settings."""
    with open(WORKFLOW, "rb") as f:
        desc = parse_ows_stream(f)
    titles = {n.id: n.title for n in desc.nodes}
    assert {(titles[ln.source_node_id], titles[ln.sink_node_id]) for ln in desc.links} == LINKS
    props = {n.title: trusted_settings(n.data) for n in desc.nodes if n.data}
    cloud_file = props["Cloud File"]
    assert cloud_file["url"] == cloud_file["columns_source"] == YEAR_URL
    assert not cloud_file["table_id"] and not cloud_file["table_machine_id"]
    assert props["Sample of 100,000"]["sampleSizeNumber"] == SAMPLE
    selection = props["Distance and Fare"]["selection"]
    assert selection["rows"] == SAMPLE  # else the widget wouldn't take it for its table
    ((_, x, _, _, y, low, high),) = selection["rectangles"]
    assert (x, y, low, high) == ("trip_distance", "fare_amount", 69, 71)
    text = WORKFLOW.read_text().lower()
    for secret in ("token", "certificate", "gs://", "s3://", "az://", "127.0.0.1", "localhost"):
        assert secret not in text


class FlatFare:
    """Runs the workflow, and checks what it says, mixed into a ``WidgetTest``."""

    def run_and_download(self, widgets, timeout):
        """Wait for every Cloud widget, then click Download model, as the note says."""
        learner = widgets["Cloud Learner"]

        def finished():
            table, pivot = widgets["Fares by Rate"].model.page, widgets["Tips by Rate and Payment"]
            return None not in (learner.model, table, pivot.result)

        watch = WidgetWatch(widgets, time.monotonic(), every=60)
        self.spin(lambda: watch.done(finished()), timeout)
        self.spin(lambda: all(w.task is None for w in cloud_widgets(widgets)), 600)
        learner.download_button.click()
        self.spin(lambda: widgets["What the Line Is"].model is not None, 120)

    def check_answer(self, widgets):
        """The selected trips are those with the flat rate from and to JFK: the tree says it
        of the sample, and the group of all these trips costs $70 each."""
        scatter = widgets["Distance and Fare"]
        assert scatter.result.info.n_rows == SAMPLE
        assert 0 < sum(scatter.group_sizes) < SAMPLE
        root = widgets["What the Line Is"].model.root
        assert root.attr.name == "Rate"
        jfk = root.attr.values.index("JFK")
        assert np.flatnonzero(root.mapping == root.mapping[jfk]).tolist() == [jfk]
        no, yes = root.children[root.mapping[jfk]].value
        assert yes > 10 * no
        fares = widgets["Fares by Rate"].model.page
        row = fares.metas[:, 0].tolist().index(jfk)
        values = {var.name: fares.X[row, i] for i, var in enumerate(fares.domain.attributes)}
        assert abs(values["fare_amount - Mean"] - 70) < 0.1
        assert values["fare_amount - Standard deviation"] < 1
        return values


class TestFlatFareWorkflow(FlatFare, MadeUpTrips, base.WidgetTest):
    def test_workflow_on_made_up_trips(self):
        widgets = self.open_on_trips(WORKFLOW, 60_000)
        self.run_and_download(widgets, 300)
        self.check_answer(widgets)
        pivot = widgets["Tips by Rate and Payment"].result
        assert pivot.info.n_rows > SAMPLE
        assert {str(row["Rate"]) for row in pivot.pivot} >= {"JFK", "Standard", "Newark"}


@on_a_cloud
class TestRealFlatFare(FlatFare, RealTaxi, base.WidgetTest):
    """``examples/taxi-flat-fare.ows`` on a real cloud machine."""

    shots = {
        "Distance and Fare": (900, 560),
        "What the Line Is": (1080, 420),
        "Fares by Rate": (1000, 420),
        "Tips by Rate and Payment": (1150, 620),
    }
    shot_prefix = "flat-fare"

    def test_flat_fare_on_cloud(self):
        self.run_on_cloud(WORKFLOW)

    def run_workflow(self, widgets, connected, report):
        log = StepLog(connected)
        for title, widget in widgets.items():
            if widget in cloud_widgets(widgets):
                log.watch(title, widget)
        self.run_and_download(widgets, 3600)
        report["workflow_seconds"] = round(time.monotonic() - connected)
        report["steps"] = log.steps
        self.check_rows(widgets, report)
        report["selected"] = widgets["Distance and Fare"].group_sizes
        report["jfk"] = {k: float(v) for k, v in self.check_answer(widgets).items()}
        report["trips"] = widgets["Tips by Rate and Payment"].result.info.n_rows
