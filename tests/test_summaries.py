"""What the status bar of a widget says about a cloud table: its rows on the machine, not
the one placeholder row that Orange sees."""

import os
import pickle
import subprocess
import sys

from AnyQt.QtWidgets import QWidget
from Orange.data import Table
from Orange.widgets.data.owselectrows import OWSelectRows
from orangewidget.utils.signals import summarize
from test_derive import CloudTableTest
from test_remote_table import make_table

from orangecontrib.cloud.data.remote_table import RemoteTable, is_cloud_table
from orangecontrib.cloud.widgets.owcloudfeaturestatistics import OWCloudFeatureStatistics
from orangecontrib.cloud.widgets.owcloudunique import OWCloudUnique


class StatusBarTest(CloudTableTest):
    __test__ = True

    def shown(self, w):
        """The texts next to the arrows for the inputs and the outputs."""
        bar = w.statusBar()
        return [
            bar.findChild(QWidget, f"{side}-summary").message.text for side in ("input", "output")
        ]

    def test_orange_and_cloud_widgets_show_the_rows_in_the_cloud(self):
        select = self.create_widget(OWSelectRows)
        self.send_signal(select.Inputs.data, self.data, widget=select)
        assert self.shown(select)[0] == "3000"
        select.remove_all_rows()
        select.add_row(self.data.domain["x2"], 4, ("8",))  # x2 > 8
        select.conditions_changed()
        select.commit.now()
        filtered = self.get_output(select.Outputs.matching_data, widget=select)
        assert is_cloud_table(filtered) and filtered.ref.n_rows is None
        assert self.shown(select)[1].split(" | ")[0] == "?"

        unique = self.create_widget(OWCloudUnique)
        self.send_signal(unique.Inputs.data, filtered, widget=unique)
        self.wait_until_finished(unique, timeout=60000)
        n_rows = self.get_output(unique.Outputs.data, widget=unique).ref.n_rows
        assert 1 < n_rows < 3000
        assert self.shown(unique) == ["?", str(n_rows)]

        # A Cloud widget that computes on the table itself: the machine counts its rows.
        statistics = self.create_widget(OWCloudFeatureStatistics)
        self.send_signal(statistics.Inputs.data, filtered, widget=statistics)
        assert self.shown(statistics)[0] == "?"
        self.wait_until_finished(statistics, timeout=60000)
        counted = int((self.full.get_column("x2") > 8).sum())
        assert self.shown(statistics)[0] == str(counted)
        (summary,) = statistics.input_summaries["Data"].values()
        assert f"{counted:,} rows, in the cloud" in summary.details
        assert filtered.ref.n_rows is None  # the table itself stays as it was
        self.send_signal(statistics.Inputs.data, None, widget=statistics)
        assert self.shown(statistics)[0] == "-"

        # A local table afterwards: Orange's own summary.
        self.send_signal(select.Inputs.data, self.full, widget=select)
        (local,) = select.input_summaries["Data"].values()
        assert self.shown(select)[0] == "3000"
        assert "3000 instances" in local.details and local.preview_func is not None


def test_details_describe_the_columns_and_not_the_placeholder():
    known, unknown = summarize(make_table()), summarize(make_table(None))
    assert (known.summary, unknown.summary) == (1_000_000, "?")
    assert "data</u></b>: 1,000,000 rows, in the cloud<" in known.details
    assert "data</u></b>: in the cloud, number of rows not known yet<" in unknown.details
    for summary in (known, unknown):
        assert "Features: 4 (1 categorical, 3 numeric)<" in summary.details
        assert "missing" not in summary.details and "instance" not in summary.details
        assert summary.preview_func is None  # it would show the placeholder row


def test_local_data_keeps_the_summary_of_orange():
    """Also in a ``RemoteTable`` that Orange made for local data."""
    iris = Table("iris")
    local = RemoteTable.from_numpy(iris.domain, iris.X, iris.Y)
    local.name = iris.name
    assert not is_cloud_table(local)
    assert summarize(local)[:2] == summarize(iris)[:2]
    assert summarize(local).summary == 150 and summarize(local).preview_func is not None


#: Orange's start when it knows the widgets from its cache: it imports the package of the
#: Cloud widgets, but none of them. Then a cloud table comes from a file.
FROM_A_FILE = """
import pickle, sys
from importlib.metadata import entry_points
(cloud,) = [ep for ep in entry_points(group="orange.widgets") if ep.name == "Cloud"]
cloud.load()
from Orange.widgets.widget import OWWidget
from orangewidget.utils.signals import summarize
with open(sys.argv[1], "rb") as file:
    print(summarize(pickle.load(file)).summary)
assert "orangecontrib.cloud.widgets.base" not in sys.modules
"""


def test_without_any_cloud_widget(tmp_path):
    path = tmp_path / "data.pkl"
    path.write_bytes(pickle.dumps(make_table()))
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    run = subprocess.run(
        [sys.executable, "-c", FROM_A_FILE, str(path)], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["1000000"]
