"""Every one of Orange's own widgets on cloud data, as docs/supported-widgets.md
lists them.

Each check (``CHECKS`` in ``widget_checks.py``) gives the cloud table (and,
where needed, a learner, model, distances or results) to one of Orange's
widgets, offscreen, and looks at what comes out:

* "replayed": an output is a cloud table with a new recorded step, the
  machine replays the steps, and the result equals the same widget's output
  on the full table here,
* "refused": an output is a cloud table that the machine refuses
  (``unsupported_step``),
* "nothing": no new step comes out (no output, local data, the input passed
  through, or an error message); the doc says which Cloud widget does the job,
* "stopped": the widget stopped with the add-on's error for statistics
  computed from the placeholder row (``PlaceholderStatisticsError``, which
  names the Cloud widget to use; Orange shows it in its error report),
* "crash": the widget raised another exception (Orange's error report),
* "works": with a model that Cloud Learner trained and downloaded, the widget
  shows the same as with a model trained here on the full table,
* "no input": the widget has no input that could take cloud data.

A learner widget's Learner output must also work in Cloud Test & Score, else
the outcome is "learner fails".

A replayed table that differs from Orange's output on the full table is a
wrong result. Only checks whose ``outcome`` is "wrong" may give one, and the
doc names the Cloud widget to use for them. The default run checks that the doc
and the checks name the same widgets, that none of the installed Orange's
widgets is missing, that the doc's "replayed" widgets replay and that the
widgets on the Cloud widgets' outputs work;
``-m slow`` checks every widget and prints what each one did.
"""

from __future__ import annotations

import copy
import importlib
import re
import sys
from functools import cache
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from Orange.base import Learner, Model
from Orange.data import Table
from orangecanvas.registry import WidgetRegistry
from orangewidget.utils.signals import Input, MultiInput, Output
from orangewidget.workflow.discovery import WidgetDiscovery
from test_derive import CloudTableTest
from widget_checks import CHECKS, Check

from orangecontrib.cloud.client.errors import CloudUnsupportedStepError
from orangecontrib.cloud.data.remote_table import (
    PlaceholderStatisticsError,
    is_cloud_table,
    resolve,
)
from orangecontrib.cloud.gui.assistant_cloud_data import REPEATED, WORK_ON_CLOUD_TABLES
from orangecontrib.cloud.protocol.pickles import BY_NAME_CLASSES, dumps
from orangecontrib.cloud.widgets.owcloudlearner import OWCloudLearner
from orangecontrib.cloud.widgets.owcloudtestandscore import OWCloudTestAndScore

DOC = Path(__file__).parents[1] / "docs" / "supported-widgets.md"

#: The doc's sections, by a word in their heading, and the outcomes their
#: widgets may give.
SECTIONS = {
    "as in Orange": {"replayed"},
    "Learners": {"nothing"},
    "results and models": {"nothing", "works"},
    "Have a Cloud widget": {"nothing", "refused", "crash", "stopped", "no input"},
    "your computer": {"no input", "nothing"},
}

#: Orange's widgets that have a Cloud widget for (part of) their job: the doc points to it.
CLOUD_VERSIONS = {
    "Rank": "Cloud Rank",
    "Discretize": "Cloud Discretize",
    "Purge Domain": "Cloud Purge Domain",
    "Edit Domain": "Cloud Categories",
    "Create Class": "Cloud Create Class",
    "Concatenate": "Cloud Concatenate",
    "Merge Data": "Cloud Merge Data",
    "Select by Data Index": "Cloud Select by Data Index",
    "Data Sampler": "Cloud Data Sampler",
    "Randomize": "Cloud Randomize",
    "Unique": "Cloud Unique",
    "Group by": "Cloud Group By",
    "Pivot Table": "Cloud Pivot Table",
    "Aggregate Columns": "Cloud Aggregate Columns",
    "Split": "Cloud Split",
    "Impute": "Cloud Impute",
    "Melt": "Cloud Melt",
    "Transpose": "Cloud Transpose",
    "Datasets": "Cloud Upload",
    "SQL Table": "Cloud Upload",
    "Paint Data": "Cloud Upload",
    "Python Script": "Cloud Download",
    "Data Info": "Cloud Data Info",
    "Create Instance": "Cloud Create Instance",
    "Save Data": "Cloud Save Data",
    "Violin Plot": "Cloud Violin Plot",
    "Bar Plot": "Cloud Bar Plot",
    "Line Plot": "Cloud Line Plot",
    "Mosaic Display": "Cloud Mosaic Display",
    "Sieve Diagram": "Cloud Sieve Diagram",
    "Heat Map": "Cloud Heat Map",
    "Linear Projection": "Cloud Linear Projection",
    "Radviz": "Cloud Radviz",
    "FreeViz": "Cloud FreeViz",
    "Silhouette Plot": "Cloud Silhouette Plot",
    "PCA": "Cloud PCA",
    "Correlations": "Cloud Correlations",
    "Correspondence Analysis": "Cloud Correspondence Analysis",
    "Outliers": "Cloud Outliers",
    "Neighbors": "Cloud Neighbors",
    "Feature as Predictor": "Cloud Feature as Predictor",
    "Parameter Fitter": "Cloud Parameter Fitter",
    "Permutation Plot": "Cloud Permutation Plot",
    "DBSCAN": "Cloud DBSCAN",
    "Louvain Clustering": "Cloud Louvain Clustering",
    "Manifold Learning": "Cloud Manifold Learning",
    "Self-Organizing Map": "Cloud Self-Organizing Map",
    "Venn Diagram": "Cloud Venn Diagram",
    "Distance Matrix": "Cloud Distance Matrix",
    "Distance Map": "Cloud Distance Map",
    "Distance Transformation": "Cloud Distance Transformation",
    "Distance File": "Cloud Distance File",
    "Save Distance Matrix": "Cloud Save Distance Matrix",
}


def widget_class(path: str) -> type:
    """Orange's widget class from "module.Class" under Orange.widgets."""
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(f"Orange.widgets.{module}"), name)


@cache
def orange_widgets() -> dict[str, str]:
    """The installed Orange's widgets, ``{"module.Class" under Orange.widgets:
    name}``, as Orange's toolbox finds them, without the obsolete ones that it
    keeps only for old workflows."""
    registry = WidgetRegistry()
    points = entry_points(group="orange.widgets")
    WidgetDiscovery(registry).run([point for point in points if point.value == "Orange.widgets"])
    paths = {w.qualified_name.removeprefix("Orange.widgets."): w.name for w in registry.widgets()}
    return {path: name for path, name in paths.items() if not path.startswith("obsolete.")}


def installed(name: str) -> bool:
    """Whether the installed Orange has the widget of check ``name`` (an older
    one may not have the newest widgets)."""
    return CHECKS[name].widget in orange_widgets()


def doc_lines() -> dict[str, str]:
    """{widget name: its line in the doc}."""
    lines = {}
    for line in DOC.read_text().splitlines():
        if m := re.match(r"- \*\*(.+?)\*\*", line):
            lines.update(dict.fromkeys(m.group(1).split(", "), line))
    return lines


def doc_entries() -> dict[str, str]:
    """{widget name: section, a key of :data:`SECTIONS`} from the doc."""
    entries, section, chapter = {}, None, None
    for line in DOC.read_text().splitlines():
        if line.startswith(("## ", "### ")):
            section = next((key for key in SECTIONS if key in line), None)
            if line.startswith("## "):
                chapter = section
            section = section or chapter
        elif section and (m := re.match(r"- \*\*(.+?)\*\*", line)):
            for name in m.group(1).split(", "):
                entries[name] = section
    return entries


def same_table(got: Table, expected: Table | None) -> bool:
    """Whether two tables have the same domain and values."""
    return (
        expected is not None
        and got.domain == expected.domain
        and len(got) == len(expected)
        and np.array_equal(got.X, expected.X, equal_nan=True)
        and np.array_equal(got.Y, expected.Y, equal_nan=True)
        and np.array_equal(got.metas.astype(str), expected.metas.astype(str))
    )


def test_doc_points_to_cloud_widgets():
    """The doc's entries of :data:`CLOUD_VERSIONS` name their Cloud widgets,
    and those exist; the machine's refusals of their steps too."""
    from orangecontrib.cloud.server.ops.derive import (
        AS_CATEGORICAL_MESSAGE,
        CREATE_CLASS_MESSAGE,
        DISCRETIZED_MESSAGE,
        IMPUTED_MESSAGE,
        NO_VALUES_MESSAGE,
        SPLIT_MESSAGE,
    )
    from orangecontrib.cloud.widgets import (
        owcloudaggregatecolumns,
        owcloudbarplot,
        owcloudcategories,
        owcloudconcatenate,
        owcloudcorrelations,
        owcloudcorrespondenceanalysis,
        owcloudcreateclass,
        owcloudcreateinstance,
        owclouddatainfo,
        owclouddatasampler,
        owclouddbscan,
        owclouddiscretize,
        owclouddistancefile,
        owclouddistancemap,
        owclouddistancematrix,
        owclouddistancetransformation,
        owclouddownload,
        owcloudfeatureaspredictor,
        owcloudfreeviz,
        owcloudgroupby,
        owcloudheatmap,
        owcloudimpute,
        owcloudlinearprojection,
        owcloudlineplot,
        owcloudlouvainclustering,
        owcloudmanifoldlearning,
        owcloudmelt,
        owcloudmergedata,
        owcloudmosaicdisplay,
        owcloudneighbors,
        owcloudoutliers,
        owcloudparameterfitter,
        owcloudpca,
        owcloudpermutationplot,
        owcloudpivottable,
        owcloudpurgedomain,
        owcloudradviz,
        owcloudrandomize,
        owcloudrank,
        owcloudsavedata,
        owcloudsavedistancematrix,
        owcloudselectbydataindex,
        owcloudselforganizingmap,
        owcloudsievediagram,
        owcloudsilhouetteplot,
        owcloudsplit,
        owcloudtranspose,
        owcloudunique,
        owcloudupload,
        owcloudvenndiagram,
        owcloudviolinplot,
    )

    entries = doc_lines()
    widgets = {
        module.__dict__[name].name
        for module in (
            owcloudrank,
            owclouddiscretize,
            owcloudpurgedomain,
            owcloudcategories,
            owcloudcreateclass,
            owcloudconcatenate,
            owcloudmergedata,
            owcloudselectbydataindex,
            owclouddatasampler,
            owcloudrandomize,
            owcloudunique,
            owcloudgroupby,
            owcloudpivottable,
            owcloudimpute,
            owcloudmelt,
            owcloudtranspose,
            owcloudaggregatecolumns,
            owcloudsplit,
            owcloudupload,
            owclouddownload,
            owclouddatainfo,
            owcloudcreateinstance,
            owcloudsavedata,
            owcloudviolinplot,
            owcloudbarplot,
            owcloudlineplot,
            owcloudmosaicdisplay,
            owcloudsievediagram,
            owcloudheatmap,
            owcloudlinearprojection,
            owcloudradviz,
            owcloudfreeviz,
            owcloudsilhouetteplot,
            owcloudpca,
            owcloudcorrelations,
            owcloudcorrespondenceanalysis,
            owcloudoutliers,
            owcloudneighbors,
            owcloudfeatureaspredictor,
            owcloudparameterfitter,
            owcloudpermutationplot,
            owclouddbscan,
            owcloudlouvainclustering,
            owcloudmanifoldlearning,
            owcloudselforganizingmap,
            owcloudvenndiagram,
            owclouddistancematrix,
            owclouddistancemap,
            owclouddistancetransformation,
            owclouddistancefile,
            owcloudsavedistancematrix,
        )
        for name in module.__all__
        if name.startswith("OW")
    }
    for orange, cloud in CLOUD_VERSIONS.items():
        assert cloud in entries[orange] and cloud in widgets, orange
    assert "Cloud Discretize" in DISCRETIZED_MESSAGE
    assert "Cloud Impute" in IMPUTED_MESSAGE
    assert "Cloud Purge Domain" in NO_VALUES_MESSAGE
    assert "Cloud Categories" in AS_CATEGORICAL_MESSAGE
    assert "Cloud Create Class" in CREATE_CLASS_MESSAGE
    assert "Cloud Split" in SPLIT_MESSAGE


class SupportedWidgetsTest(CloudTableTest):
    __test__ = False

    def local_model(self, learner: Learner, data: Table) -> Model:
        """Cloud Learner's downloaded model for a cloud table; for local data,
        the model as Orange's learner widgets give it."""
        if not is_cloud_table(data):
            model = learner(data)
            model.instances = data
            return model
        w = self.create_widget(OWCloudLearner)
        self.send_signal(w.Inputs.data, data, widget=w)
        self.send_signal(w.Inputs.learner, learner, widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert w.download(), [str(m) for m in w.Error.active]
        self.wait_until_finished(w, timeout=60000)
        return self.get_output(w.Outputs.local_model, widget=w)

    def cloud_results(self, learner, data=None):
        """Cloud Test & Score's results for ``learner`` on the cloud table."""
        w = self.create_widget(OWCloudTestAndScore, stored_settings={"n_folds": 2})
        self.send_signal(w.Inputs.train_data, data or self.data, widget=w)
        self.send_signal(w.Inputs.learner, learner, 0, widget=w)
        self.wait_until_finished(w, timeout=300000)
        assert not w.Error.active, [str(m) for m in w.Error.active]
        return self.get_output(w.Outputs.evaluations_results, widget=w)

    def run_widget(self, check: Check, data: Table) -> tuple[Any, dict[str, Any]]:
        """The widget after it got ``data`` (and ``check.extra``), and its outputs."""
        data = check.table(data) if check.table else data
        settings = copy.deepcopy(check.settings) or None  # Orange changes them
        w = self.create_widget(widget_class(check.widget), stored_settings=settings)
        values = {
            name: data
            for name, sig in vars(w.Inputs).items()
            if isinstance(sig, (Input, MultiInput)) and issubclass(Table, sig.type)
        }
        values.update(check.extra(self, data) if check.extra else {})
        for name, value in values.items():
            sig = getattr(w.Inputs, name)
            args = (0,) if isinstance(sig, MultiInput) else ()
            self.send_signal(sig, value, *args, widget=w)
        self.wait_until_finished(w, timeout=check.timeout)
        if check.configure:
            check.configure(w)
            self.wait_until_finished(w, timeout=check.timeout)
        outputs = {
            name: self.get_output(sig, widget=w)
            for name, sig in vars(w.Outputs).items()
            if isinstance(sig, Output)
        }
        return w, outputs

    def observe(self, name: str) -> tuple[str, str]:
        """What widget ``name`` does with the cloud table: the outcome and a note."""
        check = CHECKS[name]
        if not widget_class(check.widget).get_signals("inputs"):
            return "no input", "takes no table or model"
        data = check.table(self.data) if check.table else self.data
        crashes: list[str] = []
        previous = sys.excepthook  # an error in a Qt slot would abort the tests
        sys.excepthook = lambda kind, exc, tb: crashes.append(f"{kind.__name__}: {exc}")
        try:
            w, outputs = self.run_widget(check, self.data)
        except Exception as exc:  # noqa: BLE001 (a widget that fails is an outcome)
            crashes.append(f"{type(exc).__name__}: {exc}")
        finally:
            sys.excepthook = previous
        if crashes:
            stopped = any(c.startswith(PlaceholderStatisticsError.__name__) for c in crashes)
            return "stopped" if stopped else "crash", "; ".join(crashes)
        messages = [str(m) for m in (*w.Error.active, *w.Warning.active)]
        tables = {out: t for out, t in outputs.items() if t is None or isinstance(t, Table)}
        kinds = {
            out: None if t is None else "cloud" if is_cloud_table(t) else "local"
            for out, t in tables.items()
        }
        note = f"outputs {kinds}; messages {messages}"
        if check.shows:
            here, _ = self.run_widget(check, self.full)
            return "works" if check.shows(w) == check.shows(here) else "wrong", note
        if outputs.get("learner") is not None:
            if not self.learner_works(outputs["learner"], data):
                return "learner fails", note
            note += "; its learner works in Cloud Test & Score"
        new = {
            out: t
            for out, t in tables.items()
            if is_cloud_table(t) and len(t.steps) > len(data.steps)
        }
        return self.replay(check, new, note) if new else ("nothing", note)

    def learner_works(self, learner: Learner, data: Table) -> bool:
        """Whether the machine can use ``learner``. The machine of these tests
        has Qt, unlike the real one, which can unpickle only those classes of
        Orange's widget modules that it has stand-ins for."""
        names = re.findall(rb"Orange\.widgets\.[\w.]+", dumps(learner))
        if not BY_NAME_CLASSES.issuperset(name.decode() for name in names):
            return False
        return len(self.cloud_results(learner, data).actual) == self.N_ROWS

    def replay(self, check: Check, new: dict[str, Table], note: str) -> tuple[str, str]:
        """Replay the ``new`` cloud outputs and compare them with Orange's
        outputs on the full table."""
        _, local = self.run_widget(check, self.full)
        outcome = "replayed"
        for out, table in new.items():
            try:
                table_id = resolve(table, self.client, self.machine_id)
            except CloudUnsupportedStepError as exc:
                outcome = "refused"
                note += f"; {out}: {exc}"
                continue
            if not same_table(self.client.table_rows(table_id, 0, self.N_ROWS), local[out]):
                return "wrong", note + f"; {out} isn't Orange's output on all rows"
        return outcome, note

    def check_documented(self, name: str, section: str | None, outcome: str, note: str) -> None:
        """Fail unless ``outcome`` is one that ``name``'s doc section allows."""
        allowed = {CHECKS[name].outcome} if CHECKS[name].outcome else SECTIONS.get(section, ())
        assert outcome in allowed, f"{name}: {outcome}, but the doc says {section}. {note}"


def test_what_the_assistant_connects_to_cloud_tables():
    """The assistant's list of Orange's widgets for cloud tables is the doc's."""
    works = {name for name, section in doc_entries().items() if section == "as in Orange"}
    names = {orange_widgets().get(path.removeprefix("Orange.widgets.")) for path in REPEATED}
    assert {re.sub("^Feature Constructor$", "Formula", name) for name in names} == works
    assert "connect the cloud table to it as well" in doc_lines()["Curve Fit"]
    assert {path.rsplit(".", 1)[1] for path in WORK_ON_CLOUD_TABLES - REPEATED} == {"OWCurveFit"}


def test_doc_lists_the_checked_widgets():
    """The doc lists exactly the checked widgets, each in a section that says how to use it.
    What gives nothing or a wrong result with a cloud table has a Cloud widget in its entry."""
    documented, lines = doc_entries(), doc_lines()
    assert set(documented) == {name.split(":")[0] for name in CHECKS}
    wrong = {name.split(":")[0] for name, check in CHECKS.items() if check.outcome == "wrong"}
    assert wrong and all(documented[name] == "Have a Cloud widget" for name in wrong)
    for name, section in documented.items():
        if section in ("Have a Cloud widget", "your computer"):
            assert re.search(
                r"[Uu]se Cloud|connect Cloud|Cloud \w+ takes|Put Cloud", lines[name]
            ), name


def test_doc_lists_every_orange_widget():
    """Every widget of the installed Orange is checked, and the doc's entry
    says its name in that Orange (a new Orange may add or rename widgets)."""
    checked = {check.widget: name.split(":")[0] for name, check in CHECKS.items()}
    lines = doc_lines()
    widgets = orange_widgets()
    assert len(widgets) > 100
    missing = {
        path: name
        for path, name in widgets.items()
        if name.lower() not in lines.get(checked.get(path), "").lower()
    }
    assert not missing, f"not in docs/supported-widgets.md or not checked: {missing}"


class TestReplayed(SupportedWidgetsTest):
    """The doc's widgets that work as in Orange replay, with Orange's results,
    and the widgets it lists for the Cloud widgets' outputs work."""

    __test__ = True

    def test_replayed(self):
        sections = doc_entries()
        for name in CHECKS:
            section = sections[name.split(":")[0]]
            if section in ("as in Orange", "results and models") and installed(name):
                self.check_documented(name, section, *self.observe(name))


@pytest.mark.slow
class TestAllWidgets(SupportedWidgetsTest):
    """Every listed widget does what the doc says (``-s`` prints what each did)."""

    __test__ = True

    def test_all_widgets(self):
        sections = doc_entries()
        lines, failures = [], []
        for name in filter(installed, CHECKS):
            outcome, note = self.observe(name)
            lines.append(f"{name:26} {outcome:13} {note}")
            try:
                self.check_documented(name, sections.get(name.split(":")[0]), outcome, note)
            except AssertionError as exc:
                failures.append(str(exc))
        print("\n" + "\n".join(lines))
        assert not failures, "\n".join(failures)
