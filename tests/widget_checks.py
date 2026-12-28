"""What ``test_supported_widgets.py`` tries with each of Orange's widgets:
:data:`CHECKS`, and the set-ups, inputs and results they use.

A widget may have several checks, named "Widget: what is different". The
functions that get ``t`` get the running test (``SupportedWidgetsTest``).
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from AnyQt.QtCore import Qt
from AnyQt.QtWidgets import QGraphicsRectItem
from Orange.base import Learner
from Orange.classification import (
    LogisticRegressionLearner,
    NaiveBayesLearner,
    RandomForestLearner,
    TreeLearner,
)
from Orange.classification.scoringsheet import ScoringSheetLearner
from Orange.data import Domain, Table
from Orange.preprocess import Normalize
from Orange.widgets.data.owfeatureconstructor import ContinuousDescriptor, DiscreteDescriptor
from Orange.widgets.model import owrules

from orangecontrib.cloud.data.remote_table import is_cloud_table
from orangecontrib.cloud.protocol.pickles import loads
from orangecontrib.cloud.widgets.owcloudpreprocess import OWCloudPreprocess

__all__ = ["CHECKS", "Check", "shown_nomogram"]


@dataclass
class Check:
    """How to try one of Orange's widgets on cloud data."""

    widget: str  #: "module.Class" under Orange.widgets
    #: Sets the widget up after it got its inputs (and commits).
    configure: Callable[[Any], None] | None = None
    settings: dict = field(default_factory=dict)  #: stored settings
    #: The table to use, made from the cloud table and from the full one.
    table: Callable[[Table], Table] | None = None
    #: Other inputs, by attribute name: (test, data) → {name: value}.
    extra: Callable[[Any, Table], dict[str, Any]] | None = None
    #: What the widget shows, to compare with a model trained here ("works").
    shows: Callable[[Any], Any] | None = None
    #: The outcome of a check, instead of its doc section's; "wrong" only
    #: this way, for widgets that choose columns from the placeholder's
    #: values in ways the add-on can't catch.
    outcome: str | None = None
    #: ms to wait for the widget (Orange's Rank and PCA stay busy after an error).
    timeout: int = 60000


def _commit(w: Any) -> None:
    for name in ("commit", "apply", "unconditional_commit"):
        method = getattr(w, name, None)
        if method is not None:
            getattr(method, "now", method)()
            return


# --------------------------------------------------------------------------
# Set-ups that make Orange's widgets change something (defaults often don't)


def _select_columns(w):
    keep = [v for v in w.used_attrs if v.name != "x3"]
    del w.used_attrs[:]
    w.used_attrs.extend(keep)
    _commit(w)


def _select_rows(w):
    w.remove_all_rows()
    w.add_row(w.data.domain["x2"], 4, ("8",))  # x2 > 8
    w.add_row(w.data.domain["id"], 11, ("row1",))  # id doesn't start with "row1"
    w.conditions_changed()
    _commit(w)


def _feature_constructor(w):
    w.setDescriptors([
        ContinuousDescriptor("sum", "x1 + 2 * x2", 3),
        DiscreteDescriptor("big", "yes if x1 > 12 else no", ("no", "yes"), False),
    ])  # fmt: skip
    w.apply()


def _edit_domain(*changes):
    """Edit Domain with ``(column index, transforms)`` changes."""

    def configure(w):
        from Orange.widgets.data.oweditdomain import TransformRole

        model = w.domain_view.model()
        for index, transforms in changes:
            model.setData(model.index(index, 0), transforms, TransformRole)
        _commit(w)

    return configure


def _rename(index, name):
    from Orange.widgets.data.oweditdomain import Rename

    return index, [Rename(name)]


def _merge_red_green(index):
    """Merge red and green into "warm", rename blue to "bleu"."""
    from Orange.widgets.data.oweditdomain import CategoriesMapping

    return index, [CategoriesMapping([("red", "warm"), ("green", "warm"), ("blue", "bleu")])]


def _merge_all(index):
    """Merge red, green and blue into one, by hand."""
    from Orange.widgets.data.oweditdomain import CategoriesMapping

    return index, [CategoriesMapping([(c, "any") for c in ("red", "green", "blue")])]


def _as_type(index, kind):
    """Edit Domain's type change of column ``index`` to ``kind`` (e.g. "AsString")."""
    from Orange.widgets.data import oweditdomain

    return index, [getattr(oweditdomain, kind)()]


def _create_class(w):
    w.attribute = w.data.domain["color"]
    w.class_name = "warm"
    w.active_rules[:] = [["yes", "red"], ["no", ""]]
    w.update_rules()
    w.apply()


def _aggregate_columns(w):
    w.variables = [w.data.domain["x1"], w.data.domain["x2"]]
    _commit(w)


def _discretize_settings():
    from Orange.widgets.data.owdiscretize import Methods, VarHint

    return {"var_hints": {None: VarHint(Methods.EqualFreq, (4,))}, "__version__": 3}


def _discretize_equal_width():
    from Orange.widgets.data.owdiscretize import Methods, VarHint

    return {"var_hints": {None: VarHint(Methods.EqualWidth, (4,))}, "__version__": 3}


def _discretize_custom():
    from Orange.widgets.data.owdiscretize import Methods, VarHint

    return {"var_hints": {None: VarHint(Methods.Custom, ("5, 10",))}, "__version__": 3}


def _rank(w):
    w.nSelected = 2
    w.setSelectionMethod(w.SelectNBest)
    _commit(w)


#: Orange's Rank with only ReliefF (names: its settings before version 5).
RANK_RELIEFF = {"selected_methods": {"ReliefF"}, "__version__": 4}
#: Orange's Purge Domain without removing constant columns.
PURGE_VALUES = {"removeAttributes": 0, "removeClassAttribute": 0, "removeMetaAttributes": 0}


def _color(w):
    w.disc_model.setData(w.disc_model.index(0, 0), "colour", Qt.ItemDataRole.EditRole)
    _commit(w)


def _split_text(w):
    w.attribute, w.delimiter = w.data.domain["id"], "w"
    w.apply.now()


def _saved_tree(w):
    """What Save Model writes, for a tree."""
    with tempfile.TemporaryDirectory() as folder:
        w.filename = str(Path(folder) / "model.pkcls")
        w.do_save()
        model = loads(Path(w.filename).read_bytes())
    return type(model), len(model.instances), model.root.value.tolist()


def shown_nomogram(w):
    """The axes of a logistic regression, and where the markers are at first."""
    points = [np.round(axis, 6).tolist() for axis in w.points]
    return str(w.domain), points, np.round(w.feature_marker_values, 6).tolist()


def _shown_forest(w):
    """The squares of each tree of a forest: their sizes, and colors for each target class."""
    shown = [w.ui_info.text(), w.depth_limit]
    for target in range(w.ui_target_class_combo.count()):
        w.ui_target_class_combo.setCurrentIndex(target)
        for tree in range(len(w.forest_model)):
            scene = w.forest_model.data(w.forest_model.index(tree))
            squares = [item for item in scene.items() if isinstance(item, QGraphicsRectItem)]
            shown += [(round(s.rect().width(), 6), s.brush().color().name()) for s in squares]
    return shown


def _numeric_target(data):
    """``data`` with x3 as the target, for regression."""
    x1, x2, x3, color = (data.domain[name] for name in ("x1", "x2", "x3", "color"))
    return data.transform(Domain([x1, x2, color], x3))


def _learner(t, data):
    return {"learner": TreeLearner(max_depth=3)}


def _base_learner(t, data):
    return {"base_learner": NaiveBayesLearner()}


def _base_learners(t, data):
    return {"learners": TreeLearner(max_depth=3)}


def _rules(t, data):
    """A model of CN2 Rule Induction, whose learner comes from its widget."""
    settings = {"beam_width": 2, "max_rule_length": 2, "min_covered_examples": 10}
    w = t.create_widget(owrules.OWRuleLearner, stored_settings=settings)
    learner = t.get_output(w.Outputs.learner, widget=w)
    return {"classifier": t.local_model(learner, data)}


def _shown_rules(w):
    """All cells of CN2 Rule Viewer's table."""
    model = w.model
    columns = range(model.columnCount())
    rows = [[model.index(row, c).data() for c in columns] for row in range(model.rowCount())]
    assert len(rows) > 2
    return rows


def _trained(signal: str, learner: Learner, **others):
    """A model of ``learner`` on input ``signal``: the one Cloud Learner
    downloads for the cloud table, else trained here."""
    return lambda t, data: {signal: t.local_model(learner, data), **others}


def _constructed(t, data):
    """Apply Domain's template: ``data`` with a new column from Orange's Formula."""
    return {"template_data": t.feature_constructor(data, ContinuousDescriptor("s", "x1 + x2", 3))}


def _fitted(t, data):
    """Apply Domain's template: ``data`` normalized by Cloud Preprocess, local data by Orange."""
    if not is_cloud_table(data):
        return {"template_data": Normalize()(data)}
    w = t.create_widget(OWCloudPreprocess)
    t.send_signal(w.Inputs.data, data, widget=w)
    t.send_signal(w.Inputs.preprocessor, Normalize(), widget=w)
    t.wait_until_finished(w)
    return {"template_data": t.get_output(w.Outputs.preprocessed_data, widget=w)}


def _model(t, data):
    return {"predictors": TreeLearner(max_depth=3)(t.full)}


def _distances(t, data):
    from Orange.widgets.unsupervised.owdistances import OWDistances

    w = t.create_widget(OWDistances)
    t.send_signal(w.Inputs.data, data, widget=w)
    t.wait_until_finished(w)
    return {"distances": t.get_output(w.Outputs.distances, widget=w)}


def _results(t, data):
    return {"evaluation_results": t.cloud_results(TreeLearner(max_depth=3))}


CHECKS: dict[str, Check] = {
    # Data
    "Data Table": Check("data.owtable.OWTable"),
    "Data Info": Check("data.owdatainfo.OWDataInfo"),
    "Column Statistics": Check("data.owfeaturestatistics.OWFeatureStatistics"),
    "Select Columns": Check("data.owselectcolumns.OWSelectAttributes", _select_columns),
    "Select Rows": Check("data.owselectrows.OWSelectRows", _select_rows),
    "Formula": Check("data.owfeatureconstructor.OWFeatureConstructor", _feature_constructor),
    "Edit Domain": Check(
        "data.oweditdomain.OWEditDomain", _edit_domain(_rename(0, "first"), _rename(4, "y"))
    ),
    "Edit Domain: categories": Check(
        "data.oweditdomain.OWEditDomain", _edit_domain(_merge_red_green(3))
    ),
    "Edit Domain: merge all": Check("data.oweditdomain.OWEditDomain", _edit_domain(_merge_all(3))),
    # Not "as text" here: Orange 3.40 can't compare its domain (test_value_mappings.py).
    "Edit Domain: as numeric": Check(
        "data.oweditdomain.OWEditDomain", _edit_domain(_as_type(3, "AsContinuous"))
    ),
    "Edit Domain: as categorical": Check(
        "data.oweditdomain.OWEditDomain",
        _edit_domain(_as_type(0, "AsCategorical")),
        outcome="refused",
    ),
    "Edit Domain: text as numeric": Check(
        "data.oweditdomain.OWEditDomain",
        _edit_domain(_as_type(5, "AsContinuous")),
        outcome="refused",
    ),
    "Continuize": Check("data.owcontinuize.OWContinuize"),
    "Color": Check("data.owcolor.OWColor", _color),
    # Discretize, Rank and Purge Domain: stopped where they compute
    # distributions or contingencies, else wrong (or refused).
    "Discretize": Check(
        "data.owdiscretize.OWDiscretize", settings=_discretize_settings(), outcome="stopped"
    ),
    "Discretize: equal width": Check(
        "data.owdiscretize.OWDiscretize", settings=_discretize_equal_width(), outcome="wrong"
    ),
    "Discretize: custom": Check(
        "data.owdiscretize.OWDiscretize", settings=_discretize_custom(), outcome="refused"
    ),
    "Impute": Check("data.owimpute.OWImpute"),
    "Preprocess": Check(
        "data.owpreprocess.OWPreprocess",
        settings={"storedsettings": {"preprocessors": [("orange.preprocess.scale", {})]}},
    ),
    # With data connected, a counting step stops it (build the recipe without data).
    "Preprocess: discretize": Check(
        "data.owpreprocess.OWPreprocess",
        settings={"storedsettings": {"preprocessors": [("orange.preprocess.discretize", {})]}},
        outcome="stopped",
    ),
    "Create Class": Check("data.owcreateclass.OWCreateClass", _create_class),
    "Aggregate Columns": Check("data.owaggregatecolumns.OWAggregateColumns", _aggregate_columns),
    "Rank": Check("data.owrank.OWRank", _rank, outcome="stopped", timeout=5000),
    "Rank: ReliefF": Check("data.owrank.OWRank", _rank, RANK_RELIEFF, outcome="wrong"),
    "Purge Domain": Check("data.owpurgedomain.OWPurgeDomain", outcome="stopped"),
    "Purge Domain: values": Check(
        "data.owpurgedomain.OWPurgeDomain", settings=PURGE_VALUES, outcome="refused"
    ),
    "Randomize": Check("data.owrandomize.OWRandomize"),
    "Data Sampler": Check("data.owdatasampler.OWDataSampler"),
    "Merge Data": Check("data.owmergedata.OWMergeData"),
    "Concatenate": Check("data.owconcatenate.OWConcatenate"),
    "Select by Data Index": Check("data.owselectbydataindex.OWSelectByDataIndex"),
    "Transpose": Check("data.owtranspose.OWTranspose"),
    "Unique": Check("data.owunique.OWUnique"),
    "Group by": Check("data.owgroupby.OWGroupBy"),
    "Pivot Table": Check("data.owpivot.OWPivot"),
    "Melt": Check("data.owmelt.OWMelt"),
    # Cloud Outliers: test_cloud_outliers.py
    "Outliers": Check("data.owoutliers.OWOutliers"),
    # Cloud Correlations: test_cloud_correlations.py
    "Correlations": Check("data.owcorrelations.OWCorrelations"),
    # Cloud Neighbors: test_cloud_neighbors.py
    "Neighbors": Check("data.owneighbors.OWNeighbors"),
    "Create Instance": Check("data.owcreateinstance.OWCreateInstance"),
    "Save Data": Check("data.owsave.OWSave"),
    "Apply Domain": Check("data.owtransform.OWTransform", extra=_constructed),
    "Apply Domain: fitted": Check("data.owtransform.OWTransform", extra=_fitted),
    "Split": Check("data.owsplit.OWSplit"),  # of a categorical column
    "Split: text": Check("data.owsplit.OWSplit", _split_text),
    "Python Script": Check(
        "data.owpythonscript.OWPythonScript",
        settings={"scriptText": "out_data = in_data[in_data.X[:, 0] > 5]", "__version__": 2},
    ),
    "File": Check("data.owfile.OWFile"),
    "CSV File Import": Check("data.owcsvimport.OWCSVFileImport"),
    "Datasets": Check("data.owdatasets.OWDataSets"),
    "SQL Table": Check("data.owsql.OWSql"),
    "Paint Data": Check("data.owpaintdata.OWPaintData"),
    # Visualize
    "Box Plot": Check("visualize.owboxplot.OWBoxPlot"),
    "Violin Plot": Check("visualize.owviolinplot.OWViolinPlot"),
    "Distributions": Check("visualize.owdistributions.OWDistributions"),
    "Scatter Plot": Check("visualize.owscatterplot.OWScatterPlot"),
    "Line Plot": Check("visualize.owlineplot.OWLinePlot"),
    "Bar Plot": Check("visualize.owbarplot.OWBarPlot"),
    "Heat Map": Check("visualize.owheatmap.OWHeatMap"),
    "Mosaic Display": Check("visualize.owmosaic.OWMosaicDisplay"),
    "Sieve Diagram": Check("visualize.owsieve.OWSieveDiagram"),
    "Linear Projection": Check("visualize.owlinearprojection.OWLinearProjection"),
    "Venn Diagram": Check("visualize.owvenndiagram.OWVennDiagram"),
    "Silhouette Plot": Check("visualize.owsilhouetteplot.OWSilhouettePlot"),
    "FreeViz": Check("visualize.owfreeviz.OWFreeViz"),
    "Radviz": Check("visualize.owradviz.OWRadviz"),
    # Visualize: models, with those that Cloud Learner downloads
    "Tree Viewer": Check(
        "visualize.owtreeviewer.OWTreeGraph",
        extra=_trained("tree", TreeLearner(max_depth=4)),
        shows=lambda w: [node.toPlainText() for node in w.scene.nodes()],
    ),
    "Pythagorean Tree": Check(
        "visualize.owpythagorastree.OWPythagorasTree",
        extra=_trained("tree", TreeLearner(max_depth=4)),
        shows=lambda w: (w.infolabel.text(), len(w.data)),
    ),
    "Pythagorean Forest": Check(
        "visualize.owpythagoreanforest.OWPythagoreanForest",
        extra=_trained("random_forest", RandomForestLearner(n_estimators=3, random_state=0)),
        shows=_shown_forest,
    ),
    "Nomogram": Check(
        "visualize.ownomogram.OWNomogram",
        extra=_trained("classifier", NaiveBayesLearner(), data=None),
        shows=lambda w: [np.round(points, 6).tolist() for points in w.points],
    ),
    "Nomogram: logistic regression": Check(
        "visualize.ownomogram.OWNomogram",
        extra=_trained("classifier", LogisticRegressionLearner(), data=None),
        shows=shown_nomogram,
    ),
    "Scoring Sheet Viewer": Check(
        "visualize.owscoringsheetviewer.OWScoringSheetViewer",
        extra=_trained("classifier", ScoringSheetLearner(), data=None),
        shows=lambda w: (w.attributes, w.coefficients, np.round(w.all_risks, 6).tolist()),
    ),
    "CN2 Rule Viewer": Check(
        "visualize.owruleviewer.OWRuleViewer", extra=_rules, shows=_shown_rules
    ),
    # Model: the learner widgets
    "Logistic Regression": Check("model.owlogisticregression.OWLogisticRegression"),
    "Tree": Check("model.owtree.OWTreeLearner"),
    "Random Forest": Check("model.owrandomforest.OWRandomForest"),
    "kNN": Check("model.owknn.OWKNNLearner"),
    "Naive Bayes": Check("model.ownaivebayes.OWNaiveBayes"),
    "SVM": Check("model.owsvm.OWSVM"),
    "Gradient Boosting": Check("model.owgradientboosting.OWGradientBoosting"),
    "Neural Network": Check("model.owneuralnetwork.OWNNLearner"),
    "Constant": Check("model.owconstant.OWConstant"),
    "AdaBoost": Check("model.owadaboost.OWAdaBoost"),
    "Calibrated Learner": Check(
        "model.owcalibratedlearner.OWCalibratedLearner", extra=_base_learner
    ),
    "Stacking": Check("model.owstack.OWStackedLearner", extra=_base_learners),
    "Stochastic Gradient Descent": Check("model.owsgd.OWSGD"),
    "Scoring Sheet": Check("model.owscoringsheet.OWScoringSheet"),
    "Linear Regression": Check(
        "model.owlinearregression.OWLinearRegression", table=_numeric_target
    ),
    "PLS": Check("model.owpls.OWPLS", table=_numeric_target),
    "Curve Fit": Check(
        "model.owcurvefit.OWCurveFit",
        settings={
            "parameters": {name: (name, 1, False, 0, False, 100) for name in ("a", "b")},
            "expression": "a * x1 + b",
        },
        table=_numeric_target,
    ),
    "CN2 Rule Induction": Check("model.owrules.OWRuleLearner"),
    # Model: files of models
    "Save Model": Check(
        "model.owsavemodel.OWSaveModel",
        extra=_trained("model", TreeLearner(max_depth=4)),
        shows=_saved_tree,
    ),
    "Load Model": Check("model.owloadmodel.OWLoadModel"),
    # Evaluate
    "Test and Score": Check("evaluate.owtestandscore.OWTestAndScore", extra=_learner),
    "Predictions": Check("evaluate.owpredictions.OWPredictions", extra=_model),
    "Confusion Matrix": Check("evaluate.owconfusionmatrix.OWConfusionMatrix", extra=_results),
    "ROC Analysis": Check("evaluate.owrocanalysis.OWROCAnalysis", extra=_results),
    "Performance Curve": Check("evaluate.owliftcurve.OWLiftCurve", extra=_results),
    "Calibration Plot": Check("evaluate.owcalibrationplot.OWCalibrationPlot", extra=_results),
    # Cloud Feature as Predictor: test_cloud_feature_as_predictor.py
    "Feature as Predictor": Check(
        "evaluate.owfeatureaspredictor.OWFeatureAsPredictor", table=_numeric_target
    ),
    "Feature as Predictor: probabilities": Check(
        "evaluate.owfeatureaspredictor.OWFeatureAsPredictor", outcome="crash"
    ),
    # Cloud Parameter Fitter: test_cloud_parameter_fitter.py
    "Parameter Fitter": Check("evaluate.owparameterfitter.OWParameterFitter", extra=_learner),
    # Cloud Permutation Plot: test_cloud_permutation_plot.py
    "Permutation Plot": Check("evaluate.owpermutationplot.OWPermutationPlot", extra=_learner),
    # Unsupervised
    # Cloud Distances: test_cloud_distances.py
    "Distances": Check("unsupervised.owdistances.OWDistances"),
    # Cloud Hierarchical Clustering: test_cloud_hclust.py
    "Hierarchical Clustering": Check(
        "unsupervised.owhierarchicalclustering.OWHierarchicalClustering", extra=_distances
    ),
    "k-Means": Check("unsupervised.owkmeans.OWKMeans"),  # Cloud k-Means: test_cloud_kmeans.py
    "PCA": Check("unsupervised.owpca.OWPCA", timeout=5000),  # Cloud PCA: test_cloud_pca.py
    "t-SNE": Check("unsupervised.owtsne.OWtSNE"),  # Cloud t-SNE: test_cloud_tsne.py
    "MDS": Check("unsupervised.owmds.OWMDS"),  # Cloud MDS: test_cloud_mds.py
    # Cloud Louvain Clustering: test_cloud_louvain.py
    "Louvain Clustering": Check("unsupervised.owlouvainclustering.OWLouvainClustering"),
    "DBSCAN": Check("unsupervised.owdbscan.OWDBSCAN"),
    # Cloud Manifold Learning: test_cloud_manifold_learning.py
    "Manifold Learning": Check("unsupervised.owmanifoldlearning.OWManifoldLearning"),
    # Cloud Correspondence Analysis: test_cloud_correspondence_analysis.py
    "Correspondence Analysis": Check("unsupervised.owcorrespondence.OWCorrespondenceAnalysis"),
    # Cloud Self-Organizing Map: test_cloud_self_organizing_map.py
    "Self-Organizing Map": Check("unsupervised.owsom.OWSOM"),
    # Cloud Distance Map, Cloud Distance Matrix: test_cloud_distance_matrix_and_map.py
    "Distance Map": Check("unsupervised.owdistancemap.OWDistanceMap", extra=_distances),
    "Distance Matrix": Check("unsupervised.owdistancematrix.OWDistanceMatrix", extra=_distances),
    # Cloud Distance Transformation: test_cloud_distance_transformation.py
    "Distance Transformation": Check(
        "unsupervised.owdistancetransformation.OWDistanceTransformation", extra=_distances
    ),
    # Cloud Distance File, Cloud Save Distance Matrix: test_cloud_distance_files.py
    "Save Distance Matrix": Check("unsupervised.owsavedistances.OWSaveDistances", extra=_distances),
    "Distance File": Check("unsupervised.owdistancefile.OWDistanceFile"),
}
