"""Orange's viewers of models that were trained on the machine, without the machine: what it adds
to a model, and what the add-on makes of it after the download. ``test_supported_widgets.py``
compares every viewer with the machine's server."""

import numpy as np
from Orange.classification import LogisticRegressionLearner, RandomForestLearner
from Orange.data import DiscreteVariable, Domain, Table
from Orange.widgets.tests.base import WidgetTest
from Orange.widgets.visualize import ownomogram, owpythagorastree, owpythagoreanforest, owtreeviewer
from widget_checks import shown_nomogram

from orangecontrib.cloud.data.viewer_data import for_viewers as after_download
from orangecontrib.cloud.protocol.pickles import dumps, loads
from orangecontrib.cloud.server.ops import viewer_data


def downloaded(learner, data):
    """The model as Cloud Learner gives it, and how much larger it is than without what the
    viewers need."""
    model = learner(data)
    size = len(dumps(model))
    pickled = dumps(viewer_data.for_viewers(model, data))
    return after_download(loads(pickled)), len(pickled) - size


def uneven_table():
    """Missing values, a skewed column, one that is mostly missing, and a class that is in no
    row."""
    heart = Table("heart_disease")
    target = DiscreteVariable("narrowing", values=("0", "1", "2"))
    data = heart.transform(Domain(heart.domain.attributes, target)).copy()
    with data.unlocked():
        data.X[:, 0] = np.exp(np.arange(len(data)) / 40)
        data.X[: len(data) * 2 // 3, 1] = np.nan
        data.Y[:] = heart.Y
    return data


class TestModelViewers(WidgetTest):
    def nomogram(self, model):
        w = self.create_widget(ownomogram.OWNomogram)
        self.send_signal(w.Inputs.classifier, model, widget=w)
        return shown_nomogram(w)

    def test_nomogram(self):
        """The axes and the markers come from all rows, which the model hasn't."""
        data = uneven_table()
        learner = LogisticRegressionLearner()
        viewer_data.BLOCK_CELLS, cells = 1, viewer_data.BLOCK_CELLS  # blocks of 1000 rows
        self.addCleanup(setattr, viewer_data, "BLOCK_CELLS", cells)
        data = Table.concatenate([data] * 5)
        model, more = downloaded(learner, data)
        assert self.nomogram(model) == self.nomogram(learner(data))
        assert len(model.original_data) < 30 and more < 10_000

    def test_trees_of_a_forest(self):
        """The trees are drawn, and selecting one of their nodes doesn't fail."""
        learner = RandomForestLearner(n_estimators=3, random_state=0)
        model, more = downloaded(learner, Table("heart_disease"))
        assert more < 10_000
        forest = self.create_widget(owpythagoreanforest.OWPythagoreanForest)
        self.send_signal(forest.Inputs.random_forest, model, widget=forest)
        forest.list_view.setCurrentIndex(forest.forest_model.index(1))
        tree = self.get_output(forest.Outputs.tree, widget=forest)
        for viewer in (owpythagorastree.OWPythagorasTree, owtreeviewer.OWTreeGraph):
            w = self.create_widget(viewer)
            self.send_signal(w.Inputs.tree, tree, widget=w)
            for item in w.scene.items():
                item.setSelected(True)  # the last leaves too
            w.commit() if hasattr(w, "commit") else w.update_selection()
            annotated = self.get_output(w.Outputs.annotated_data, widget=w)
            assert len(annotated) >= tree.skl_model.get_n_leaves()
