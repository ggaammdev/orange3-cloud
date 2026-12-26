"""Orange's Apply Domain on cloud tables, with a cloud table as the template: the machine computes
the template's columns for the other table with what it learned from the template."""

import numpy as np
from Orange.data import Table
from Orange.preprocess import Discretize, Impute, Normalize, ProjectPCA
from Orange.preprocess.discretize import EqualFreq
from Orange.preprocess.preprocess import PreprocessorList
from Orange.widgets.data.owfeatureconstructor import ContinuousDescriptor, DiscreteDescriptor
from Orange.widgets.data.owtransform import OWTransform
from step_widgets import StepWidgetTest

from orangecontrib.cloud.data.remote_table import is_cloud_table
from orangecontrib.cloud.widgets.owcloudkmeans import OWCloudKMeans
from orangecontrib.cloud.widgets.owcloudpreprocess import OWCloudPreprocess


class TestApplyDomain(StepWidgetTest):
    __test__ = True

    def setUp(self):
        super().setUp()
        heart = Table("heart_disease")
        self.local, self.other = heart[::2].copy(), heart[1::2].copy()
        self.template, self.rest = self.upload(self.local), self.upload(self.other)

    def preprocessed(self, recipe):
        """The template after a recipe, here and on the machine."""
        w = self.create_widget(OWCloudPreprocess)
        self.send_signals(
            [(w.Inputs.data, self.template), (w.Inputs.preprocessor, recipe)], widget=w
        )
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w)
        return recipe(self.local), self.get_output(w.Outputs.preprocessed_data, widget=w)

    def applied(self, template, data):
        w = self.create_widget(OWTransform)
        self.send_signals([(w.Inputs.data, data), (w.Inputs.template_data, template)], widget=w)
        self.wait_until_finished(w, timeout=60000)
        assert not self.messages(w)
        return self.get_output(w.Outputs.transformed_data, widget=w)

    def test_learned_columns(self):
        """Components, cut points, ... and columns that Orange computes from them, and a step
        after Apply Domain, are those of Orange on all rows."""
        components = PreprocessorList([Impute(), Normalize(), ProjectPCA(n_components=2)])
        for recipe, formula, last in (
            (components, ContinuousDescriptor("s", "PC1 - 2 * PC2", 3), "s * 2"),
            (
                Discretize(EqualFreq(3)),
                DiscreteDescriptor("old", "a if str(age)[:1] == '<' else b", ("a", "b"), False),
                "old == 'a'",
            ),
        ):
            results = []
            for table, data in zip(self.preprocessed(recipe), (self.other, self.rest), strict=True):
                applied = self.applied(self.feature_constructor(table, formula), data)
                after = ContinuousDescriptor("t", last, 3)
                results.append(self.feature_constructor(applied, after))
            expected, cloud = results
            got = self.rows(cloud)
            assert cloud.ref.n_rows == len(got) == len(self.other)
            assert [v.name for v in got.domain.attributes] == [
                v.name for v in expected.domain.attributes
            ]
            np.testing.assert_allclose(got.X, expected.X, atol=1e-9)
            np.testing.assert_array_equal(got.Y, expected.Y)

    def test_columns_without_a_formula(self):
        """Clusters are known only for the template's rows: for others they are missing."""
        w, (clustered, _) = self.run_widget(OWCloudKMeans, self.template, k=3, optimize_k=False)
        assert is_cloud_table(clustered), self.messages(w)
        applied = self.applied(clustered, self.rest)
        assert is_cloud_table(applied) and "Cluster" in applied.domain
        got = self.rows(applied)
        assert np.isnan(got.get_column("Cluster")).all()
        np.testing.assert_array_equal(got.X, self.other.X)

    def test_template_is_gone(self):
        _, template = self.preprocessed(Normalize())
        applied = self.applied(template, self.rest)
        self.client.delete_table(self.template.ref.table_id)
        for info in self.client.list_tables():
            if info.parent_id == self.template.ref.table_id:
                self.client.delete_table(info.id)
        with self.assertRaisesRegex(Exception, "Template Data of Apply Domain"):
            self.rows(applied)
