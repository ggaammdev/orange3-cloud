"""Cloud Data Info: the numbers of Orange's Data Info and Feature Statistics, and where a
table comes from after several steps, also when its parents are gone."""

import importlib
import inspect
import pkgutil
import re
from types import SimpleNamespace

import numpy as np
from Orange.data import ContinuousVariable, DiscreteVariable, Domain, StringVariable, Table
from Orange.preprocess.preprocess import Preprocess
from Orange.widgets.data.owdatainfo import OWDataInfo
from step_widgets import StepWidgetTest, small_table

from orangecontrib.cloud.client.providers.saving import SAVED_FOLDER
from orangecontrib.cloud.client.providers.uploads import object_name
from orangecontrib.cloud.data.remote_table import RemoteTable
from orangecontrib.cloud.protocol import recipes
from orangecontrib.cloud.protocol.recipes.other_tables import TablesRecipe
from orangecontrib.cloud.protocol.tables import StatsKind, StatsRequest
from orangecontrib.cloud.widgets.owcloudcreateinstance import OWCloudCreateInstance
from orangecontrib.cloud.widgets.owclouddatainfo import (
    WIDGET_NAMES,
    OWCloudDataInfo,
    missing_text,
    source_text,
    step_text,
)
from orangecontrib.cloud.widgets.owcloudkmeans import OWCloudKMeans


class TestCloudDataInfo(StepWidgetTest):
    __test__ = True

    def info(self, data):
        w, _ = self.run_widget(OWCloudDataInfo, data)
        assert not w.Error.active, [str(m) for m in w.Error.active]
        return w

    def both(self, local):
        """What both widgets say of a table, without this one's further lines."""
        w = self.info(self.upload(local))
        orange = self.create_widget(OWDataInfo)
        self.send_signal(orange.Inputs.data, local, widget=orange)
        ours = {k: v for k, v in w.data_desc.items() if k not in ("Memory", "Source", "Steps")}
        theirs = dict(orange.data_desc)
        for old, new in (
            ("<br/>", " "),
            ("{', '.join(sparseness)}", "features"),  # Orange 3.41 forgot an "f"
            ("~", ""),  # Orange 3.39 shows it until it has counted the rows
        ):
            theirs = {name: text.replace(old, new) for name, text in theirs.items()}
        return w, ours, theirs

    def test_same_as_orange(self):
        x, y = ContinuousVariable("x"), ContinuousVariable("y")
        a, b = DiscreteVariable("a", values="pqr"), DiscreteVariable("b", values="st")
        rng = np.random.default_rng(1)
        X = rng.choice([0.0, 1.0, np.nan], (50, 2))
        one_text = small_table()
        one_text = one_text.transform(
            Domain(
                one_text.domain.attributes, one_text.domain.class_vars, one_text.domain.metas[:2]
            )
        )
        sparse = Table.from_numpy(Domain([x, y]), np.nan_to_num(X)).to_sparse()
        tables = (
            Table("heart_disease"),
            Table("iris"),
            one_text,
            sparse,
            Table.from_numpy(Domain([x], [a, b]), X[:, :1], np.nan_to_num(X)),
            Table.from_numpy(Domain([a], [x, y]), X[:, :1], X),
            Table.from_numpy(Domain([a, b]), np.nan_to_num(X)),
        )
        for local in tables:
            with self.subTest(table=local.name, domain=str(local.domain)):
                _, ours, theirs = self.both(local)
                # Singular and plural: Orange says "in feature", and its "missing" is the
                # same number.
                missing = (found.pop("Missing data") for found in (ours, theirs))
                numbers = [re.findall(r"[\d.%]+", text) for text in missing]
                assert numbers[0] == numbers[1]
                assert ours == theirs

    def test_missing_texts_as_in_feature_statistics(self):
        """Orange's Data Info counts them once for each text column."""
        local = small_table()
        cloud = self.upload(local)
        w = self.info(cloud)
        request = StatsRequest(kind=StatsKind.BASIC)
        columns = self.client.stats(cloud.ref.table_id, request)["columns"]
        metas = sum(column["missing"] for index, column in columns.items() if index < 0)
        features = sum(column["missing"] for index, column in columns.items() if 0 <= index < 5)
        assert metas == sum(np.sum(local.metas[:, i] == "") for i in (0, 2)) + np.sum(
            np.isnan(local.metas[:, 1].astype(float))
        )
        text = w.data_desc["Missing data"]
        assert f"{metas} ({metas / 1200:.1%}) in meta variables" in text
        assert f"{features} ({features / 2000:.1%}) in features" in text
        nothing = {"missing": 0, "cells": 0}
        assert missing_text(dict.fromkeys(("attributes", "class_vars", "metas"), nothing)) == "none"

    def test_source_and_steps(self):
        w = self.info(self.data)  # loaded by Cloud File from an address or a file
        source = self.client.table_info(self.data.ref.table_id).source
        expected = "this computer" if source.startswith("upload:") else source
        assert w.data_desc["Source"] == expected and w.data_desc["Steps"] == ["none"]
        size = self.client.table_info(self.data.ref.table_id).memory_bytes
        assert size and "on the machine" in w.data_desc["Memory"]

        _, (with_row, _) = self.run_widget(OWCloudCreateInstance, self.data)
        _, (with_row, _) = self.run_widget(OWCloudCreateInstance, with_row)
        selected = with_row[:, :2]
        _, (clusters, *_) = self.run_widget(OWCloudKMeans, selected, optimize_k=False)
        for info in self.client.list_tables():
            if info.id not in (self.data.ref.table_id, clusters.ref.table_id):
                self.client.delete_table(info.id)  # as the machine may do for room
        w = self.info(clusters)
        steps = w.data_desc["Steps"]
        assert w.data_desc["Source"] == expected
        assert steps == [
            "1. Cloud Create Instance",
            "2. Cloud Create Instance",
            "3. Columns changed: 2 columns",
            "4. Cloud k-Means",
        ]

    def test_attributes_and_text(self):
        local = Table("iris")
        local.name = "<b>bold</b>"
        local.attributes = {"Author": "R. A. <i>Fisher</i>", "long": "x " * 1000}
        w = self.info(self.upload(local))
        assert "&lt;b&gt;bold" in w.description.text() and "<i>" not in w.attributes.text()
        assert len(w.data_attrs["long"]) <= 600 and w.data_attrs["Author"].endswith("</i>")
        w.send_report()
        self.send_signal(w.Inputs.data, None, widget=w)
        assert w.description.text() == "No data." and not w.data_attrs
        self.send_signal(w.Inputs.data, local, widget=w)
        assert w.Error.cloud_error.is_shown()

    def test_text_only(self):
        domain = Domain([], None, [StringVariable("s")])
        metas = np.array([["a"], [""], ["b"]], dtype=object)
        local = Table.from_numpy(domain, np.zeros((3, 0)), metas=metas)
        w, ours, theirs = self.both(local)
        assert isinstance(w.data, RemoteTable) and ours["Metas"] == theirs["Metas"] == "1 text"
        assert ours["Missing data"] == "1 (33.3%) in meta variables"


def test_source_text():
    """Files from this computer reach a cloud machine through the add-on's storage."""

    def text(origin):
        return source_text(SimpleNamespace(origin=origin))

    uploaded = object_name("data.csv", 5, 1)
    assert text(f"gs://bucket/{uploaded}") == text("upload:u-1") == "this computer"
    for address in ("https://x.example/uploads/2024/a.csv", f"s3://b/{SAVED_FOLDER}a.csv"):
        assert text(address) == address


def test_every_step_has_a_name():
    """The recipes of the Cloud widgets, by the names that the machine gives them."""
    modules = [
        importlib.import_module(f"{recipes.__name__}.{module.name}")
        for module in pkgutil.iter_modules(recipes.__path__)
    ]
    names = {
        name
        for module in modules
        for name, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__ and issubclass(cls, Preprocess)
        and not name.startswith("_") and cls is not TablesRecipe
    }  # fmt: skip
    assert len(names) > 20 and not names - WIDGET_NAMES.keys()
    assert step_text("preprocess: Impute, Normalize") == "Cloud Preprocess: Impute, Normalize"
    assert step_text("filter: Values") == "Rows filtered" and step_text("job: new") == "job: new"
