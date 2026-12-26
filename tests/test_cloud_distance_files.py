"""Cloud Save Distance Matrix and Cloud Distance File on the in-process machine: a saved matrix
loads again unchanged, from storage (a fake S3) and from this computer, in both formats, and the
other Cloud widgets take it. Files of Orange give what Orange's Distance File reads."""

import concurrent.futures
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_aws_storage
from conftest import SPEC
from Orange.data import Domain, Table
from Orange.distance import Euclidean, PearsonR
from Orange.misc import DistMatrix
from Orange.widgets.unsupervised.owdistancefile import OWDistanceFile
from orangecanvas.scheme.readwrite import literal_dumps, literal_loads
from test_cloud_distance_matrix_and_map import table

from orangecontrib.cloud.data.remote_table import resolve
from orangecontrib.cloud.protocol.distances import CellsRequest
from orangecontrib.cloud.widgets.owclouddistancefile import OWCloudDistanceFile, file_type
from orangecontrib.cloud.widgets.owclouddistancemap import OWCloudDistanceMap
from orangecontrib.cloud.widgets.owclouddistancematrix import OWCloudDistanceMatrix
from orangecontrib.cloud.widgets.owclouddistances import PEARSON, OWCloudDistances
from orangecontrib.cloud.widgets.owclouddistancetransformation import (
    OWCloudDistanceTransformation,
)
from orangecontrib.cloud.widgets.owcloudhierarchicalclustering import OWCloudHierarchicalClustering
from orangecontrib.cloud.widgets.owcloudmds import OWCloudMDS
from orangecontrib.cloud.widgets.owcloudsavedistancematrix import (
    FORMATS,
    OWCloudSaveDistanceMatrix,
)
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload
from orangecontrib.cloud.widgets.save_targets import Destination


class TestCloudDistanceFiles(test_aws_storage.AwsWidgetTest):
    def setUp(self):
        super().setUp()
        self.bucket = self.provider.aws.storage("orange3-cloud", "eu-west-1").create_bucket(
            "orange3-cloud-0123456789ab"
        )
        self.objects = self.s3.buckets[self.bucket]["objects"]

    @property
    def client(self):
        return self.session.client

    def finish(self, w):
        for _ in range(5):
            self.wait_for(lambda: w.task is None and getattr(w, "loader", w).task is None)
            self.process_events()

    def messages(self, w):
        return ["".join(str(m)) for m in (*w.Error.active, *w.Warning.active)]

    def run_widget(self, cls, data, **settings):
        """The widget after it got the data or distances, and its first output."""
        w = self.create_widget(cls, stored_settings=settings)
        name = "data" if isinstance(data, Table) else "distances"
        self.send_signal(getattr(w.Inputs, name), data, widget=w)
        self.finish(w)
        outputs = w.get_signals("outputs")
        return w, self.get_output(outputs[0].name, widget=w) if outputs else None

    def distances(self, **settings):
        """Distances of a table, whose texts are names of its rows."""
        local = table()
        domain = Domain(local.domain.attributes, None, local.domain.metas[1:])
        local = local.transform(domain)
        local.name = "data"
        _, cloud = self.run_widget(OWCloudUpload, local)
        w, distances = self.run_widget(OWCloudDistances, cloud, **settings)
        assert not w.Error.active
        return distances

    def save(self, w):
        w.confirm_replace = lambda file: True
        w.save_button.click()
        self.finish(w)
        assert not w.Error.active, self.messages(w)
        return w.saved.file.uri

    def load(self, where, **settings):
        """The widget after it loaded the file, and its output."""
        w = self.create_widget(OWCloudDistanceFile, stored_settings=settings)
        w.set_url(where) if "://" in where else w.set_local_path(where)
        w.load_button.click()
        self.finish(w)
        return w, self.get_output(w.Outputs.distances, widget=w)

    def local_path(self, name):
        return str(Path(self.state) / name)

    def test_saved_matrix_loads_unchanged(self):
        """Between rows and columns, in the add-on's storage, at another place and here."""
        for settings in ({"axis": 0}, {"axis": 1, "metric_id": PEARSON}):
            distances = self.distances(**settings)
            matrix = distances.download(self.client)
            for file_format, (fmt, _) in enumerate(FORMATS):
                with self.subTest(settings=settings, format=fmt):
                    place = f"s3://{self.bucket}/reports/"
                    w, _ = self.run_widget(
                        OWCloudSaveDistanceMatrix, distances, file_format=file_format, place=place
                    )
                    name = f"data distances.{fmt.value}"
                    places = [self.save(w)]
                    assert places[0] == f"s3://{self.bucket}/uploads/saved/{name}"
                    w.destination = int(Destination.PLACE)
                    places.append(self.save(w))
                    assert places[1] == place + name
                    w.destination = int(Destination.COMPUTER)
                    w.local_path = self.local_path(name)
                    places.append(self.save(w))
                    warned = "".join(self.messages(w))
                    for where in places:
                        w, new = self.load(where)
                        assert not self.messages(w) and str(new).startswith("data distances ")
                        np.testing.assert_array_equal(new.download(self.client), matrix)
                        names = self.names(distances)
                        assert self.names(new) == names
                        is_rows = distances.axis == "rows" or fmt.value == "xlsx"
                        assert new.axis == ("rows" if is_rows else "columns")
                        assert new.labels == (None if is_rows else distances.labels)
                    assert ("doesn't say that these are distances between columns" in warned) == (
                        distances.axis == "columns" and fmt.value == "xlsx"
                    )
        assert not list((self.folder / "machine" / "downloads").iterdir())

    def names(self, distances):
        """The labels that Cloud Distance Matrix shows first."""
        info = self.client.distance_matrix(distances.object_id)
        n = distances.n_items
        request = CellsRequest(rows=(0, n), columns=(0, 1), labels=info.label)
        return self.client.distance_cells(distances.object_id, request).row_labels.texts

    def test_same_as_orange(self):
        """Files that Orange writes, but for those that it reads wrong itself."""
        rows = Table("iris")[::10]
        named = Table("zoo")[:20]
        triangle = np.array(Euclidean(rows))
        triangle[np.triu_indices(len(rows), 1)] = np.nan
        for name, matrix in (
            ("euclidean.dst", Euclidean(rows)),
            ("named.dst", Euclidean(named)),
            ("other.dst", DistMatrix(np.random.default_rng(0).random((9, 9)))),
            ("other.xlsx", DistMatrix(np.random.default_rng(0).random((9, 9)))),
            ("triangle.dst", DistMatrix(triangle)),
        ):
            path = self.local_path(name)
            matrix.save(path)
            for auto_symmetric in (True, False):
                with self.subTest(name, auto_symmetric=auto_symmetric):
                    orange = self.create_widget(OWDistanceFile)
                    orange.auto_symmetric = auto_symmetric
                    orange.add_path(path)
                    orange.open_file()
                    expected = self.get_output(orange.Outputs.distances, widget=orange)
                    w, distances = self.load(path, auto_symmetric=auto_symmetric)
                    np.testing.assert_array_equal(distances.download(self.client), expected)
                    if expected.row_items is not None:
                        labels = expected.row_items.metas[:, 0].tolist()
                        assert self.names(distances) == labels
                    assert w.Warning.missing.is_shown() == (
                        name == "triangle.dst" and not auto_symmetric
                    )

    def test_other_widgets_take_it(self):
        path = self.local_path("zoo.dst")
        zoo = Table("zoo")[:30]
        Euclidean(zoo).save(path)
        _, distances = self.load(path)
        for cls in (OWCloudDistanceMatrix, OWCloudDistanceMap, OWCloudDistanceTransformation):
            w, _ = self.run_widget(cls, distances)
            assert not self.messages(w)
        selection = (30, "rows"), [(2, 5)]
        w, _ = self.run_widget(OWCloudDistanceMatrix, distances, selection=selection)
        chosen = self.get_output(w.Outputs.selected_data, widget=w)
        chosen = self.client.table_rows(resolve(chosen, self.client, distances.machine_id), 0, 9)
        assert chosen.metas[:, 0].tolist() == zoo.metas[2:5, 0].tolist()
        for cls in (OWCloudHierarchicalClustering, OWCloudMDS):
            w, output = self.run_widget(cls, distances)
            assert not self.messages(w), self.messages(w)
            rows = self.client.table_rows(resolve(output, self.client, distances.machine_id), 0, 99)
            assert rows.metas[:, 0].tolist() == zoo.metas[:, 0].tolist()

        # Between columns, the table has no rows.
        self.save_columns(path := self.local_path("columns.dst"), zoo)
        _, distances = self.load(path)
        assert distances.axis == "columns" and len(distances.labels) == 16
        for cls in (OWCloudDistanceMap, OWCloudHierarchicalClustering, OWCloudMDS):
            w, output = self.run_widget(cls, distances)
            assert not self.messages(w), self.messages(w)
        assert [str(label) for label in output.metas[:, 0]] == list(distances.labels)

    @staticmethod
    def save_columns(path, data):
        names = [var.name for var in data.domain.attributes]
        matrix = np.asarray(PearsonR(data, axis=0))
        lines = ["\t".join([name, *map(str, row)]) for name, row in zip(names, matrix, strict=True)]
        Path(path).write_text("\n".join([f"{len(names)} axis=0 row_labels asymmetric", *lines]))

    def test_reopened_workflow(self):
        """It takes the matrix that is still there, unless the option is another one."""
        path = self.local_path("iris.dst")
        Euclidean(Table("iris")[::10]).save(path)
        w, distances = self.load(path)
        settings = literal_loads(literal_dumps(w.settingsHandler.pack_data(w)))
        with patch.object(type(self.client), "load_distances", side_effect=AssertionError):
            again = self.create_widget(OWCloudDistanceFile, stored_settings=settings)
            self.finish(again)
        assert self.get_output(again.Outputs.distances, widget=again) == distances
        assert "Distances between 15 rows" in again.info_label.text()

        again.controls.auto_symmetric.click()
        self.finish(again)
        new = self.get_output(again.Outputs.distances, widget=again)
        assert new.object_id != distances.object_id and not self.messages(again)
        again.onDeleteWidget()  # the matrix stays for the workflow
        concurrent.futures.wait(self.session._clean_ups)
        self.client.object_info(new.object_id)
        assert distances.table.ref.table_id not in {t.id for t in self.client.list_tables()}
        # Saved after another change: loaded again, and the last one is deleted.
        settings = again.settingsHandler.pack_data(again)
        for symmetric in (True, False):  # the second time, it is gone
            stored = {**settings, "auto_symmetric": symmetric}
            w = self.create_widget(OWCloudDistanceFile, stored_settings=stored)
            self.finish(w)
            last = self.get_output(w.Outputs.distances, widget=w)
            assert last.n_items == 15 and last.object_id != new.object_id

    def test_connection_lost(self):
        path = self.local_path("iris.dst")
        Euclidean(Table("iris")[::10]).save(path)
        w = self.create_widget(OWCloudDistanceFile)
        w.set_local_path(path)
        self.session.disconnect(forget=False, wait=True)
        self.process_events()
        w.load()
        assert w.Error.not_connected.is_shown()
        self.session.start_machine(wait=True, spec=SPEC)
        self.process_events()
        self.finish(w)
        assert self.get_output(w.Outputs.distances, widget=w).n_items == 15
        assert not self.messages(w)

    def test_refused_files(self):
        path = self.local_path("large.dst")
        Path(path).write_text("200000\n0\n")
        w, distances = self.load(path)  # it isn't uploaded
        assert "200,000 items, which need about 298.0 GB" in "".join(self.messages(w))
        assert distances is None and not self.objects
        for name, text, message in (
            ("no.dst", "nothing", "must begin with dimension"),
            ("half.dst", "3\n0\n1\t0\n", "from half: the file ends after 2 of 3 rows"),
            ("no.xlsx", "nothing", "from no: the file is damaged"),
            ("no.csv", "0,1\n1,0\n", "must be a Distance File (.dst) or an Excel file"),
        ):
            Path(self.local_path(name)).write_text(text)
            w, distances = self.load(self.local_path(name))
            (shown,) = self.messages(w)
            assert message in shown and distances is None
        for url in ("ftp://x.org/a.dst", "https://me:secret@x.org/a.dst"):
            w, _ = self.load(url)
            assert w.Error.source_error.is_shown() and not w.load_button.isEnabled()
        assert file_type("https://x.org/a%20b.XLSX?sig=1.dst")[1].value == "xlsx"

    def test_refused_saves(self):
        distances = self.distances()
        self.objects.clear()
        large = replace(distances, n_items=16_384)
        w, _ = self.run_widget(OWCloudSaveDistanceMatrix, large, file_format=1)
        w.save_button.click()
        self.finish(w)
        assert "at most 16,384 columns, and one is needed" in "".join(self.messages(w))
        self.client.delete_object(distances.object_id)
        w.controls.file_format.setCurrentIndex(0)
        w.controls.file_format.activated.emit(0)
        assert w.target() == "data distances.dst"
        w.save_button.click()
        self.finish(w)
        (message,) = self.messages(w)
        assert "no longer available" in message and not self.objects
