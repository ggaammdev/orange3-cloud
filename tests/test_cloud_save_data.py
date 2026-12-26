"""Cloud Save Data on the in-process machine: to storage (a fake S3) and to this
computer, what it asks before it replaces a file, and what it never does by itself."""

import gzip
import json
import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import test_aws_storage
from conftest import SPEC
from Orange.data import Table
from orangecanvas.scheme.readwrite import literal_dumps

from orangecontrib.cloud.client.errors import CloudCancelled
from orangecontrib.cloud.client.providers.aws_saving import S3Save
from orangecontrib.cloud.gui import downloads
from orangecontrib.cloud.protocol.errors import ErrorCode
from orangecontrib.cloud.widgets.owcloudfile import OWCloudFile
from orangecontrib.cloud.widgets.owcloudsavedata import FORMATS, OWCloudSaveData
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload
from orangecontrib.cloud.widgets.save_targets import Destination


class TestCloudSaveData(test_aws_storage.AwsWidgetTest):
    def setUp(self):
        super().setUp()
        self.bucket = self.provider.aws.storage("orange3-cloud", "eu-west-1").create_bucket(
            "orange3-cloud-0123456789ab"
        )
        self.objects = self.s3.buckets[self.bucket]["objects"]
        self.local = Table("heart_disease")
        self.cloud = self.upload(self.local)
        self.objects.clear()  # its file, if no other test of the class uploaded it before

    def upload(self, table):
        w = self.create_widget(OWCloudUpload)
        self.send_signal(w.Inputs.data, table, widget=w)
        self.finish(w)
        return self.get_output(w.Outputs.data, widget=w)

    def finish(self, w):
        """Wait until nothing runs, also not after a question, which starts a new task
        a moment after the last one ended."""
        for _ in range(5):
            self.wait_for(lambda: w.task is None)
            time.sleep(0.02)
            self.process_events()
        self.wait_for(lambda: w.task is None)

    def saver(self, data=None, **settings):
        w = self.create_widget(OWCloudSaveData, stored_settings=settings)
        w.asked = []
        w.confirm_replace = lambda file: w.asked.append(file) or True
        w.confirm_download = lambda size: w.asked.append(size) or True
        self.send_signal(w.Inputs.data, data or self.cloud, widget=w)
        self.finish(w)
        return w

    def save(self, w):
        w.save_button.click()
        self.finish(w)
        assert not w.Error.active, [str(m) for m in w.Error.active]

    def load(self, where):
        """The rows that Cloud File loads from a URL or path."""
        w = self.create_widget(OWCloudFile)
        if str(where).startswith("s3://"):
            w.set_url(str(where))
        else:
            w.set_local_path(str(where))
        w.load()
        self.finish(w)
        assert not w.Error.active, [str(m) for m in w.Error.active]
        cloud = self.get_output(w.Outputs.data, widget=w)
        return self.session.client.table_rows(cloud.ref.table_id, 0, 1000)

    def assert_same(self, loaded):
        for part in ("attributes", "class_vars", "metas"):
            old, new = getattr(self.local.domain, part), getattr(loaded.domain, part)
            assert [(v.name, type(v)) for v in old] == [(v.name, type(v)) for v in new]
            assert [getattr(v, "values", 0) for v in old] == [getattr(v, "values", 0) for v in new]
        np.testing.assert_array_equal(loaded.X, self.local.X)
        np.testing.assert_array_equal(loaded.Y, self.local.Y)

    def test_saved_files_load_again(self):
        """In the add-on's storage, at another place and here (``test_exports.py`` checks
        all formats)."""
        place = f"s3://{self.bucket}/reports/heart"
        folder = Path(self.state) / "files"
        folder.mkdir()
        for i, compress in ((0, False), (1, True), (2, False)):
            with self.subTest(format=FORMATS[i][1], compress=compress):
                w = self.saver(file_format=i, compress=compress, place=place)
                self.save(w)
                first = w.saved.file.uri
                assert first.startswith(f"s3://{self.bucket}/uploads/saved/heart_disease.")
                assert first.endswith(".gz") == compress
                self.assert_same(self.load(first))
                w.destination = int(Destination.PLACE)
                self.save(w)
                second = first.replace("uploads/saved/heart_disease", "reports/heart")
                assert w.saved.file.uri == second
                w.ask_path = lambda start: str(folder / Path(start).name)
                w.path_button.click()
                self.save(w)
                here = Path(w.saved.file.uri).read_bytes()
                assert here == self.objects[second.split("/", 3)[3]]
                assert here == self.objects[first.split("/", 3)[3]]
                self.assert_same(self.load(w.saved.file.uri))
        files = [name for name in self.objects if not name.endswith(".npz")]
        assert len(files) == 6 + 3 and not self.s3.uploads  # Cloud File uploaded 3
        assert len(list(folder.iterdir())) == 3  # nothing unfinished
        machine_folder = self.folder / "machine" / "downloads"
        assert not list(machine_folder.iterdir())  # nor on the machine

    def test_asks_before_it_replaces(self):
        name = "uploads/saved/mine.tab"
        self.s3._store(self.s3.buckets[self.bucket], name, b"someone's")
        w = self.saver(file_name="mine")
        w.confirm_replace = lambda file: w.asked.append(file) and False
        self.save(w)
        (file,) = w.asked
        assert file.uri == f"s3://{self.bucket}/{name}" and file.size_bytes == 9
        assert self.objects[name] == b"someone's" and w.Information.not_saved.is_shown()

        w.confirm_replace = lambda file: w.asked.append(file) or True
        self.save(w)
        ours = self.objects[name]
        assert len(w.asked) == 2 and ours.startswith(b"diameter")
        self.save(w)  # its own file: replaced without a question, as in Orange
        assert len(w.asked) == 2 and self.objects[name] == ours
        self.s3._store(self.s3.buckets[self.bucket], name, b"changed")  # by someone else
        self.save(w)
        assert len(w.asked) == 3 and self.objects[name] == ours

    def test_autosave(self):
        w = self.saver(file_name="auto")
        assert not self.objects  # off by default
        w.controls.auto_save.click()
        assert not self.objects
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.finish(w)
        assert list(self.objects) == ["uploads/saved/auto.tab"] and w.asked == []
        settings = w.settingsHandler.pack_data(w)
        assert settings["auto_save"] and "secret" not in json.dumps(settings, default=str)
        self.objects.clear()

        # Opening the workflow saves nothing, also not when the machine starts later.
        again = self.saver(**settings)
        assert again.Information.auto_save_off.is_shown() and not again.auto_save
        assert not self.objects
        again.controls.auto_save.click()
        assert not again.Information.auto_save_off.is_shown()

        # It asks nothing by itself: another's file stays.
        self.objects["uploads/saved/auto.tab"] = b"another's"
        self.send_signal(again.Inputs.data, self.cloud, widget=again)
        self.finish(again)
        assert again.asked == [] and again.Warning.not_replaced.is_shown()
        assert self.objects["uploads/saved/auto.tab"] == b"another's"

    def test_autosave_turned_off_without_a_machine(self):
        """What waits for the machine isn't saved any more."""
        w = self.saver(file_name="auto")
        w.controls.auto_save.click()
        self.session.disconnect(forget=False, wait=True)
        self.process_events()
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        assert w.Error.not_connected.is_shown()
        w.controls.auto_save.click()
        assert w.Information.not_saved.is_shown() and not w.Error.active
        self.session.start_machine(spec=SPEC, wait=True)
        self.process_events()
        self.finish(w)
        assert not self.objects and w.saved is None

    def test_large_files_come_here_after_a_question(self):
        path = Path(self.state) / "large.csv"
        patcher = patch.object(downloads, "CONFIRM_DOWNLOAD_BYTES", 1000)
        patcher.start()
        self.addCleanup(patcher.stop)
        w = self.saver(destination=2, file_format=1, local_path=str(path))
        w.confirm_download = lambda size: w.asked.append(size) and False
        self.save(w)
        assert not path.exists() and w.Information.too_large.is_shown()
        assert not list((self.folder / "machine" / "downloads").iterdir())
        w.confirm_download = lambda size: w.asked.append(size) or True
        with patch.object(
            type(self.session.client), "export_table", autospec=True,
            side_effect=type(self.session.client).export_table,
        ) as export:  # fmt: skip
            self.save(w)
        assert export.call_count == 1  # not written again after the question
        assert w.asked == [path.stat().st_size] * 2
        self.assert_same(self.load(path))

    def test_cancel_and_failure_leave_nothing(self):
        w = self.saver(file_name="never")
        w.save_button.click()
        assert w.save_button.text() == "Cancel"
        w.save_button.click()
        self.finish(w)
        assert w.Information.not_saved.is_shown()
        w._stop_tasks()  # wait for the worker thread
        assert not self.objects and not self.s3.uploads

        self.s3.expired_links = 1000
        w = self.saver(file_name="never")
        w.save_button.click()
        self.finish(w)
        assert "refused the file (403 AccessDenied)" in str(w.Error.cloud_error)
        assert "secret" not in str(w.Error.cloud_error) + (w.cloud_error_details or "")
        assert not self.objects and not self.s3.uploads

        here = self.saver(destination=2, local_path=os.path.join(self.state, "no", "x.tab"))
        here.save_button.click()
        self.finish(here)
        assert "There is no folder" in str(here.Error.cloud_error)

    def test_cancelled_when_the_machine_has_just_finished(self):
        """The file that nobody asks for anymore goes, though the job is done."""
        client = type(self.session.client)
        wait = client.wait_for_job

        def finished_first(self, job, on_progress=None, should_cancel=None, **options):
            wait(self, job, on_progress)
            raise CloudCancelled(ErrorCode.CANCELLED, "The job was cancelled.")

        w = self.saver(file_name="never")
        with patch.object(client, "wait_for_job", finished_first):
            w.save_button.click()
            self.finish(w)
        assert "uploads/saved/never.tab" not in self.objects
        assert not list((self.folder / "machine" / "downloads").iterdir())

    def test_too_late_to_cancel(self):
        """While the storage puts the file at its place, Cancel does nothing, and a save
        of new data waits and then replaces the file, which is the widget's own."""
        finishing, finish = threading.Event(), S3Save.finish

        def slowly(save):
            finishing.set()
            time.sleep(0.3)
            finish(save)

        w = self.saver(file_name="mine.tab")
        with patch.object(S3Save, "finish", slowly):
            w.save_button.click()
            self.wait_for(finishing.is_set)
            w.save_button.click()
            self.finish(w)
            assert w.saved is not None and not w.Information.not_saved.is_shown()
            first = self.objects["uploads/saved/mine.tab"]
            w.auto_save = True
            finishing.clear()
            self.send_signal(w.Inputs.data, self.upload(Table("zoo")), widget=w)
            self.wait_for(finishing.is_set)
            self.send_signal(w.Inputs.data, self.upload(Table("iris")), widget=w)
            self.finish(w)
        assert not w.asked and not w.Warning.active and not w.Error.active
        last = self.objects["uploads/saved/mine.tab"]
        assert last.startswith(b"iris\t") and not first.startswith(b"iris\t")

    def test_files_on_this_computer(self):
        """The widget knows its own file under each way to write its path (Qt has slashes
        on Windows too), a link stays a link, and a file keeps who may read it."""
        folder = Path(self.state)
        w = self.saver(file_format=1)
        w.ask_path = lambda start: f"{folder}//mine.csv"
        w.path_button.click()
        self.save(w)
        self.save(w)
        assert not w.asked and w.saved.file.uri == str(folder / "mine.csv")
        (folder / "mine.csv").chmod(0o600)
        (folder / "link.csv").symlink_to(folder / "mine.csv")
        w = self.saver(destination=2, file_format=1, local_path=str(folder / "link.csv"))
        (folder / "mine.csv").write_text("old")
        self.save(w)
        assert len(w.asked) == 1 and (folder / "link.csv").is_symlink()
        assert (folder / "mine.csv").stat().st_mode & 0o777 == 0o600
        self.assert_same(self.load(folder / "mine.csv"))

    def test_places(self):
        w = self.saver()

        def enter(edit, text):
            edit.setText(text)
            edit.editingFinished.emit()

        w.places.buttons[1].click()
        assert w.place_edit.isEnabled() and not w.name_edit.isEnabled()
        for text in ("https://x.example/a.csv?sig=secret", "gs://bucket/a.csv", "s3://bucket"):
            enter(w.place_edit, text)
            assert w.Error.no_place.is_shown() and w.place == ""
        assert "secret" not in literal_dumps(w.settingsHandler.pack_data(w))
        enter(w.place_edit, f"s3://{self.bucket}/folder/")
        assert not w.Error.no_place.is_shown()
        self.save(w)
        assert list(self.objects) == ["folder/heart_disease.tab"]
        enter(w.place_edit, f" S3://{self.bucket}/x.csv")
        assert w.target() == f"s3://{self.bucket}/x.tab"
        w.places.buttons[0].click()
        enter(w.name_edit, "a/b")
        assert w.Error.no_place.is_shown() and w.file_name == ""
        with patch.object(type(self.provider), "stores_uploads", False):
            w.show_state()
            assert w.current_destination() is Destination.COMPUTER
            assert not w.storage_button.isEnabled() and w.destination == 0
            enter(w.place_edit, "HTTPS://x.example/a.csv?sig=secret")
            assert w.place == "" and w.Error.no_place.is_shown()

    def test_new_storage_after_a_question(self):
        self.s3.buckets.clear()
        w = self.saver(file_name="first")
        w.confirm_create_bucket = lambda message: w.asked.append(message) or True
        self.save(w)
        (bucket,) = self.s3.buckets
        assert bucket in w.asked[0]
        assert list(self.s3.buckets[bucket]["objects"]) == ["uploads/saved/first.tab"]

    def test_autosave_asks_nothing_about_new_storage(self):
        self.s3.buckets.clear()
        w = self.saver(file_name="auto")
        w.confirm_create_bucket = lambda message: w.asked.append(message) or True
        w.controls.auto_save.click()
        self.send_signal(w.Inputs.data, self.cloud, widget=w)
        self.finish(w)
        assert w.asked == [] and not self.s3.buckets
        assert "Click Save to create it" in str(w.Warning.no_storage)
        self.save(w)  # the click may ask
        assert len(w.asked) == 1 and not w.Warning.no_storage.is_shown()
        assert len(self.s3.buckets) == 1

    def test_local_data(self):
        w = self.saver(self.local)
        assert w.Error.local_data.is_shown() and not w.save_button.isEnabled()

    def test_gzip(self):
        w = self.saver(compress=True, add_type_annotations=False)
        self.save(w)
        (data,) = self.objects.values()
        lines = gzip.decompress(data).decode().splitlines()
        assert lines[0].startswith("diameter narrowing\tage") and len(lines) == 304
