"""Cloud Upload, Cloud Download and Cloud Save Data with a real machine on Google
Cloud, AWS and Azure (opt-in; the docs' checklists have the commands). Each test starts
a Small machine from the settings and drives the widgets: a table of about 200 MB goes
up and comes back unchanged; files of every format load again as the same table; and
saves that replace, are refused or are cancelled leave the storage as they should. In
the end the machine and the test's files are deleted, and nothing of them is left."""

import io
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from Orange.data import (
    ContinuousVariable,
    DiscreteVariable,
    Domain,
    StringVariable,
    Table,
    TimeVariable,
)
from Orange.widgets.tests import base  # not WidgetTest itself: pytest would collect it
from test_azure_provider import check_nothing_left as nothing_left_on_azure
from test_cloud_upload_download import assert_identical, everything
from test_demo import (
    ROOT,
    aws_client,
    labelled_disks,
    load_script,
    nothing_left_on_aws,
    print_boot,
)
from test_exports import assert_same, full_table

from orangecontrib.cloud.client.api import CloudClient
from orangecontrib.cloud.client.errors import CloudNotFoundError
from orangecontrib.cloud.client.providers.gcp_compute import NotFoundError
from orangecontrib.cloud.client.providers.saving import PART_BYTES
from orangecontrib.cloud.client.session import CloudSession, HandleStore
from orangecontrib.cloud.settings import CloudSettings, ProviderSettings
from orangecontrib.cloud.widgets import save_targets
from orangecontrib.cloud.widgets.owclouddownload import OWCloudDownload
from orangecontrib.cloud.widgets.owcloudfile import OWCloudFile
from orangecontrib.cloud.widgets.owcloudsavedata import FORMATS, OWCloudSaveData
from orangecontrib.cloud.widgets.owcloudupload import OWCloudUpload
from orangecontrib.cloud.widgets.save_targets import Destination

CSV = 1  # in FORMATS
PARQUET = 2


def large_table(n=800_000):
    """About 200 MB, with text, time and other metas and missing values; more than two
    parts of an upload as CSV."""
    rng = np.random.default_rng(0)
    numbers = [ContinuousVariable(f"x{i}") for i in range(10)]
    kind = DiscreteVariable("kind", values=("low", "high", "in, between"))
    when = TimeVariable("when", have_date=True, have_time=True)
    metas = [
        StringVariable("text"),
        TimeVariable("day", have_date=True),
        ContinuousVariable("amount"),
    ]
    domain = Domain([*numbers, kind, when], DiscreteVariable("target", ("no", "yes")), metas)
    X = np.empty((n, 12))
    X[:, :10] = rng.normal(size=(n, 10))
    X[:, 10], X[:, 11] = rng.integers(0, 3, n), rng.integers(-(10**9), 2 * 10**9, n)
    X[rng.random(X.shape) < 0.02] = np.nan
    Y = rng.integers(0, 2, n).astype(float)
    Y[::1000] = np.nan
    M = np.empty((n, 3), dtype=object)
    M[:, 0] = [f'row {i}: "naïve", 数据' if i % 50 else "" for i in range(n)]
    M[:, 1], M[:, 2] = 86400.0 * rng.integers(0, 20_000, n), rng.normal(size=n)
    M[::70, 1:] = np.nan
    table = Table.from_numpy(domain, X, Y, M)
    table.name = "large"
    return table


class RealSaving:
    """The test, for the class of each cloud."""

    PROVIDER = ""
    MACHINE = ""  #: its Small size
    ACCOUNT = REGION = ""  #: the environment variables with them

    def setUp(self):
        super().setUp()
        providers = {self.PROVIDER: self.settings()}
        if os.environ.get("ORANGE3_CLOUD_GCP_PROJECT"):  # for the development image
            google = os.environ["ORANGE3_CLOUD_GCP_PROJECT"], os.environ["ORANGE3_CLOUD_GCP_REGION"]
            providers.setdefault("gcp", ProviderSettings(*google))
        # If this process dies, the machine stops itself.
        CloudSettings(self.PROVIDER, 900, 3 * 3600, providers=providers).save()
        self.folder = Path(os.environ["ORANGE3_CLOUD_STATE_DIR"])
        self.folder.mkdir(parents=True, exist_ok=True)
        self.name = f"orange3-cloud-test-{os.urandom(4).hex()}"
        self.made = []  # the files of this test in the storage
        self.session = CloudSession(store=HandleStore(self.folder / "machine.json"))
        self._previous, CloudSession._instance = CloudSession._instance, self.session

    def tearDown(self):
        super().tearDown()  # closes the widgets first
        self.session.shutdown()
        CloudSession._instance = self._previous

    def settings(self):
        account, region = os.environ[self.ACCOUNT], os.environ[self.REGION]
        return ProviderSettings(account, region, machine_type=self.MACHINE)

    # What the storage has: ``places`` is the provider's ``StoragePlaces``

    def root(self, places):
        """The address of the add-on's own storage (``None``: there is none yet)."""

    def files(self, places):
        """Address -> version of all files in the add-on's own storage."""

    def unfinished(self, places, save):
        """What the storage has of files that weren't finished, among them ``save``."""

    def check_no_machine(self, provider, handle):
        """Nothing of the machine is left."""

    # Driving the widgets

    def wait_for(self, condition, timeout=1200):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, "timed out"
            self.process_events()
            time.sleep(0.02)

    def finish(self, w):
        """Wait until nothing runs, also not after a question, which starts a new task a
        moment after the last one ended."""
        for _ in range(5):
            self.wait_for(lambda: w.task is None)
            time.sleep(0.02)
            self.process_events()
        self.wait_for(lambda: w.task is None)
        assert not w.Error.active, [str(m) for m in w.Error.active]

    def timed(self, what, since):
        print(f"  {what}: {time.monotonic() - since:.1f} s", flush=True)

    def upload(self, table):
        """The cloud table that Cloud Upload makes of ``table``."""
        w = self.create_widget(OWCloudUpload)
        w.confirm_create_bucket = lambda message: True
        since = time.monotonic()
        self.send_signal(w.Inputs.data, table, widget=w)
        self.finish(w)
        if w.uploaded is None:  # a large table waits for the button
            w.upload_button.click()
            self.finish(w)
        self.made.append(w.uploaded.uri)
        memory = w.uploaded.info.memory_bytes / 1e6
        self.timed(f"{table.name}, {len(table):,} rows, {memory:.0f} MB: up", since)
        return self.get_output(w.Outputs.data, widget=w)

    def download(self, cloud):
        """The table that Cloud Download makes of ``cloud``."""
        w = self.create_widget(OWCloudDownload)
        w.confirm_download = lambda info: True
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.finish(w)
        if w.downloaded is None:
            w.download_button.click()
            self.finish(w)
        return self.get_output(w.Outputs.data, widget=w)

    def load(self, where, w=None):
        """The cloud table that Cloud File loads from a file, instead of its last one."""
        w, local = w or self.loader, "://" not in str(where)
        if local:
            w.set_local_path(str(where))
        else:
            w.set_url(str(where))
        w.load()
        self.finish(w)
        if local:
            self.made.append(w.staged_uri)
        return self.get_output(w.Outputs.data, widget=w)

    def saver(self, cloud, place="", **settings):
        """Cloud Save Data with the input ``cloud``; ``asked`` has its questions."""
        if place:
            settings |= {"destination": int(Destination.PLACE), "place": place}
        w = self.create_widget(OWCloudSaveData, stored_settings=settings)
        w.asked = []
        w.confirm_replace = lambda file: w.asked.append(file) and False
        w.confirm_download = lambda size: True
        self.send_signal(w.Inputs.data, cloud, widget=w)
        self.finish(w)
        return w

    def save(self, w):
        """Click Save, and return the saved file."""
        if w.current_destination() is not Destination.COMPUTER:
            uri = w.target()
            self.made.append(uri if "://" in uri else f"{self.base}uploads/saved/{uri}")
        w.save_button.click()
        self.finish(w)
        return w.saved.file

    # The test

    def test_upload_download_and_save(self):
        messages = []
        self.session.messageChanged.connect(lambda m: messages.append((time.monotonic(), m)))
        started, provider = time.monotonic(), self.session.provider
        try:
            handle = self.session.start_machine(wait=True)
            self.process_events()
            print(f"\n{self.PROVIDER}, {self.session.info().machine}: connected", flush=True)
            print_boot(messages, started)
            places = provider.saving(handle)
            before = self.files(places)
            try:
                self.check_widgets(places)
            finally:
                places.storage.delete([uri for uri in self.made if uri and uri not in before])
                after, unfinished = self.files(places), self.unfinished(places, None)
                print("  Left in the storage:", sorted(set(after) - set(before)), unfinished or [])
            assert after == before and not unfinished
        finally:
            stopping = time.monotonic()
            self.session.stop_machine(wait=True)
            self.timed("Stop", stopping)
        self.check_no_machine(provider, handle)
        self.timed("all", started)

    def check_widgets(self, places):
        """The whole test, with a machine."""
        self.loader = self.create_widget(OWCloudFile)
        large, odd, small = large_table(), everything(), full_table()
        self.assert_comes_back(self.upload(odd), odd)
        cloud_large = self.upload(large)
        self.base = self.root(places)
        self.assert_comes_back(cloud_large, large)
        cloud_small = self.upload(small)
        self.check_formats(cloud_small, small, "small")

        data = ROOT / "examples" / "demo-data.csv.gz"
        if not data.exists():
            load_script().write_demo_data(data)
        data = shutil.copy(data, self.folder)  # a new file, not one uploaded before
        demo = self.load(data, self.create_widget(OWCloudFile))
        rows = self.download(demo)
        assert len(rows) == 1_000_000
        self.check_formats(demo, rows, "demo")
        self.check_this_computer(demo, rows)

        place = f"{self.base}{self.name}/large.csv"
        self.check_large_file(cloud_large, large, place)
        self.check_replace_and_refuse(places, cloud_large, (cloud_small, small), place)
        self.check_cancel(places, cloud_large, f"{self.base}{self.name}/cancelled.csv")

    def assert_comes_back(self, cloud, table):
        since = time.monotonic()
        got = self.download(cloud)
        self.timed(f"{table.name}: down", since)
        assert_identical(got, table)

    def check_formats(self, cloud, table, name):
        """Each format, gzipped or not, in the add-on's storage and in another folder."""
        for i, (_, label) in enumerate(FORMATS):
            for compress in (False, True):
                w = self.saver(
                    cloud, file_format=i, compress=compress, file_name=f"{self.name}-{name}"
                )
                w.place = f"{self.base}{self.name}/{name}"
                for destination in (Destination.STORAGE, Destination.PLACE):
                    w.destination = int(destination)
                    since = time.monotonic()
                    file = self.save(w)
                    saved = time.monotonic()
                    loaded = self.load(file.uri)
                    done = time.monotonic()
                    got = self.download(loaded)
                    print(
                        f"  {name}, {label}{', gzipped' if compress else ''}, {destination.name}: "
                        f"{file.size_bytes / 1e6:.1f} MB, saved in {saved - since:.1f} s, "
                        f"loaded in {done - saved:.1f} s, down in {time.monotonic() - done:.1f} s",
                        flush=True,
                    )
                    folder = "uploads/saved/" if destination is Destination.STORAGE else self.name
                    assert file.uri.startswith(f"{self.base}{folder}")
                    assert file.uri.endswith(".gz") == compress
                    assert_same(got, table)

    def check_this_computer(self, cloud, table):
        path = self.folder / "here.parquet"
        w = self.saver(cloud, file_format=PARQUET, destination=2, local_path=str(path))
        since = time.monotonic()
        self.save(w)
        self.timed(f"to this computer, {path.stat().st_size / 1e6:.1f} MB", since)
        assert_same(self.download(self.load(path)), table)

    def check_large_file(self, cloud, table, place):
        """In several parts."""
        since = time.monotonic()
        file = self.save(self.saver(cloud, place, file_format=CSV))
        self.timed(f"a file of {file.size_bytes / 1e6:.0f} MB", since)
        assert file.size_bytes > 2 * PART_BYTES
        assert_same(self.download(self.load(file.uri)), table)

    def check_replace_and_refuse(self, places, first, second, place):
        """Only the widget's own file is replaced."""
        w = self.saver(first, place.replace("large", "mine"), file_format=CSV)
        old = self.save(w)
        cloud, table = second
        self.send_signal(w.Inputs.data, cloud, widget=w)
        new = self.save(w)
        assert (w.asked, new.uri) == ([], old.uri) and new.version != old.version
        assert_same(self.download(self.load(new.uri)), table)

        other = self.saver(first, new.uri, file_format=CSV)
        other.save_button.click()
        self.finish(other)
        assert [file.uri for file in other.asked] == [new.uri]
        assert other.Information.not_saved.is_shown() and other.saved is None
        assert places.find(new.uri) == new

    def check_cancel(self, places, cloud, place):
        """After the first part has arrived."""
        self.made.append(place)
        saves, sent, free = [], [], self.session.info().disk_free_bytes
        send_file, ask_machine = save_targets.send_file, CloudClient.send_file

        def note_save(save, *args):
            saves.append(save)
            send_file(save, *args)

        def note_file(client, download_id, request):
            sent.append(download_id)
            return ask_machine(client, download_id, request)

        w = self.saver(cloud, place, file_format=CSV)
        with (
            patch.object(save_targets, "send_file", note_save),
            patch.object(CloudClient, "send_file", note_file),
        ):
            w.save_button.click()
            self.wait_for(lambda: saves)
            share = 1.1 * PART_BYTES / saves[0].size
            written = save_targets.WRITTEN
            self.wait_for(
                lambda: (
                    w.task is None or w.progressBarValue > 100 * (written + share * (1 - written))
                )
            )
            print(f"  cancelled at {w.progressBarValue:.0f} %", flush=True)
            w.save_button.click()
            self.finish(w)
            w._stop_tasks()  # wait for the worker thread
        assert w.Information.not_saved.is_shown() and w.saved is None
        assert places.find(place) is None and not self.unfinished(places, saves[0])
        with pytest.raises(CloudNotFoundError):
            self.session.client.download_file(sent[0], io.BytesIO())
        assert free - self.session.info().disk_free_bytes < saves[0].size / 2


def real(cloud, account):
    """Runs the class only when its cloud is asked for."""
    switch = f"ORANGE3_CLOUD_{cloud}_VM_TESTS"
    return pytest.mark.skipif(
        os.environ.get(switch) != "1" or not os.environ.get(account),
        reason=f"starts a Small machine in the test account; set {switch}=1",
    )


@real("GCP", "ORANGE3_CLOUD_GCP_PROJECT")
class TestRealGoogleSaving(RealSaving, base.WidgetTest):
    PROVIDER, MACHINE = "gcp", "e2-standard-4"

    def settings(self):
        project, zone = (
            os.environ["ORANGE3_CLOUD_GCP_PROJECT"],
            os.environ["ORANGE3_CLOUD_GCP_ZONE"],
        )
        return ProviderSettings(project, zone.rsplit("-", 1)[0], zone, machine_type=self.MACHINE)

    def root(self, places):
        bucket = places.storage.find_bucket()
        return bucket and f"gs://{bucket}/"

    def files(self, places):
        root = self.root(places)
        found = places.storage.api.list_objects(root.split("/")[2], "") if root else []
        return {f"{root}{item['name']}": item["generation"] for item in found}

    def unfinished(self, places, save):
        if save is None:
            return False  # Google doesn't list its upload sessions
        ask = {"data": b"", "headers": {"Content-Range": f"bytes */{save.size}"}}
        reply = places.storage.api._send("PUT", save._session_url, "check the upload", **ask)
        assert reply.status_code in (308, 404, 410, 499)
        return reply.status_code == 308  # it waits for more

    def check_no_machine(self, provider, handle):
        project = os.environ["ORANGE3_CLOUD_GCP_PROJECT"]
        assert provider.list_machines() == [] and labelled_disks(project) == []
        with pytest.raises(NotFoundError):
            provider.api.get_firewall(project, "orange3-cloud-https")


@real("AWS", "ORANGE3_CLOUD_AWS_PROFILE")
class TestRealAwsSaving(RealSaving, base.WidgetTest):
    PROVIDER, MACHINE = "aws", "m7i.xlarge"
    ACCOUNT, REGION = "ORANGE3_CLOUD_AWS_PROFILE", "ORANGE3_CLOUD_AWS_REGION"

    def root(self, places):
        bucket = places.storage.find_bucket()
        return bucket and f"s3://{bucket}/"

    def _list(self, places, operation, key):
        bucket = places.storage.find_bucket()
        if bucket is None:
            return []
        region = places.storage.bucket_region(bucket)
        reply = places.storage.call(region, operation, "list the files", Bucket=bucket)
        assert not reply.get("IsTruncated")
        return reply.get(key, [])

    def files(self, places):
        found = self._list(places, "list_objects_v2", "Contents")
        return {f"{self.root(places)}{item['Key']}": item["ETag"] for item in found}

    def unfinished(self, places, save):
        return self._list(places, "list_multipart_uploads", "Uploads")

    def check_no_machine(self, provider, handle):
        nothing_left_on_aws(aws_client("ec2"), provider, handle)


@real("AZURE", "ORANGE3_CLOUD_AZURE_SUBSCRIPTION")
class TestRealAzureSaving(RealSaving, base.WidgetTest):
    PROVIDER, MACHINE = "azure", "Standard_D4s_v6"
    ACCOUNT, REGION = "ORANGE3_CLOUD_AZURE_SUBSCRIPTION", "ORANGE3_CLOUD_AZURE_REGION"

    def root(self, places):
        account = places.storage.find_account()
        return account and f"az://{account}/orange3-cloud/"

    def _blobs(self, places):
        account = places.storage.find_account()
        if account is None:
            return []
        container = places.storage._service(account).get_container_client("orange3-cloud")
        return list(container.list_blobs(include=["uncommittedblobs"]))

    def files(self, places):
        """Also blobs that have only uncommitted blocks, which have no version."""
        return {f"{self.root(places)}{blob.name}": blob.etag for blob in self._blobs(places)}

    def unfinished(self, places, save):
        return [blob.name for blob in self._blobs(places) if blob.etag is None]

    def check_no_machine(self, provider, handle):
        nothing_left_on_azure(provider.arm(os.environ[self.ACCOUNT]), handle)
