"""Saving a file to storage on each cloud, with its storage replaced by a fake: the
add-on makes the links, the machine's code sends the file to them, and the add-on
finishes it. A save that is cancelled, refused or overtaken by someone else leaves the
place as it was, and the links are in no message."""

import base64
import contextlib
import http.server
import io
import logging
import os
import socket
import threading

import pytest
import requests
from azure.core.exceptions import ServiceRequestError
from botocore.exceptions import EndpointConnectionError
from test_aws_storage import REGION, FakeS3
from test_aws_storage import storage_for as s3_storage
from test_azure_storage import _Client, azure  # noqa: F401 - a fixture
from test_azure_storage import storage_for as azure_storage
from test_gcp_storage import FakeStorage
from test_gcp_storage import storage_for as gcs_storage

from orangecontrib.cloud.client.providers import aws_saving, azure_saving, gcp_saving, saving
from orangecontrib.cloud.client.providers.base import ProviderError, StorageMissingError
from orangecontrib.cloud.client.providers.gcp_storage_api import GoogleStorageApi, TransientError
from orangecontrib.cloud.client.providers.saving import PlaceChangedError, send_file
from orangecontrib.cloud.protocol.exports import SESSION_UNIT
from orangecontrib.cloud.server import links


class WebStorage(FakeStorage):
    """Google's fake with a web server that takes the bytes of the upload sessions."""

    def __init__(self):
        super().__init__()
        self.expired_links = 0
        storage = self

        class Sessions(http.server.BaseHTTPRequestHandler):
            def do_PUT(self):  # noqa: N802
                data = self.rfile.read(int(self.headers["Content-Length"]))
                url = f"{storage.web_url}{self.path}"
                refused = storage.expired_links > 0 or url not in storage.sessions
                storage.expired_links -= storage.expired_links > 0
                if not refused:
                    storage.sessions[url]["data"] += data
                n = 0 if refused else len(storage.sessions[url]["data"])
                self.send_response(410 if refused else 308)
                if n:
                    self.send_header("Range", f"bytes=0-{n - 1}")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Sessions)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.web_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def start_upload(self, bucket, name, size, generation=None):
        url = super().start_upload(bucket, name, size, generation)
        web = f"{self.web_url}/session?upload_id=secret{len(self.sessions)}"
        self.sessions[web] = self.sessions.pop(url)
        return web

    def close(self):
        self.server.shutdown()


@pytest.fixture(params=["aws", "gcp", "azure"])
def cloud(request, tmp_path, monkeypatch):
    """``(places, contents, fake)``: ``contents()`` has the data of each file there."""
    monkeypatch.setattr(links, "RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(saving, "LINKS_AT_ONCE", 2)
    if request.param == "aws":
        monkeypatch.setattr(aws_saving, "part_size", lambda size, part: 1000)
        monkeypatch.setattr(aws_saving, "LINKS_AT_ONCE", 2)
        fake = FakeS3()
        places = aws_saving.S3Places(s3_storage(fake))
        bucket = places.storage.create_bucket("orange3-cloud-0123456789ab")
        yield places, lambda: list(fake.buckets[bucket]["objects"].values()), fake
        fake.close()
    elif request.param == "gcp":
        fake = WebStorage()
        storage = gcs_storage(fake, tmp_path)
        places = gcp_saving.GcsPlaces(storage, "europe-west1")
        with pytest.raises(StorageMissingError) as missing:
            places.folder()
        places.folder(create=missing.value.bucket)
        yield places, lambda: list(fake.buckets[missing.value.bucket]["objects"].values()), fake
        assert fake.policy_sets == 0  # saving gives the machine no access
        fake.close()
    else:
        fakes = request.getfixturevalue("azure")
        monkeypatch.setattr(azure_saving, "block_size", lambda size, part: 1000)
        monkeypatch.setattr(azure_saving, "LINKS_AT_ONCE", 2)
        monkeypatch.setattr(azure_saving, "LATE_SECONDS", 0)
        places = azure_saving.AzurePlaces(azure_storage(fakes))
        with pytest.raises(StorageMissingError) as missing:
            places.folder()
        places.folder(create=missing.value.bucket)
        yield places, lambda: list(fakes[1].blobs.values()), fakes[1]


def machine(data, before=lambda: None):
    """What the machine's job does with the add-on's requests."""

    def send(request):
        before()
        file = io.BytesIO(data)
        if request.parts is not None:
            sent = links.send_parts(file, request.parts, lambda n: None, lambda: None)
            return {"etags": sent.etags, "refused": sent.refused}
        session = request.session
        sent = links.send_to_session(file, len(data), session, lambda n: None, lambda: None)
        rest = base64.b64encode(data[session.stop :]).decode()
        return {"etags": [], "refused": sent.refused, "rest": rest}

    return send


def test_save_replace_and_refuse(cloud, caplog):
    caplog.set_level(logging.DEBUG)
    places, contents, fake = cloud
    uri = f"{places.folder()}table.csv"
    assert "/uploads/saved/" in uri and places.find(uri) is None
    first, second = os.urandom(5500), os.urandom(SESSION_UNIT + 700)

    send_file(places.start(uri, len(first)), machine(first))
    assert contents() == [first]
    found = places.find(uri)
    assert (found.size_bytes, found.name, bool(found.version)) == (5500, "table.csv", True)

    # Not over a file that the user wasn't asked about, or that isn't the same anymore.
    with pytest.raises(PlaceChangedError):
        send_file(places.start(uri, len(second)), machine(second))
    assert contents() == [first]
    send_file(places.start(uri, len(second), found), machine(second))
    assert contents() == [second]
    with pytest.raises(PlaceChangedError):
        send_file(places.start(uri, len(first), found), machine(first))
    assert contents() == [second] and "secret" not in caplog.text


def test_a_save_that_ends_early_changes_nothing(cloud, caplog):
    caplog.set_level(logging.DEBUG)
    places, contents, fake = cloud
    uri, data = f"{places.folder()}table.csv", os.urandom(5500)

    def unfinished():
        """What the storage has of files that aren't finished."""
        return [kind for kind in ("uploads", "sessions", "blocks") if getattr(fake, kind, None)]

    requests = []

    def cancel():
        """While the machine sends, when some parts are there on S3 and Azure."""
        requests.append(1)
        if len(requests) == (1 if isinstance(fake, WebStorage) else 2):
            assert unfinished()
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        send_file(places.start(uri, len(data)), machine(data, cancel))
    assert contents() == [] and not unfinished()

    fake.expired_links = 100
    with pytest.raises(ProviderError, match="refused the file") as refused:
        send_file(places.start(uri, len(data)), machine(data))
    assert contents() == [] and "secret" not in f"{refused.value} {caplog.text}"


@pytest.mark.parametrize("cloud", ["azure"], indirect=True)
def test_a_block_that_arrives_after_the_cancel(cloud, monkeypatch):
    """The machine had sent all of it, but not heard Azure's answer."""
    places, contents, fake = cloud
    uri, data, late, drop = (
        f"{places.folder()}table.csv",
        os.urandom(1500),
        [],
        _Client._delete_blob,
    )

    def drop_and_stage(blob, *args, **kwargs):
        late.append(1)
        try:
            drop(blob, *args, **kwargs)
        finally:
            if len(late) == 1:
                fake.blocks[blob.key] = {"late": b"block"}

    def cancel(request):
        raise KeyboardInterrupt

    monkeypatch.setattr(_Client, "_delete_blob", drop_and_stage)
    with pytest.raises(KeyboardInterrupt):
        send_file(places.start(uri, len(data)), cancel)
    assert len(late) == 3 and not fake.blocks and contents() == []


def test_new_links_for_those_that_expired(cloud):
    places, contents, fake = cloud
    uri, data = f"{places.folder()}table.csv", os.urandom(5500)
    fake.expired_links = 1
    if isinstance(fake, WebStorage):  # a session has one address for a week
        fake.expired_links = 0
    send_file(places.start(uri, len(data)), machine(data))
    assert contents() == [data]


def test_the_answer_that_it_is_finished_gets_lost(cloud, monkeypatch):
    places, contents, fake = cloud

    def losing(method, exc):
        def call(*args, **kwargs):
            method(*args, **kwargs)
            monkeypatch.undo()
            monkeypatch.setattr(links, "RETRY_DELAYS", (0, 0))
            raise exc

        return call

    uri, data = f"{places.folder()}table.csv", os.urandom(1500)
    save = places.start(uri, len(data))
    broken = EndpointConnectionError(endpoint_url="https://s3.amazonaws.com")
    if isinstance(fake, FakeS3):
        method = losing(fake.complete_multipart_upload, broken)
        monkeypatch.setattr(fake, "complete_multipart_upload", method)
    elif isinstance(fake, WebStorage):
        fake.fail_chunks = {1}
    else:
        method = losing(_Client._commit_block_list, ServiceRequestError("broken"))
        monkeypatch.setattr(_Client, "_commit_block_list", method)
    send_file(save, machine(data))
    assert contents() == [data]


def test_places_that_are_none(cloud):
    places, _, _ = cloud
    for uri in ("https://example.com/x?sig=secret", "s3://", "gs://", "az://a", "table.csv"):
        with pytest.raises(ProviderError):
            places.find(uri)


def test_the_session_is_in_no_error(caplog):
    """``requests`` names the address in its errors, which show where they come from."""
    api = GoogleStorageApi.__new__(GoogleStorageApi)
    api.session, api.timeout = requests.Session(), 5
    caplog.set_level(logging.DEBUG)
    with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as unused:
        port = unused.getsockname()[1]
    url = f"http://127.0.0.1:{port}/upload?upload_id=secret"
    with pytest.raises(TransientError) as broken:
        api.upload_offset(url, 10)
    assert "secret" not in f"{broken.value} {caplog.text}"
    assert broken.value.__cause__ is None and broken.value.__suppress_context__


def test_no_signature_in_the_log(caplog):
    """botocore logs what it signs at the debug level."""
    from botocore.auth import S3SigV4QueryAuth
    from botocore.awsrequest import AWSRequest
    from botocore.credentials import Credentials

    caplog.set_level(logging.DEBUG)
    request = AWSRequest("PUT", "https://bucket.s3.amazonaws.com/x?uploadId=1&partNumber=1")
    S3SigV4QueryAuth(Credentials("key", "secret"), "s3", REGION, expires=900).add_auth(request)
    signature = request.url.rsplit("X-Amz-Signature=", 1)[1]
    assert len(signature) == 64 and "StringToSign" in caplog.text
    assert signature not in caplog.text
