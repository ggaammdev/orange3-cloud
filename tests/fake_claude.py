"""Anthropic's API on this computer, for tests: :class:`FakeClaude` gives each request the next
of its answers, made with the functions here, and keeps the requests. :class:`FakeStore` is a
password store in memory. The fixtures ``claude_api`` and ``password_store`` put them in place
of the real ones."""

import contextlib
import json
import socket
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from keyring.backend import KeyringBackend

USAGE = {
    "input_tokens": 100,
    "cache_creation_input_tokens": 1000,
    "cache_read_input_tokens": 10_000,
    "output_tokens": 1,
}


def _events(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _start():
    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test"}
    more = {"content": [], "stop_reason": None, "stop_sequence": None, "usage": USAGE}
    return {"type": "message_start", "message": message | more}


def says(content, stop_reason="end_turn"):
    """An answer with an empty thinking block and ``content`` (a string is sent as it is)."""
    text = content if isinstance(content, str) else json.dumps(content)
    signature = {"type": "signature_delta", "signature": "signed"}
    blocks = (
        ({"type": "thinking", "thinking": "", "signature": ""}, signature),
        ({"type": "text", "text": ""}, {"type": "text_delta", "text": text}),
    )
    events = [_start()]
    for index, (block, delta) in enumerate(blocks):
        events += [
            {"type": "content_block_start", "index": index, "content_block": block},
            {"type": "ping"},
            {"type": "content_block_delta", "index": index, "delta": delta},
            {"type": "content_block_stop", "index": index},
        ]
    delta = {"stop_reason": stop_reason, "stop_sequence": None}
    events += [
        {"type": "message_delta", "delta": delta, "usage": {"output_tokens": 50}},
        {"type": "message_stop"},
    ]
    return lambda request: request.stream(_events(*events))


def answers(reply, kind="answer", widgets="", links="", removed=()):
    """An answer in the form of the assistant's."""
    pairs = [part.split(": ") for part in widgets.split(", ") if part]
    ends = [link.replace(" > ", ".").split(".") for link in links.split(", ") if link]
    return says(
        {
            "kind": kind,
            "widgets": [{"id": widget_id, "widget": name} for widget_id, name in pairs],
            "connections": [{"from": a, "output": o, "to": b, "input": i} for a, o, b, i in ends],
            "removed": [{"id": i.rstrip("?"), "asked": not i.endswith("?")} for i in removed],
            "reply": reply,
        }
    )


def draws(widgets, links="", removed=(), reply="Here it is."):
    """A workflow: ``"file: File, table: Data Table"``, ``"file.Data > table.Data"`` and the ids
    that go, with ``"?"`` behind those that the user didn't ask to remove."""
    return answers(reply, "workflow", widgets, links, removed)


def fails(status, kind, message="Anthropic's words", code=None, **headers):
    """An error, with ``kind`` as Anthropic's name for it (``None``: not from Anthropic)."""
    error = {"type": kind, "message": message, "details": {"error_code": code} if code else None}
    body = json.dumps({"type": "error", "error": error}) if kind else "<h1>No</h1>"
    names = {name.replace("_", "-"): value for name, value in headers.items()}
    return lambda request: request.whole(status, body, names)


def fails_in_the_middle(kind):
    """An error after the answer has begun."""
    error = {"type": "error", "error": {"type": kind, "message": "Anthropic's words"}}
    return lambda request: request.stream(_events(_start(), error))


def breaks_off(request):
    """The connection is lost after the answer has begun."""
    request.stream(_events(_start()), promised=10_000)


def ends_early(request):
    """An answer without its end."""
    request.stream(_events(_start()))


def is_silent(request):
    """The answer begins, and then nothing comes until the other side hangs up."""
    request.stream(_events(_start()), promised=10_000, hold=True)


def model(request):
    """The entry of the model that the request names."""
    entry = {"type": "model", "id": request.path.rsplit("/", 1)[1], "display_name": "A model"}
    request.whole(200, json.dumps(entry | {"created_at": "2026-12-01T00:00:00Z"}))


class _Request(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        fake = self.server.fake
        size = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(size)) if size else None
        fake.requests.append((dict(self.headers.items()), body))
        fake.answers.pop(0)(self)

    do_POST = do_GET

    def whole(self, status, body, headers=()):
        self.send_response(status)
        for name, value in dict(headers).items():
            self.send_header(name, value)
        data = body.encode()
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def stream(self, data, promised=0, hold=False):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("content-length", str(max(promised, len(data))))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()
        if hold:
            self.server.fake.is_holding.set()
            with contextlib.suppress(OSError):  # reset by the other side
                self.connection.recv(1)
            self.server.fake.was_left.set()
        self.close_connection = promised > 0

    def log_message(self, *_):
        pass


class FakeClaude:
    """The API at :attr:`url`; use it as a context. ``certificate``: PEM files for HTTPS."""

    def __init__(self, *answers, certificate=None):
        self.answers = list(answers)
        #: The headers and the body of each request.
        self.requests = []
        #: A silent answer has begun, and the other side has hung up on it.
        self.is_holding, self.was_left = threading.Event(), threading.Event()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Request)
        self._server.fake, self._server.daemon_threads = self, True
        self._server.handle_error = lambda *_: None  # the other side may hang up at any time
        scheme = "http"
        if certificate is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(*certificate)
            self._server.socket = context.wrap_socket(self._server.socket, server_side=True)
            scheme = "https"
        self.url = f"{scheme}://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self):
        thread = threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.socket.close()


class FakeStore(KeyringBackend):
    """A password store in memory. It raises :attr:`problem`, if there is one."""

    priority = 5

    def __init__(self):
        super().__init__()
        self.entries, self.problem = {}, None

    def _use(self):
        if self.problem is not None:
            raise self.problem

    def get_password(self, service, username):
        self._use()
        return self.entries.get((service, username))

    def set_password(self, service, username, password):
        self._use()
        self.entries[service, username] = password

    def delete_password(self, service, username):
        self._use()
        del self.entries[service, username]


def free_port():
    """A port where nothing answers."""
    with socket.create_server(("127.0.0.1", 0)) as server:
        return server.getsockname()[1]


def wait_until(condition, seconds=5.0):
    """Wait until ``condition()`` is true."""
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "it took too long"
        time.sleep(0.01)
