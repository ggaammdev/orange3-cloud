"""Claude for the assistant (``client/claude.py``), with a fake API on this computer, and the
API key in the password store (``client/claude_key.py``), with a fake store."""

import asyncio
import json
import logging
import socket
import threading

import fake_claude
import keyring
import pytest
from fake_claude import FakeClaude, fails, says, wait_until
from keyring.backends.chainer import ChainerBackend
from pydantic import SecretStr

from orangecontrib.cloud.client import background, claude, claude_key
from orangecontrib.cloud.client.background import run_in_background
from orangecontrib.cloud.client.claude import (
    OPUS,
    SONNET,
    Claude,
    Conversation,
    Usage,
    check_and_save,
    model_of,
)
from orangecontrib.cloud.client.claude_errors import (
    BAD_FORM,
    ClaudeError,
    KeyMissingError,
    KeyRefusedError,
)
from orangecontrib.cloud.client.claude_key import KeyStoreError
from orangecontrib.cloud.client.providers.base import self_signed_certificate

KEY = SecretStr("sk-ant-api03-a-made-up-key-that-is-easy-to-find")
SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}}
START = Conversation("The instructions.", SCHEMA)
HELLO = says({"reply": "Hello."})


def run(coroutine):
    return run_in_background(coroutine, lambda *_: None).result(30)


def send(conversation, text="Hi", model=SONNET, key=KEY):
    return run(conversation.send(Claude(key), text, model))


def problem(api, *answers):
    """What the user reads when the API gives these answers."""
    api.answers += answers
    with pytest.raises(ClaudeError) as caught:
        send(START)
    assert api.answers == []
    return str(caught.value)


def test_a_conversation_only_grows(claude_api):
    claude_api.answers += [HELLO, says({"reply": "Two."}), says({"reply": "Three."})]
    first = send(START, "One")
    assert first.content == {"reply": "Hello."} and START.messages == ()
    assert first.usage == Usage(100, 50, 1000, 10_000)
    assert first.usd == pytest.approx((100 * 2 + 1000 * 2.5 + 10_000 * 0.1 + 50 * 10) / 1e6)
    second = send(first.conversation, "That is wrong.")
    third = send(second.conversation, "And now?", OPUS)
    assert third.usd == pytest.approx((100 * 4 + 1000 * 5 + 10_000 * 0.2 + 50 * 20) / 1e6)

    bodies = [body for _, body in claude_api.requests]
    assert [body["model"] for body in bodies] == [SONNET.id, SONNET.id, OPUS.id]
    for body, longer in zip(bodies, bodies[1:], strict=False):
        assert longer["messages"][: len(body["messages"])] == body["messages"]
        assert (longer["system"], longer["output_config"]) == (
            body["system"],
            body["output_config"],
        )
    # What Claude sent goes back as it came, also the empty thinking.
    assert bodies[1]["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "signed"},
                {"type": "text", "text": '{"reply": "Hello."}'},
            ],
        },
        {"role": "user", "content": "That is wrong."},
    ]
    assert bodies[0]["system"][0]["cache_control"] == bodies[0]["cache_control"]
    assert bodies[0]["output_config"]["format"] == {"type": "json_schema", "schema": SCHEMA}
    assert not any("anthropic-beta" in headers for headers, _ in claude_api.requests)
    assert model_of("opus") is OPUS and model_of("") is model_of("gone") is SONNET


SPENDING_LIMIT = "You have reached your specified API usage limits. You will regain access soon."


@pytest.mark.parametrize(
    "answer, text",
    [
        (fails(401, "authentication_error"), "doesn't accept this API key"),
        (fails(402, "billing_error"), "no credit"),
        (fails(403, "permission_error"), "Anthropic's message: Anthropic's words"),
        (fails(404, "not_found_error"), "doesn't offer Claude Sonnet 5.6"),
        (fails(413, None), "Start a new conversation"),
        (fails(403, None), "proxy or firewall"),
        (fails(429, "rate_limit_error"), "Try again in a minute."),
        (fails(429, "rate_limit_error", retry_after="40"), "Try again in 40 seconds."),
        (fails(429, "rate_limit_error", code="ramp_limit_exceeded"), "too many requests"),
        (fails(429, "rate_limit_error", code="enforced_spend_limit_reached"), "next month"),
        (fails(500, "api_error"), "Anthropic's side"),
        (fails(502, None), "Anthropic's side"),
        (fails(529, "overloaded_error"), "Too many people"),
        (fails(400, "invalid_request_error"), "Anthropic's message: Anthropic's words"),
        (fails(400, "invalid_request_error", "Your credit balance is too low."), "no credit"),
        (fails(400, "invalid_request_error", SPENDING_LIMIT), "will regain access soon"),
        (
            fails(400, "invalid_request_error", "This API key is not scoped to a workspace, so"),
            "for a single workspace",
        ),
        (fails(400, "invalid_request_error", "Prompt is too long: 9 > 8"), "new conversation"),
        (fake_claude.fails_in_the_middle("overloaded_error"), "Too many people"),
        (fake_claude.fails_in_the_middle("something_new"), "Anthropic's words"),
        (fake_claude.breaks_off, "connection to Claude was lost"),
        (fake_claude.ends_early, "connection to Claude was lost"),
        (says("", "refusal"), "in other words"),
        (says("", "max_tokens"), "too long and was cut off"),
        (says("", "something_new"), "(something_new)"),
    ],
)
def test_what_the_user_reads_about_problems(claude_api, answer, text):
    assert text in problem(claude_api, answer)


def test_an_answer_in_the_wrong_form(claude_api):
    wrong = says('{"reply": "H', "schema_enforcement_failed")
    claude_api.answers += [wrong, HELLO]
    answer = send(START)
    assert answer.content == {"reply": "Hello."} and answer.usage.output == 100
    assert (
        claude_api.requests[0][1] == claude_api.requests[1][1]
        and len(answer.conversation.messages) == 2
    )
    assert problem(claude_api, says("not JSON"), wrong) == BAD_FORM


def test_time_limits(claude_api, monkeypatch):
    monkeypatch.setattr(claude, "ANSWER_LIMIT", 0.3)
    assert "took too long" in problem(claude_api, fake_claude.is_silent)
    monkeypatch.setattr(claude, "ANSWER_LIMIT", 30.0)
    monkeypatch.setattr(claude, "IDLE_LIMIT", 0.3)
    assert "took too long" in problem(claude_api, fake_claude.is_silent)


def test_a_silent_server_is_asked_once(claude_api, monkeypatch):
    monkeypatch.setattr(claude, "RETRIES", 2)
    monkeypatch.setattr(claude, "IDLE_LIMIT", 0.2)
    go_on = threading.Event()
    claude_api.answers += [lambda _: go_on.wait(5)] * 3
    with pytest.raises(ClaudeError, match="took too long"):
        send(START)
    assert len(claude_api.requests) == 1
    go_on.set()


def test_no_connection(monkeypatch, tmp_path):
    monkeypatch.setattr(claude, "RETRIES", 0)

    def text(url):
        monkeypatch.setattr(claude, "API_URL", url)
        with pytest.raises(ClaudeError) as caught:
            send(START)
        return str(caught.value)

    assert "can't reach Anthropic" in text(f"http://127.0.0.1:{fake_claude.free_port()}")
    files = [tmp_path / "cert.pem", tmp_path / "key.pem"]
    for file, content in zip(files, self_signed_certificate(), strict=True):
        file.write_text(content)
    with FakeClaude(certificate=files) as fake:
        assert "another certificate" in text(fake.url)
    with FakeClaude() as proxy:  # it can't pass on an HTTPS connection
        monkeypatch.setenv("HTTPS_PROXY", proxy.url)
        assert "proxy" in text("https://api.example.com")


def test_tries_again_but_not_after_a_long_wait(claude_api, monkeypatch):
    monkeypatch.setattr(claude, "RETRIES", 2)
    claude_api.answers += [fails(529, "overloaded_error", retry_after="0.01"), HELLO]
    assert send(START).content == {"reply": "Hello."} and len(claude_api.requests) == 2
    busy = fails(429, "rate_limit_error", retry_after="40")
    assert "40 seconds" in problem(claude_api, busy) and len(claude_api.requests) == 3


def background_is_idle():
    return not asyncio.all_tasks(background._background_loop())


def test_stop_ends_the_request(claude_api, monkeypatch):
    results = []

    def start():
        return run_in_background(START.send(Claude(KEY), "Hi"), lambda *r: results.append(r))

    claude_api.answers.append(fake_claude.is_silent)
    future = start()
    assert claude_api.is_holding.wait(20)
    future.cancel()
    assert claude_api.was_left.wait(2)
    wait_until(background_is_idle)

    # While it waits before another try.
    monkeypatch.setattr(claude, "RETRIES", 1)
    claude_api.answers.append(fails(529, "overloaded_error", retry_after="9"))
    future = start()
    wait_until(lambda: len(claude_api.requests) == 2)
    future.cancel()
    wait_until(background_is_idle)

    # While the system looks up the name, which nothing can interrupt.
    looking, go_on = threading.Event(), threading.Event()
    find = socket.getaddrinfo

    def hanging(*args, **kwargs):
        looking.set()
        go_on.wait(20)
        return find(*args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", hanging)
    monkeypatch.setattr(claude, "API_URL", claude_api.url.replace("127.0.0.1", "localhost"))
    future = start()
    assert looking.wait(5)
    future.cancel()
    wait_until(background_is_idle)
    go_on.set()
    assert results == []

    monkeypatch.undo()
    monkeypatch.setattr(claude, "API_URL", claude_api.url)
    claude_api.answers.append(HELLO)
    start()
    wait_until(lambda: results)
    assert results[0][0].content == {"reply": "Hello."}


def test_nothing_from_the_environment(claude_api, monkeypatch, tmp_path):
    """The library knows a key, a token, a sign-in, an address and headers from there."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "credentials").mkdir()
    profile = {"version": "1.0", "base_url": "http://profile.invalid", "workspace_id": "wrkspc_x"}
    login = profile | {"authentication": {"type": "user_oauth"}}
    (tmp_path / "configs" / "default.json").write_text(json.dumps(login))
    token = {"type": "oauth_token", "access_token": "other-login"}
    (tmp_path / "credentials" / "default.json").write_text(json.dumps(token))
    claude_api.answers += [HELLO, fake_claude.model]
    send(START)
    with FakeClaude() as other:
        for name, value in {
            "API_KEY": "other-key",
            "AUTH_TOKEN": "other-token",
            "BASE_URL": other.url,
            "CONFIG_DIR": str(tmp_path),
            "PROFILE": "default",
            "CUSTOM_HEADERS": "Authorization: Bearer other\nX-Api-Key: other\nX-Other: other",
            "OPEN_TELEMETRY_TRACES_CONTENT_MODE": "content",
        }.items():
            monkeypatch.setenv(f"ANTHROPIC_{name}", value)
        claude_api.answers.insert(0, HELLO)
        send(START)
        run(Claude(KEY).check(OPUS))
        assert other.requests == []
    (before, _), (headers, _), (check, _) = claude_api.requests
    assert headers["Authorization"] == check["Authorization"] == f"Bearer {KEY.get_secret_value()}"
    own = {"Host", "x-stainless-retry-count"}
    assert headers.keys() - own == before.keys() - own
    assert "other" not in str(headers) + str(check)


def test_what_the_library_says_about_the_computer(claude_api):
    """The texts about privacy say what goes along with a message: the operating system, the
    processor, and the versions of Python and the library. The rest is about the request."""
    claude_api.answers += [HELLO, fake_claude.model]
    send(START)
    run(Claude(KEY).check(SONNET))
    about_the_request = {
        *("host", "connection", "accept", "accept-encoding", "content-type", "content-length"),
        *("authorization", "anthropic-version", "x-stainless-async", "x-stainless-retry-count"),
        *("x-stainless-timeout", "x-stainless-read-timeout", "x-stainless-raw-response"),
        *("x-stainless-helper-method", "x-stainless-stream-helper"),
    }
    for headers, _ in claude_api.requests:
        assert {name.lower() for name in headers} - about_the_request == {
            *("user-agent", "x-stainless-lang", "x-stainless-package-version"),
            *("x-stainless-os", "x-stainless-arch"),
            *("x-stainless-runtime", "x-stainless-runtime-version"),
        }


def test_the_key_is_saved_in_the_password_store(claude_api, password_store):
    claude_api.answers += [fake_claude.model, HELLO]
    checked = run(check_and_save(KEY, SONNET))
    assert (checked.problem, checked.not_saved) == (None, None)
    assert password_store.entries == {
        ("orange3-cloud", "Anthropic API key"): KEY.get_secret_value()
    }
    assert send(START, key=None).content == {"reply": "Hello."}  # it reads the key

    # One that Anthropic refuses leaves the one before; one that can't be checked is saved.
    claude_api.answers += [fails(401, "authentication_error"), fails(500, "api_error")]
    with pytest.raises(KeyRefusedError):
        run(check_and_save(SecretStr("sk-ant-wrong"), SONNET))
    assert claude_key.read_key() == KEY
    checked = run(check_and_save(SecretStr("sk-ant-other"), SONNET))
    assert "Anthropic's side" in checked.problem and checked.not_saved is None
    claude_key.remove_key()
    claude_key.remove_key()  # there is none any more
    assert password_store.entries == {}
    with pytest.raises(KeyMissingError):
        send(START, key=None)

    password_store.problem = OSError(f"locked: {KEY.get_secret_value()}")
    for use in (claude_key.read_key, claude_key.remove_key, lambda: claude_key.save_key(KEY)):
        with pytest.raises(KeyStoreError, match=r"locked: \[API key\]\)"):
            use()
    claude_api.answers.append(fake_claude.model)
    checked = run(check_and_save(KEY, SONNET))
    assert "locked: [API key]" in checked.not_saved


def test_files_are_no_password_store(password_store, monkeypatch, tmp_path):
    """``keyrings.alt``, which comes with Orange, keeps passwords in a plain file."""
    from keyrings.alt.file import PlaintextKeyring

    monkeypatch.setattr(PlaintextKeyring, "file_path", str(tmp_path / "passwords"))
    plain, chain = PlaintextKeyring(), ChainerBackend()
    monkeypatch.setattr(ChainerBackend, "backends", [plain, password_store])
    keyring.set_keyring(chain)
    claude_key.save_key(KEY)
    assert claude_key.read_key() == KEY and len(password_store.entries) == 1
    for none in (plain, keyring.backends.null.Keyring(), keyring.backends.fail.Keyring()):
        keyring.set_keyring(none)
        with pytest.raises(KeyStoreError, match="no password store"):
            claude_key.save_key(KEY)
        assert claude_key.read_key() is None
        claude_key.remove_key()
    assert not (tmp_path / "passwords").exists()


def test_what_users_paste():
    pasted = " \u200bsk-ant-api03-a\nmade-up key \r\n"
    assert claude_key.tidy_key(pasted).get_secret_value() == "sk-ant-api03-amade-upkey"
    assert "Admin" in claude_key.problem_with(SecretStr("sk-ant-admin01-x"))
    assert "whole key" in claude_key.problem_with(SecretStr("“sk-ant-api03-quoted”"))
    assert claude_key.problem_with(SecretStr("sk-new-form")) is None


def test_the_key_shows_nowhere(claude_api, password_store, tmp_path, caplog):
    """Not in the log, also with everything in it (Orange's ``-l 4``), an error or a file."""
    key = KEY.get_secret_value()
    caplog.set_level(1)
    for name in ("anthropic", "httpx2", "httpcore2", "keyring", "orangecontrib"):
        logging.getLogger(name).setLevel(1)
    claude_api.answers += [fake_claude.model, HELLO, fails(500, "api_error", f"no: {key}")]
    checked = run(check_and_save(KEY, SONNET))
    conversation = run(START.send(checked.claude, "Hi")).conversation
    with pytest.raises(ClaudeError) as caught:
        run(conversation.send(checked.claude, "Hi"))
    claude_api.answers.append(fails(400, "invalid_request_error", f"no: {key}"))
    texts = [str(caught.value), problem(claude_api)]
    claude_api.answers += [fake_claude.breaks_off, fails(401, "authentication_error", f"no: {key}")]
    for _ in range(2):
        with pytest.raises(ClaudeError) as caught:
            run(conversation.send(checked.claude, "Hi"))
        texts.append(str(caught.value))
    texts += [repr(checked), str(vars(checked.claude)), caplog.text]
    assert "Request options" in caplog.text  # the library's own log is in there
    assert "[API key]" in texts[1]
    files = [path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()]
    assert not any(key in text for text in texts) and not any(key.encode() in f for f in files)
