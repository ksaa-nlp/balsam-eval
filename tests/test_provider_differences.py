"""Fake providers that each differ from OpenAI in one documented way."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
import requests
from lm_eval.models.api_models import JsonChatStr
from PIL import Image

from src.adapters.chat import _provider_requests
from src.adapters.chat._provider_requests import ProviderError
from src.adapters.chat.openai import OpenAIAudioLM
from src.evaluation import create_evaluation_model


def ok(content="B", **choice):
    message = {"role": "assistant", "content": content}
    return 200, {"choices": [{"index": 0, "message": message, **choice}]}


def refuse(text, status=400):
    return status, {"error": {"message": text}}


@pytest.fixture
def serve():
    """Start a provider from a function of the request; keeps every request it gets."""
    servers = []

    def start(answer, headers=None):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):  # noqa: N802 - http.server API
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(request)
                status, reply = answer(request)
                body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(server)
        return SimpleNamespace(
            url=f"http://127.0.0.1:{server.server_port}/v1/chat/completions", seen=seen
        )

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def waits(monkeypatch):
    """Seconds the adapter waited, on a clock that only its waits move."""
    slept = []
    clock = SimpleNamespace(sleep=slept.append, monotonic=lambda: sum(slept))
    monkeypatch.setattr(_provider_requests, "time", clock)
    return slept


def ask(model, text="سؤال؟", **settings):
    prompt = JsonChatStr(json.dumps([{"role": "user", "content": text}]))
    request = SimpleNamespace(args=(prompt, {"max_tokens": 4096, **settings}))
    return model.generate_until([request], disable_tqdm=True)[0]


def model_under_test(kind, url, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    adapter, concurrency = kind
    args = {"model": "tested", "base_url": url, "num_concurrent": concurrency}
    return create_evaluation_model(adapter, args, 1)


KINDS = [("local-chat-completions", 8), ("local-chat-completions", 1), ("openai", 8), ("openai", 1)]


@pytest.mark.parametrize("concurrency, stop", [(8, []), (1, ["<|endoftext|>"])])
def test_first_request_is_the_one_lm_eval_builds(serve, monkeypatch, concurrency, stop):
    fake = serve(lambda _request: ok())
    ask(model_under_test(("local-chat-completions", concurrency), fake.url, monkeypatch))

    assert fake.seen == [
        {
            "messages": [{"role": "user", "content": "سؤال؟"}],
            "model": "tested",
            "max_tokens": 4096,
            "temperature": 0,
            "stop": stop,
            "seed": 1234,
        }
    ]


@pytest.mark.parametrize("kind", KINDS, ids=str)
@pytest.mark.parametrize("status", [400, 401, 402, 404])
def test_refused_request_shows_the_providers_reason_and_is_asked_once(
    serve, waits, monkeypatch, kind, status
):
    fake = serve(lambda _request: refuse("Your account can't use this model", status))
    with pytest.raises(ProviderError, match=f"{status}: .*Your account can't use this model"):
        ask(model_under_test(kind, fake.url, monkeypatch))
    assert (len(fake.seen), waits) == (1, [])


@pytest.mark.parametrize("kind", KINDS, ids=str)
@pytest.mark.parametrize(
    "bad",
    [
        (200, {"error": {"code": 502, "message": "Provider disconnected"}}),
        ok("half an ans", finish_reason="error"),
        ok("half an ans", error={"code": 502, "message": "Provider disconnected"}),
        (200, {"choices": []}),
        (200, b"<html>gateway</html>"),
        (503, {"error": "overloaded"}),
    ],
    ids=["error", "finish_reason", "choice", "no choices", "html", "503"],
)
def test_broken_reply_is_asked_again_and_never_returned(serve, waits, monkeypatch, kind, bad):
    replies = [bad, ok()]
    assert ask(model_under_test(kind, serve(lambda _request: replies.pop(0)).url, monkeypatch)) == "B"
    assert waits == [5]

    broken = serve(lambda _request: bad)
    with pytest.raises(ProviderError):
        ask(model_under_test(kind, broken.url, monkeypatch))
    assert len(broken.seen) == 3


def test_reply_in_another_format_says_so_instead_of_naming_a_status(serve, waits, monkeypatch):
    fake = serve(lambda _request: (200, {"type": "message", "content": [{"text": "B"}]}))
    with pytest.raises(ProviderError, match="gave no usable answer: .*message"):
        ask(model_under_test(KINDS[0], fake.url, monkeypatch))


def test_provider_that_can_not_be_reached_fails_after_three_attempts(waits, monkeypatch):
    model = model_under_test(KINDS[0], "http://127.0.0.1:1/v1/chat/completions", monkeypatch)
    with pytest.raises(ProviderError, match="refused"):
        ask(model)
    assert waits == [5, 10]


@pytest.mark.parametrize("empty", ["", None])
def test_empty_reply_on_a_custom_url_is_still_an_answer(serve, waits, monkeypatch, empty):
    fake = serve(lambda _request: ok(empty))
    assert ask(model_under_test(KINDS[0], fake.url, monkeypatch)) == ""
    assert (len(fake.seen), waits) == (1, [])


@pytest.mark.parametrize(
    "header, text, expected_waits",
    [
        ("7", "slow down", [7, 7, 7, 7]),
        ("86400", "daily limit", None),
        (None, "slow down", [30, 60]),
        (None, "insufficient_quota", None),
    ],
)
def test_rate_limit_waits_only_when_waiting_can_help(
    serve, waits, monkeypatch, header, text, expected_waits
):
    refusals = len(expected_waits or [])
    replies = [refuse(text, 429)] * refusals + [ok()]
    headers = {"Retry-After": header} if header else {}
    fake = serve(lambda _request: replies.pop(0) if refusals else refuse(text, 429), headers)
    model = model_under_test(KINDS[0], fake.url, monkeypatch)

    if expected_waits:
        assert ask(model) == "B"
        assert waits == expected_waits
    else:
        with pytest.raises(ProviderError, match=text):
            ask(model)
        assert (len(fake.seen), waits) == (1, [])


def test_rate_limit_stops_waiting_after_fifteen_minutes(serve, waits, monkeypatch):
    fake = serve(lambda _request: refuse("slow down", 429), {"Retry-After": "60"})
    with pytest.raises(ProviderError, match="slow down"):
        ask(model_under_test(KINDS[0], fake.url, monkeypatch))
    assert waits == [60] * 15


def test_provider_that_never_answers_is_not_asked_again(monkeypatch):
    calls, now = [], [0]

    def hang(*_args, **_kwargs):
        calls.append(1)
        now[0] += 5000
        raise requests.ReadTimeout("Read timed out.")

    monkeypatch.setattr(_provider_requests.requests, "post", hang)
    monkeypatch.setattr(
        _provider_requests, "time", SimpleNamespace(sleep=pytest.fail, monotonic=lambda: now[0])
    )
    with pytest.raises(ProviderError, match="Read timed out"):
        ask(model_under_test(KINDS[1], "http://provider.test", monkeypatch))
    assert len(calls) == 1


def test_media_question_goes_through_the_same_requests(serve, waits, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    replies = [(502, {}), ok()]
    model = OpenAIAudioLM(base_url=serve(lambda _request: replies.pop(0)).url, model="tested")
    prompt = JsonChatStr(json.dumps([{"role": "user", "content": "<image>"}]))
    args = (prompt, {"max_tokens": 10}, {"visual": [Image.new("RGB", (2, 2))]})
    assert model.generate_until([SimpleNamespace(args=args)], disable_tqdm=True) == ["B"]
    assert waits == [5]
