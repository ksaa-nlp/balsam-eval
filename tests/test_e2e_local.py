"""Hermetic end-to-end run (EV-T-005).

Runs the real runner (lm-eval, task export, metrics, result writing) in local
mode against an in-process OpenAI-compatible HTTP fake. Covers EVAL-001: a
generative dataset scored with ``accuracy`` has no ``mcq`` column.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import run

ANSWER = "الإجابة الصحيحة"


class _FakeOpenAI(BaseHTTPRequestHandler):
    def log_message(self, *_args):  # keep test output quiet
        pass

    def do_POST(self):  # noqa: N802 - http.server API
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        body = json.dumps(
            {
                "id": "fake",
                "object": "chat.completion",
                "model": request.get("model", "fake"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": ANSWER},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            ensure_ascii=False,
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def fake_openai():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    server.shutdown()
    server.server_close()


@pytest.mark.e2e
def test_local_run_scores_generative_dataset_with_accuracy(monkeypatch, tmp_path, fake_openai):
    pool = tmp_path / "fill_blank.json"
    pool.write_text(
        json.dumps(
            {
                "task": "7",
                "category": "3",
                "metric": "accuracy",
                "Type Of Result": "GENERATIVE",
                "data": {
                    "test": [
                        {"id": "1", "instruction": "املأ الفراغ.", "input": ["جملة ـــ"], "output": ANSWER},
                        {"id": "2", "instruction": "املأ الفراغ.", "input": ["أخرى ـــ"], "output": "خطأ"},
                    ]
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL", "fake-model")
    monkeypatch.setenv("ADAPTER", "openai-chat-completions")
    monkeypatch.setenv("BASE_URL", fake_openai)
    monkeypatch.setenv("API_KEY", "sk-fake-e2e-0000000000")
    monkeypatch.setenv("POOL_FILES", str(pool))
    monkeypatch.setenv("EVAL_BOOTSTRAP_ITERS", "0")
    monkeypatch.setenv("EVAL_CONCURRENCY", "1")
    monkeypatch.setattr(run, "finalize_job", pytest.fail)

    assert run._run() == 0

    results = list((tmp_path / ".results").glob("*.json"))
    assert len(results) == 1
    payload = json.loads(results[0].read_text(encoding="utf-8"))
    (task_result,) = payload["results"].values()
    assert task_result["accuracy,none"] == pytest.approx(0.5)
