"""Hermetic end-to-end retry: the real runner, a fake provider that counts, a fake bucket."""

import base64
import json
import re
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock

import pytest

import run
from src.llm_judger import web_search
from src.metrics import llm_judge_metric

QUESTIONS = [f"سؤال {n}؟" for n in range(12)]
JUDGES = ("judge-a", "judge-b")


class FakeProvider:
    """Serves the tested model and both judges, and counts the replies each one gives."""

    def __init__(self):
        self.replies = Counter()
        self.refused = set()
        self._lock = threading.Lock()

    def reply(self, request):
        """Text for a chat request, or None to refuse it."""
        model = request["model"]
        prompt = request["messages"][-1]["content"]
        if isinstance(prompt, list):
            prompt = prompt[0]["text"]
        subject = re.findall(r"سؤال \d+؟", prompt)[-1]
        with self._lock:
            if (model, subject) in self.refused:
                return None
            self.replies[model, subject] += 1
        if model in JUDGES:
            score = QUESTIONS.index(subject) / 100
            return json.dumps({"score": score, "explanation": "سبب"}, ensure_ascii=False)
        return f"جواب {subject}"


@pytest.fixture
def provider():
    fake = FakeProvider()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):  # noqa: N802 - http.server API
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = fake.reply(request)
            message = {"role": "assistant", "content": text}
            body = json.dumps(
                {"error": "refused"}
                if text is None
                else {"id": "x", "choices": [{"index": 0, "message": message}]}
            ).encode()
            self.send_response(400 if text is None else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    yield fake
    server.shutdown()
    server.server_close()


@pytest.fixture
def build(monkeypatch, tmp_path, provider, gcs):
    """Run one runner build as the backend starts it, and return its exit code."""
    gcs.objects["dev/pools/pool.json"] = json.dumps(
        {
            "task": "7",
            "category": "3",
            "metric": "llm_as_judge",
            "num_fewshot": 2,
            "fewshot_split": "dev",
            "data": {
                "dev": [
                    {"id": f"d{n}", "input": [f"مثال {n}"], "output": f"حل {n}"} for n in range(6)
                ],
                "test": [
                    {"id": str(n), "input": [question], "output": "مرجع"}
                    for n, question in enumerate(QUESTIONS)
                ],
            },
        }
    ).encode()
    judges = [{"model": name, "provider": "local", "baseUrl": provider.url} for name in JUDGES]
    env = {
        "MODEL": "tested",
        "ADAPTER": "openai-chat-completions",
        "BASE_URL": provider.url,
        "API_KEY": "sk-fake-e2e-0000000000",
        "API_HOST": "https://backend.test",
        "FINALIZE_TOKEN": "token",
        "GCLOUD_BUCKET": "bucket",
        "POOL_FILES": "dev/pools/pool.json",
        "MEDIA_OBJECT_PREFIX": "dev",
        "EVAL_BOOTSTRAP_ITERS": "0",
        "EVAL_EGRESS_ALLOW_PRIVATE": "1",
        "JUDGE_CONFIGS_B64": base64.b64encode(json.dumps(judges).encode()).decode(),
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(run, "finalize_job", Mock())
    monkeypatch.chdir(tmp_path)

    def start(job_path):
        monkeypatch.setenv("JOB_ID", job_path.split("/")[-1])
        monkeypatch.setenv("RESULTS_PATH", f"dev/evaluations/{job_path}")
        # Each build is a new process, so nothing may survive in memory.
        monkeypatch.setattr(llm_judge_metric, "_GENERATIVE_JUDGE", None)
        monkeypatch.setattr(llm_judge_metric, "_MCQ_JUDGE", None)
        monkeypatch.setattr(llm_judge_metric, "_JUDGE_SCORE_CACHE", {})
        return run._run()

    return start


def judged(gcs, job_path):
    (path,) = [
        path
        for path in gcs.objects
        if path.startswith(f"dev/evaluations/{job_path}/") and path.endswith(".json")
    ]
    result = json.loads(gcs.objects[path])
    (samples,) = result["samples"].values()
    kept = [(sample["scores"], sample["judge_results"]) for sample in samples]
    return result["average_scores"], kept


@pytest.mark.e2e
def test_every_question_is_answered_and_judged_once_across_retries(build, provider, gcs):
    provider.refused = {("tested", QUESTIONS[2]), ("tested", QUESTIONS[9])}
    assert build("7/42") == 1
    assert "2 of 12 failed, 10 saved" in run.finalize_job.call_args.kwargs["error"]

    provider.refused = {("judge-b", QUESTIONS[5])}
    assert build("7/42") == 1
    assert "1 of 12 failed, 11 saved" in run.finalize_job.call_args.kwargs["error"]

    # Submitting the evaluation again, instead of pressing Retry, makes another job.
    provider.refused = set()
    assert build("7/43") == 0

    once = {(model, question): 1 for model in ("tested", *JUDGES) for question in QUESTIONS}
    assert provider.replies == once

    # A new evaluation without failures ends the same, explanations included.
    assert build("8/50") == 0
    assert judged(gcs, "7/43") == judged(gcs, "8/50")
    assert provider.replies == {key: 2 for key in once}


@pytest.mark.e2e
def test_retry_does_not_search_again_for_a_judged_answer(build, provider, gcs, monkeypatch):
    searched = Counter()
    refused = {QUESTIONS[4]}

    def openai(_url, _headers, body):
        subject = re.findall(r"سؤال \d+؟", body["input"])[-1]
        if subject in refused:
            raise ValueError("search is down")
        searched[subject] += 1
        action = {"type": "search", "sources": [{"url": f"https://moh.gov.sa/{len(subject)}"}]}
        text = json.dumps({"score": 0.5, "explanation": "سبب"})
        return {
            "output": [
                {"type": "web_search_call", "status": "completed", "action": action},
                {"type": "message", "content": [{"type": "output_text", "text": text}]},
            ]
        }

    monkeypatch.setattr(web_search, "_post", openai)
    judge = {
        "model": "judge",
        "provider": "openai",
        "apiKeyEnv": "KEY",
        "webSearchSites": ["moh.gov.sa"],
    }
    monkeypatch.setenv("KEY", "key")
    monkeypatch.setenv(
        "JUDGE_CONFIGS_B64", base64.b64encode(json.dumps([judge]).encode()).decode()
    )

    assert build("9/60") == 1
    assert "1 of 12 failed, 11 saved" in run.finalize_job.call_args.kwargs["error"]
    refused.clear()
    assert build("9/60") == 0

    assert searched == {question: 1 for question in QUESTIONS}
    _, kept = judged(gcs, "9/60")
    assert all(results[0]["sources"][0]["title"] == "" for _, results in kept)
