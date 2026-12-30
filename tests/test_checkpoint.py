"""Retry reuses every saved answer and judge score, and asks only for the rest."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from PIL import Image

from src import evaluation
from src.core import checkpoint as checkpoint_module
from src.core.checkpoint import Checkpoint, run_all, use
from src.core.helpers import read_objects, write_object
from src.llm_judger import base_llm_judge as base
from src.llm_judger.generative_llm_judge import GenerativeLLMJudge

PREFIX = "dev/evaluations/7/_checkpoint/pool-1"
SETTINGS = {"adapter": "openai", "model": "m", "base_url": "https://x", "is_reasoning": "0"}


class FakeModel:
    """Answers each question once per request, failing the ones listed in ``failing``."""

    def __init__(self, failing=(), concurrent=1):
        self.failing = set(failing)
        self.asked = []
        self._concurrent = concurrent

    def generate_until(self, requests):
        (request,) = requests
        question = request.args[0]
        self.asked.append(question)
        if question in self.failing:
            raise RuntimeError(f"no answer to {question}")
        return [f"answer {len(self.asked)} to {question}"]


def request(question, media=None, **gen_kwargs):
    args = (question, {"until": [], "max_tokens": 10, **gen_kwargs})
    return SimpleNamespace(args=args if media is None else (*args, media))


def ask(model, requests, settings=SETTINGS):
    """One runner build: load what is saved, then answer every request."""
    with use(Checkpoint("bucket", PREFIX, "s3")), evaluation._saved_answers(model, settings):
        return model.generate_until(requests)


def test_retry_asks_only_the_questions_without_an_answer(s3):
    questions = [request(f"q{n}") for n in range(10)]
    first = FakeModel(failing={"q3", "q7"}, concurrent=4)
    with pytest.raises(RuntimeError, match=r"no answer to q\d \(2 of 10 failed, 8 saved"):
        ask(first, questions)
    assert sorted(first.asked) == [f"q{n}" for n in range(10)]

    retry = FakeModel()
    answers = ask(retry, questions)

    assert retry.asked == ["q3", "q7"]
    assert [answer.split(" to ")[1] for answer in answers] == [f"q{n}" for n in range(10)]

    completed = FakeModel()
    assert ask(completed, questions) == answers
    assert completed.asked == []


@pytest.mark.parametrize(
    "change",
    [{"adapter": "gemini"}, {"model": "m2"}, {"base_url": "https://y"}, {"is_reasoning": "1"}],
)
def test_changed_model_settings_start_over(s3, change):
    ask(FakeModel(), [request("q")])
    changed = FakeModel()
    ask(changed, [request("q")], {**SETTINGS, **change})
    assert changed.asked == ["q"]


def test_changed_max_tokens_start_over(s3):
    ask(FakeModel(), [request("q")])
    changed = FakeModel()
    ask(changed, [request("q", max_tokens=20)])
    assert changed.asked == ["q"]


def test_run_lm_eval_ignores_the_api_key_and_parallelism(s3, monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(
        evaluation.lm_eval.evaluator,
        "simple_evaluate",
        lambda **kwargs: {"results": kwargs["model"].generate_until([request("q")])},
    )
    for api_key, concurrent in (("old", 8), ("new", 1)):
        job = evaluation.SingleFileEvaluationJob(
            task_name="task",
            category="c",
            task_id="t",
            source_pool_path="pool.json",
            adapter="openai",
            model_args={"model": "m", "api_key": api_key, "num_concurrent": concurrent},
            model=model,
            result_filename="r.json",
            results_dir=".results",
        )
        with use(Checkpoint("bucket", PREFIX, "s3")):
            assert job._run_lm_eval()["results"] == ["answer 1 to q"]
    assert model.asked == ["q"]


def test_identical_questions_keep_their_own_answers(s3):
    model = FakeModel()
    answers = ask(model, [request("q"), request("q")])
    assert answers == ["answer 1 to q", "answer 2 to q"]
    assert ask(model, [request("q"), request("q")]) == answers
    assert len(model.asked) == 2


@pytest.mark.parametrize(
    ("media", "other"),
    [
        ({"visual": [Image.new("RGB", (2, 2), "red")]}, {"visual": [Image.new("RGB", (2, 2), "blue")]}),
        (
            {"audio": [{"array": np.zeros(4), "sampling_rate": 16000}]},
            {"audio": [{"array": np.ones(4), "sampling_rate": 16000}]},
        ),
    ],
)
def test_same_text_with_other_media_is_another_question(s3, media, other):
    model = FakeModel()
    ask(model, [request("<media>", media)])
    ask(model, [request("<media>", media)])
    assert len(model.asked) == 1
    ask(model, [request("<media>", other)])
    assert len(model.asked) == 2


def test_media_questions_are_asked_one_at_a_time(s3, monkeypatch):
    workers = Mock()
    monkeypatch.setattr(evaluation, "run_all", workers)
    model = FakeModel(concurrent=8)
    ask(model, [request("text")])
    ask(model, [request("<image>", {"visual": []})])
    assert [call.kwargs["workers"] for call in workers.call_args_list] == [8, 1]


def test_model_is_restored_after_each_file(s3):
    model = FakeModel()
    ask(model, [request("q")])
    assert "generate_until" not in vars(model)


def test_local_run_leaves_the_model_alone():
    model = FakeModel()
    with evaluation._saved_answers(model, SETTINGS):
        assert "generate_until" not in vars(model)


# --- judges -------------------------------------------------------------------


def judge_answer(monkeypatch, replies, *, rubric=None, max_output_tokens=None, answer="given"):
    """One runner build judging one answer; returns the judges asked."""
    asked = []

    def call(adapter, _prompt, **_kwargs):
        asked.append(adapter)
        if isinstance(replies[adapter], Exception):
            raise replies[adapter]
        return {"score": replies[adapter], "explanation": "why", "attempts": 1}

    monkeypatch.setattr(base, "create_model_adapter", lambda config: config.name)
    monkeypatch.setattr(base, "call_model_adapter_with_retry", call)
    judge = GenerativeLLMJudge(
        model_configs=[
            base.ModelConfig(name=name, provider="local", max_output_tokens=max_output_tokens)
            for name in replies
        ]
    )
    with use(Checkpoint("bucket", PREFIX, "s3")):
        try:
            score = judge.evaluate_answer("q", "ref", answer, custom_prompt=rubric)["overall_score"]
        except RuntimeError:
            score = None
    return asked, score


def test_retry_asks_only_the_judge_that_failed(s3, monkeypatch):
    assert judge_answer(monkeypatch, {"a": 1.0, "b": RuntimeError("empty")}) == (["a", "b"], None)
    assert judge_answer(monkeypatch, {"a": 0.0, "b": 0.5}) == (["b"], 0.75)
    assert judge_answer(monkeypatch, {"a": 0.0, "b": 0.0}) == ([], 0.75)


@pytest.mark.parametrize(
    "change", [{"rubric": "Be strict."}, {"max_output_tokens": 5}, {"answer": "another"}]
)
def test_changed_judging_asks_the_judge_again(s3, monkeypatch, change):
    judge_answer(monkeypatch, {"a": 1.0})
    assert judge_answer(monkeypatch, {"a": 0.5}, **change) == (["a"], 0.5)


def test_replaced_judge_leaves_the_other_scores_and_answers_kept(s3, monkeypatch):
    model = FakeModel()
    ask(model, [request("q")])
    judge_answer(monkeypatch, {"a": 1.0, "b": 1.0})
    assert judge_answer(monkeypatch, {"a": 0.0, "c": 0.5}) == (["c"], 0.75)
    ask(model, [request("q")])
    assert model.asked == ["q"]


# --- carrying on --------------------------------------------------------------


def run_failing(monkeypatch, failing, total=20, workers=1, saving=True):
    monkeypatch.setattr(checkpoint_module, "_ACTIVE", object() if saving else None)
    tried = []

    def work(item):
        tried.append(item)
        if item in failing:
            raise ValueError(f"bad {item}")

    with pytest.raises(Exception) as raised:
        run_all(work, range(total), desc="work", workers=workers)
    return tried, raised.value


def test_scattered_failures_do_not_stop_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, {0, 1, 2, 3, 5, 6, 7, 8, 19})
    assert tried == list(range(20))
    assert str(error) == "bad 0 (9 of 20 failed, 11 saved for the next retry)"


def test_five_failures_in_a_row_stop_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, set(range(2, 20)))
    assert tried == list(range(7))
    assert str(error) == (
        "bad 2 (5 of 20 failed, 2 saved for the next retry, "
        "13 not tried after 5 failures in a row)"
    )


def test_without_a_checkpoint_the_first_failure_stops_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, {3}, saving=False)
    assert tried == [0, 1, 2, 3]
    assert isinstance(error, ValueError)


def test_calls_in_flight_finish_after_the_run_stops(monkeypatch):
    monkeypatch.setattr(checkpoint_module, "_ACTIVE", object())
    stopped = threading.Event()
    finished = []

    def work(item):
        if item == 0:
            assert stopped.wait(5)
            finished.append(item)
            return
        if item == 5:
            stopped.set()
        raise ValueError("outage")

    with pytest.raises(RuntimeError, match="outage"):
        run_all(work, range(50), desc="work", workers=2)
    assert finished == [0]


# --- storage ------------------------------------------------------------------


def test_unreadable_checkpoint_fails_before_asking_anything(s3, monkeypatch):
    ask(FakeModel(), [request("q")])
    monkeypatch.setattr(s3, "get_object", Mock(side_effect=OSError("denied")))
    model = FakeModel()
    with pytest.raises(OSError, match="denied"):
        ask(model, [request("q")])
    assert model.asked == []


def test_failed_save_warns_and_keeps_the_run_going(s3, monkeypatch, caplog):
    monkeypatch.setattr(s3, "put_object", Mock(side_effect=OSError("slow down")))
    assert ask(FakeModel(), [request("q")]) == ["answer 1 to q"]
    assert "Could not save a reply" in caplog.text


def test_saved_names_stay_out_of_the_backend_zip(s3):
    ask(FakeModel(), [request("q")])
    (name,) = s3.objects
    assert name.startswith(f"{PREFIX}/")
    assert not name.endswith(".json")


def test_another_pool_file_with_a_longer_name_is_not_loaded(s3):
    s3.objects[f"{PREFIX}2/name"] = b'"other"'
    assert Checkpoint("bucket", PREFIX, "s3").get("name") is None


def test_replies_keep_arabic_and_broken_surrogates(s3):
    reply = "إجابة \ud800"
    Checkpoint("bucket", PREFIX, "s3").save("name", reply)
    assert Checkpoint("bucket", PREFIX, "s3").get("name") == reply


def test_gcs_objects_are_written_and_read_back():
    objects = {}

    def blob(path):
        return SimpleNamespace(
            name=path,
            upload_from_string=lambda data: objects.update({path: data}),
            download_as_bytes=lambda: objects[path],
        )

    client = MagicMock()
    client.bucket.return_value.blob = blob
    client.list_blobs = lambda _bucket, prefix: [blob(p) for p in objects if p.startswith(prefix)]

    write_object(client, "gcs", "bucket", "a/1", b"one")
    write_object(client, "gcs", "bucket", "b/1", b"two")
    assert read_objects(client, "gcs", "bucket", "a/") == {"a/1": b"one"}
