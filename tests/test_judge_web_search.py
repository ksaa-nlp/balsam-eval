"""Judges that search through their own provider, and are refused when they can't."""

import base64
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import types

from src.core.checkpoint import use
from src.llm_judger import base_llm_judge as base
from src.llm_judger import web_search
from src.llm_judger.generative_llm_judge import GenerativeLLMJudge
from src.metrics import llm_judge_metric

VERDICT = '{"score": 0.5, "explanation": "سبب"}'
PAGE = {"url": "https://moh.gov.sa/a", "title": "وزارة الصحة"}
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


def config(provider="openai", sites=(), endpoint_url=None, **kwargs):
    kwargs.setdefault("api_key", "key")
    return base.ModelConfig(
        "judge", provider, endpoint_url=endpoint_url, web_search_sites=list(sites), **kwargs
    )


@pytest.fixture
def post(monkeypatch):
    """Provider replies, one per call; ``post.calls`` holds what was sent."""
    monkeypatch.setattr(base.time, "sleep", MagicMock())
    fake = MagicMock()
    monkeypatch.setattr(web_search.requests, "post", fake)

    def replies(*bodies):
        fake.side_effect = [MagicMock(json=MagicMock(return_value=body)) for body in bodies]

    fake.replies = replies
    return fake


def sent(post, index=0):
    return post.call_args_list[index].kwargs["json"]


def openai_reply(*calls, text=VERDICT):
    message = {"type": "message", "content": [{"type": "output_text", "text": text}]}
    return {"output": [*calls, message]}


def openai_search(*pages, status="completed", kind="search"):
    return {
        "type": "web_search_call",
        "status": status,
        "action": {"type": kind, "sources": [{"type": "url", **page} for page in pages]},
    }


def claude_search(content):
    return {"type": "web_search_tool_result", "content": content}


def deepseek_reply(*calls):
    message = {"content": VERDICT, "server_tool_calls": [{"index": 0, "calls": list(calls)}]}
    return {"choices": [{"message": message}]}


def deepseek_search(*pages, status="completed"):
    return {"type": "deepseek_web_search", "status": status, "sources": list(pages)}


def judge(judge_config):
    adapter = base.create_model_adapter(judge_config)
    return base.call_model_adapter_with_retry(adapter, "prompt", provider=judge_config.provider)


# --- what each provider is asked, and what its reply becomes --------------------


def test_openai_must_search_and_only_the_listed_sites(post):
    post.replies(openai_reply(openai_search(PAGE, PAGE), text=f"وجدت:\n```json\n{VERDICT}\n```"))

    result = judge(config(sites=["moh.gov.sa"], max_output_tokens=99))

    assert result == {"score": 0.5, "explanation": "سبب", "attempts": 1, "sources": [PAGE]}
    assert post.call_args.args == ("https://api.openai.com/v1/responses",)
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer key"}
    body = sent(post)
    assert body["tools"] == [
        {"type": "web_search", "filters": {"allowed_domains": ["moh.gov.sa"]}}
    ]
    assert (body["tool_choice"], body["store"]) == ("required", False)
    assert body["max_output_tokens"] == 99


def test_claude_continues_a_paused_turn_and_keeps_only_the_final_answer(post):
    paused = [{"type": "text", "text": "Searching {"}, claude_search([PAGE])]
    post.replies(
        {"stop_reason": "pause_turn", "content": paused},
        {
            "stop_reason": "end_turn",
            "content": [claude_search([]), {"type": "text", "text": VERDICT}],
        },
    )

    result = judge(config("anthropic", sites=["moh.gov.sa"]))

    assert (result["score"], result["sources"]) == (0.5, [PAGE])
    assert sent(post)["tools"] == [
        {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": web_search.MAX_SEARCHES,
            "allowed_domains": ["moh.gov.sa"],
        }
    ]
    assert sent(post, 1)["messages"][1] == {"role": "assistant", "content": paused}
    assert sent(post, 1)["tools"] == sent(post)["tools"]


def test_claude_that_never_finishes_is_not_continued_forever(post):
    post.replies(*[{"stop_reason": "pause_turn", "content": [claude_search([PAGE])]}] * 99)
    base.create_model_adapter(config("anthropic")).generate("prompt")
    assert post.call_count == 1 + web_search.MAX_CONTINUATIONS


def test_deepseek_judge_is_known_by_its_url(post):
    post.replies(deepseek_reply(deepseek_search(PAGE)))

    result = judge(config("local", endpoint_url=DEEPSEEK_URL))

    assert result["sources"] == [PAGE]
    assert post.call_args.args == (DEEPSEEK_URL,)
    assert sent(post)["tools"] == [{"type": "deepseek_web_search"}]


def gemini_response(queries, text=VERDICT):
    chunk = types.GroundingChunk(
        web=types.GroundingChunkWeb(uri=PAGE["url"], title=PAGE["title"])
    )
    metadata = types.GroundingMetadata(web_search_queries=queries, grounding_chunks=[chunk])
    return SimpleNamespace(
        text=text, candidates=[types.Candidate(grounding_metadata=metadata)]
    )


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setattr(base.time, "sleep", MagicMock())
    client = MagicMock()
    monkeypatch.setattr("src.adapters.chat.gemini.genai.Client", lambda **_kwargs: client)
    return client.models.generate_content


def test_gemini_searches_with_google(gemini):
    gemini.return_value = gemini_response(["استعلام"])

    result = judge(config("gemini", max_output_tokens=99))

    assert result["sources"] == [PAGE]
    sent_config = gemini.call_args.kwargs["config"]
    assert sent_config.tools == [types.Tool(google_search=types.GoogleSearch())]
    assert (sent_config.temperature, sent_config.max_output_tokens) == (0.0, 99)


# --- a score needs a search ------------------------------------------------------


@pytest.mark.parametrize(
    ("judge_config", "reply"),
    [
        (config(), openai_reply()),
        (config(), openai_reply(openai_search(status="failed"))),
        (config(), openai_reply(openai_search(kind="open_page"))),
        (
            config("anthropic"),
            {
                "content": [
                    claude_search({"type": "web_search_tool_result_error", "error_code": "x"}),
                    {"type": "text", "text": VERDICT},
                ]
            },
        ),
        (config("local", endpoint_url=DEEPSEEK_URL), deepseek_reply()),
        (
            config("local", endpoint_url=DEEPSEEK_URL),
            deepseek_reply(deepseek_search(status="failed")),
        ),
        (config("local", endpoint_url=DEEPSEEK_URL), {"error": {"message": "busy"}}),
    ],
)
def test_reply_without_a_search_is_asked_again_then_fails(post, judge_config, reply):
    post.replies(reply, reply, reply)
    with pytest.raises(RuntimeError, match="unable to get a valid response") as raised:
        judge(judge_config)
    assert post.call_count == 3
    assert isinstance(raised.value.__cause__, web_search.EmptyGenerationError)


def test_gemini_reply_without_a_search_is_asked_again(gemini):
    gemini.side_effect = [
        gemini_response(None),
        SimpleNamespace(text=VERDICT, candidates=None),
        gemini_response(["q"]),
    ]
    assert judge(config("gemini"))["attempts"] == 3


def test_search_that_found_nothing_still_counts(post):
    post.replies(openai_reply(openai_search()))
    assert judge(config())["sources"] == []


def test_reply_without_json_is_asked_again(post):
    post.replies(
        openai_reply(openai_search(PAGE), text="no verdict"), openai_reply(openai_search(PAGE))
    )
    assert judge(config())["attempts"] == 2


def test_rejected_key_is_not_retried(post):
    error = web_search.requests.HTTPError("401", response=MagicMock(status_code=401))
    post.side_effect = None
    post.return_value.raise_for_status.side_effect = error
    with pytest.raises(web_search.requests.HTTPError):
        judge(config())
    assert post.call_count == 1


# --- which judges are refused ----------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "url", "sites", "message"),
    [
        ("groq", None, [], "has no web search"),
        ("local", None, [], "has no web search"),
        ("openai", "https://openrouter.ai/api/v1/chat/completions", [], "has no web search"),
        ("openai", "https://api.openai.com.evil.test/v1", [], "has no web search"),
        ("gemini", None, ["moh.gov.sa"], "cannot limit"),
        ("local", DEEPSEEK_URL, ["moh.gov.sa"], "cannot limit"),
    ],
)
def test_judge_that_cannot_obey_the_setting_is_refused(provider, url, sites, message):
    with pytest.raises(ValueError, match=message):
        base.create_model_adapter(config(provider, sites, url))


def test_search_needs_an_api_key():
    with pytest.raises(ValueError, match="needs an API key"):
        base.create_model_adapter(config(api_key=None))


# --- the judge and the metric ------------------------------------------------------


def evaluate(monkeypatch, saved, sites):
    """One build judging one answer; returns the prompt it sent, or None when nothing was sent."""
    prompts = []

    def call(_adapter, prompt, **_kwargs):
        prompts.append(prompt)
        return {"score": 1.0, "explanation": "why", "attempts": 1}

    monkeypatch.setattr(base, "create_model_adapter", lambda _config: None)
    monkeypatch.setattr(base, "call_model_adapter_with_retry", call)
    judge_config = base.ModelConfig("judge", web_search_sites=sites)
    with use(SimpleNamespace(get=saved.get, save=saved.__setitem__)):
        GenerativeLLMJudge([judge_config]).evaluate_answer("q", "ref", "given")
    return prompts[0] if prompts else None


def test_changed_sites_are_judged_again_and_no_search_changes_nothing(monkeypatch):
    saved = {}
    plain = evaluate(monkeypatch, saved, None)
    assert "Web Search" not in plain and evaluate(monkeypatch, saved, None) is None

    open_web = evaluate(monkeypatch, saved, [])
    assert "search the web" in open_web and "only these sites" not in open_web
    assert "only these sites: moh.gov.sa, ksaa.gov.sa." in evaluate(
        monkeypatch, saved, ["moh.gov.sa", "ksaa.gov.sa"]
    )
    assert evaluate(monkeypatch, saved, []) is None
    assert evaluate(monkeypatch, saved, None) is None


def set_judges(monkeypatch, *judges):
    payload = base64.b64encode(json.dumps(judges).encode()).decode()
    monkeypatch.setenv("JUDGE_CONFIGS_B64", payload)
    monkeypatch.setenv("KEY", "key")
    monkeypatch.setattr(llm_judge_metric, "_GENERATIVE_JUDGE", None)
    monkeypatch.setattr(llm_judge_metric, "_MCQ_JUDGE", None)
    monkeypatch.setattr(llm_judge_metric, "_JUDGE_SCORE_CACHE", {})


JUDGE = {"model": "judge", "provider": "openai", "apiKeyEnv": "KEY"}


@pytest.mark.parametrize("sites", ["moh.gov.sa", [1], [" "], {}])
def test_invalid_sites_are_refused(monkeypatch, sites):
    set_judges(monkeypatch, {**JUDGE, "webSearchSites": sites})
    with pytest.raises(ValueError, match="index 0 has invalid webSearchSites"):
        llm_judge_metric._get_judge_configs()


def test_missing_or_null_sites_mean_no_search(monkeypatch):
    set_judges(monkeypatch, JUDGE, {**JUDGE, "webSearchSites": None}, {**JUDGE, "webSearchSites": []})
    sites = [judge_config.web_search_sites for judge_config in llm_judge_metric._get_judge_configs()]
    assert sites == [None, None, []]


def test_sources_reach_the_result_file_in_storable_form(monkeypatch, post):
    set_judges(monkeypatch, {**JUDGE, "webSearchSites": []})
    post.replies(openai_reply(openai_search({"url": "https://a.test", "title": "a\x00b"})))
    item = ("q", "ref", "given", None, None)

    assert llm_judge_metric.compute_llm_judge_aggregation([item]) == 0.5
    (result,) = llm_judge_metric.get_judge_results(item)
    assert result["sources"] == [{"url": "https://a.test", "title": "ab"}]


@pytest.mark.parametrize(("extra", "workers"), [({}, 1), ({"webSearchSites": []}, 4)])
def test_only_searching_judges_run_in_parallel(monkeypatch, extra, workers):
    set_judges(monkeypatch, {**JUDGE, **extra})
    run_all = MagicMock(side_effect=lambda score, items, **_kwargs: [score(item) for item in items])
    monkeypatch.setattr(llm_judge_metric, "run_all", run_all)
    monkeypatch.setattr(llm_judge_metric, "_score_judge_item", lambda _item: (1.0, []))
    item = ("q", "ref", "given", None, None)

    llm_judge_metric.compute_llm_judge_aggregation([item])
    llm_judge_metric.compute_llm_judge_aggregation([item])

    assert [call.kwargs["workers"] for call in run_all.call_args_list] == [workers, 1]
