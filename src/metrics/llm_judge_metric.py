"""Unified LLM-as-judge metric for evaluation.

Auto-detects MCQ vs generative based on the dataset doc's ``mcq`` field
and selects the appropriate judge prompt. Also forwards per-doc
``custom_prompt`` to the judge when present in the dataset file.

Cloud builds use JUDGE_CONFIGS_B64. Local runs may use the legacy
JUDGE_MODEL, JUDGE_PROVIDER, and JUDGE_API_KEY variables.
"""

import base64
import json
import logging
import math
import os
import re
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

from lm_eval.api import registry as le_registry
from lm_eval.api.registry import register_aggregation, register_metric

from src.core.checkpoint import run_all
from src.core.egress import guard_url
from src.llm_judger.base_llm_judge import ModelConfig
from src.llm_judger.generative_llm_judge import GenerativeLLMJudge
from src.llm_judger.mcq_llm_judge import MCQLLMJudge
from src.metrics_registry import BaseMetric, MetricConfig, get_metrics_registry
from src.metrics.metrics_utils import append_mcq_options_template, clamp_score

logger = logging.getLogger(__name__)

# A search takes far longer than a plain judgement, and a build has a fixed time limit.
SEARCH_WORKERS = 4

# (question, gold, pred, mcq_options | None, custom_prompt | None)
JudgeItem = Tuple[str, Any, Any, Optional[list], Optional[str]]
JudgeCacheKey = Tuple[str, str, str, Tuple[str, ...], Optional[str]]
# One entry per judge: model, provider, score, raw_score, attempts, explanation, and
# sources when the judge searched the web.
JudgeResults = List[Dict[str, Any]]
_JUDGE_SCORE_CACHE: dict[JudgeCacheKey, Tuple[float, JudgeResults]] = {}


def _parse_csv_env(name: str) -> list[str]:
    """Split a comma-separated env var into a trimmed list."""
    raw = os.getenv(name, "")
    return [v.strip() for v in raw.split(",") if v.strip()] if raw else []


def _get_judge_configs() -> list[ModelConfig]:
    """Build ModelConfig list from env vars.

    One or more judges must be explicitly configured.
    """
    encoded_configs = os.getenv("JUDGE_CONFIGS_B64")
    if encoded_configs:
        try:
            raw_configs = json.loads(base64.b64decode(encoded_configs, validate=True))
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError("JUDGE_CONFIGS_B64 must contain valid base64 JSON") from exc

        if not isinstance(raw_configs, list) or not raw_configs:
            raise ValueError("JUDGE_CONFIGS_B64 must contain a non-empty JSON array")
        configs: list[ModelConfig] = []
        for index, raw_config in enumerate(raw_configs):
            if not isinstance(raw_config, dict):
                raise ValueError(f"Judge config at index {index} must be an object")

            model = raw_config.get("model")
            provider = raw_config.get("provider")
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"Judge config at index {index} requires model")
            if not isinstance(provider, str) or not provider.strip():
                raise ValueError(f"Judge config at index {index} requires provider")

            api_key_env = raw_config.get("apiKeyEnv")
            if api_key_env is not None and not isinstance(api_key_env, str):
                raise ValueError(f"Judge config at index {index} has invalid apiKeyEnv")
            base_url = raw_config.get("baseUrl")
            if base_url is not None and not isinstance(base_url, str):
                raise ValueError(f"Judge config at index {index} has invalid baseUrl")
            # Judge endpoints come from platform configuration: refuse
            # metadata/private/loopback targets (SSRF, NCA-EV-004).
            guard_url(base_url, what=f"Judge config at index {index} baseUrl")
            custom_prompt = raw_config.get("customPrompt")
            if custom_prompt is not None and not isinstance(custom_prompt, str):
                raise ValueError(f"Judge config at index {index} has invalid customPrompt")
            max_output_tokens = raw_config.get("maxOutputTokens")
            if (
                max_output_tokens is not None
                and (
                    isinstance(max_output_tokens, bool)
                    or not isinstance(max_output_tokens, int)
                    or max_output_tokens <= 0
                )
            ):
                raise ValueError(
                    f"Judge config at index {index} has invalid maxOutputTokens"
                )

            web_search_sites = raw_config.get("webSearchSites")
            if web_search_sites is not None and (
                not isinstance(web_search_sites, list)
                or not all(isinstance(site, str) and site.strip() for site in web_search_sites)
            ):
                raise ValueError(f"Judge config at index {index} has invalid webSearchSites")

            configs.append(
                ModelConfig(
                    name=model.strip(),
                    provider=provider.strip(),  # type: ignore[arg-type]
                    api_key=os.getenv(api_key_env) if api_key_env else None,
                    endpoint_url=base_url,
                    custom_prompt=custom_prompt,
                    max_output_tokens=max_output_tokens,
                    web_search_sites=web_search_sites,
                )
            )
        return configs

    models = _parse_csv_env("JUDGE_MODEL")
    providers = _parse_csv_env("JUDGE_PROVIDER")
    api_keys = _parse_csv_env("JUDGE_API_KEY")

    if not models or not providers:
        raise RuntimeError(
            "LLM judge is required but not configured; set JUDGE_CONFIGS_B64 or "
            "JUDGE_MODEL and JUDGE_PROVIDER"
        )

    count = max(len(models), len(providers))
    invalid = [
        name
        for name, values in (
            ("JUDGE_MODEL", models),
            ("JUDGE_PROVIDER", providers),
            ("JUDGE_API_KEY", api_keys),
        )
        if values and len(values) not in (1, count)
    ]
    if invalid:
        raise ValueError(
            f"Judge configuration lengths must be 1 or {count}: {', '.join(invalid)}"
        )
    if len(models) == 1:
        models *= count
    if len(providers) == 1:
        providers *= count
    if len(api_keys) <= 1:
        api_keys = (api_keys or [""]) * count

    return [
        ModelConfig(
            name=models[index],
            provider=providers[index],  # type: ignore[arg-type]
            api_key=api_keys[index] or None,
        )
        for index in range(count)
    ]


_GENERATIVE_JUDGE: Optional[GenerativeLLMJudge] = None
_MCQ_JUDGE: Optional[MCQLLMJudge] = None


def _get_generative_judge() -> Optional[GenerativeLLMJudge]:
    global _GENERATIVE_JUDGE  # pylint: disable=global-statement
    if _GENERATIVE_JUDGE is None:
        configs = _get_judge_configs()
        if not configs:
            return None
        _GENERATIVE_JUDGE = GenerativeLLMJudge(
            model_configs=configs, aggregation_method="mean", threshold=0.5,
        )
    return _GENERATIVE_JUDGE


def _get_mcq_judge() -> Optional[MCQLLMJudge]:
    global _MCQ_JUDGE  # pylint: disable=global-statement
    if _MCQ_JUDGE is None:
        configs = _get_judge_configs()
        if not configs:
            return None
        _MCQ_JUDGE = MCQLLMJudge(
            model_configs=configs, aggregation_method="mean", threshold=0.5,
        )
    return _MCQ_JUDGE


def _normalize_mcq_answer(answer: Any, mcq_options: list) -> str:
    """Convert a single-letter answer (A/B/C/D) to its full text."""
    if answer is None:
        return ""
    if not mcq_options:
        return answer if isinstance(answer, str) else str(answer)
    normalized_answer = str(answer).strip()
    mapping: Dict[str, str] = {chr(65 + i): str(opt) for i, opt in enumerate(mcq_options)}

    if len(normalized_answer) == 1 and normalized_answer.upper() in mapping:
        return mapping[normalized_answer.upper()]

    match = re.match(r"^([A-Za-z])\)", normalized_answer)
    if match and match.group(1).upper() in mapping:
        return mapping[match.group(1).upper()]

    return normalized_answer


# ---------------------------------------------------------------------------
# Unified LLM-as-judge
# ---------------------------------------------------------------------------

def _judge_cache_key(item: JudgeItem) -> JudgeCacheKey:
    question, gold, pred, mcq_options, custom_prompt = item
    options = tuple(str(option) for option in (mcq_options or []))
    return str(question), str(gold), str(pred), options, custom_prompt


def _storable_text(text: str) -> str:
    """Drop NUL and lone surrogates: Postgres or UTF-8 rejects them, failing a scored job."""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def _score_judge_item(item: JudgeItem) -> Tuple[float, JudgeResults]:
    question, gold, pred, mcq_options, custom_prompt = item
    has_reference = not (gold is None or (isinstance(gold, str) and not gold.strip()))
    # Open-ended items may be judged by rubric alone; MCQ needs the correct choice.
    if mcq_options and not has_reference:
        raise ValueError("LLM judge item is missing its reference answer")
    if pred is None or (isinstance(pred, str) and not pred.strip()):
        logger.warning("LLM judge received an empty prediction; assigning score 0")
        return 0.0, [
            {
                "model": None,
                "provider": None,
                "score": 0.0,
                "raw_score": None,
                "attempts": 0,
                "explanation": "The evaluated model returned an empty answer, so no judge was called.",
            }
        ]

    ref = (gold if isinstance(gold, str) else str(gold)) if has_reference else ""
    answer = str(pred)

    if mcq_options:
        mcq_judge = _get_mcq_judge()
        if mcq_judge is None:
            raise RuntimeError("Required MCQ LLM judge is unavailable")
        ref = _normalize_mcq_answer(ref, mcq_options)
        answer = _normalize_mcq_answer(answer, mcq_options)
        result = mcq_judge.evaluate_answer(
            question=question,
            reference_answer=ref,
            given_answer=answer,
            custom_prompt=custom_prompt,
        )
    else:
        gen_judge = _get_generative_judge()
        if gen_judge is None:
            raise RuntimeError("Required generative LLM judge is unavailable")
        result = gen_judge.evaluate_answer(
            question=question,
            reference_answer=ref,
            given_answer=answer,
            custom_prompt=custom_prompt,
        )

    score = result.get("overall_score")
    if score is None:
        raise RuntimeError("LLM judge returned no overall score")
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
    ):
        raise RuntimeError("LLM judge returned an invalid overall score")
    judge_results = []
    for judged in result["model_results"]:
        judge_result = {
            "model": judged["model"],
            "provider": judged["provider"],
            "score": judged["score"],
            "raw_score": judged["raw_score"],
            "attempts": judged["attempts"],
            "explanation": _storable_text(judged["explanation"]),
        }
        if "sources" in judged:
            judge_result["sources"] = [
                {key: _storable_text(value) for key, value in source.items()}
                for source in judged["sources"]
            ]
        judge_results.append(judge_result)
    return clamp_score(score), judge_results


def _judge_workers() -> int:
    """How many answers to judge at once."""
    # Only this variable can turn web search on.
    if not os.getenv("JUDGE_CONFIGS_B64"):
        return 1
    if all(config.web_search_sites is None for config in _get_judge_configs()):
        return 1
    # Built here so the threads share them, and an unsupported judge stops before any call.
    _get_generative_judge()
    _get_mcq_judge()
    return SEARCH_WORKERS


def compute_llm_judge_aggregation(items: List[JudgeItem]) -> float:
    """Score items once and reuse scores for per-question result export."""
    keys = [_judge_cache_key(item) for item in items]
    uncached = [item for item, key in zip(items, keys) if key not in _JUDGE_SCORE_CACHE]

    def score(item: JudgeItem) -> None:
        _JUDGE_SCORE_CACHE[_judge_cache_key(item)] = _score_judge_item(item)

    run_all(
        score, uncached, desc="LLM-as-judge", workers=_judge_workers() if uncached else 1
    )

    scores = [_JUDGE_SCORE_CACHE[key][0] for key in keys]

    avg = round(clamp_score(mean(scores)), 4)
    logger.info("LLM-as-judge average: %.4f (%d samples)", avg, len(scores))
    return avg


def get_judge_results(item: JudgeItem) -> JudgeResults:
    """What each judge answered for an item that ``compute_llm_judge_aggregation`` scored."""
    return _JUDGE_SCORE_CACHE[_judge_cache_key(item)][1]


if "llm_as_judge_agg" not in le_registry.AGGREGATION_REGISTRY:
    register_aggregation("llm_as_judge_agg")(compute_llm_judge_aggregation)

if "llm_as_judge" not in le_registry.METRIC_REGISTRY:
    register_metric(
        metric="llm_as_judge",
        higher_is_better=True,
        output_type="generate_until",
        aggregation="llm_as_judge_agg",
    )(lambda items: items)


def process_results(doc: Dict[str, Any], results: Any) -> Dict[str, Any]:
    """Collect judge data, auto-detecting MCQ vs generative from the doc."""
    pred = results[0] if isinstance(results, list) and results else ""
    gold = doc.get("output", "")
    question = doc.get("input", "")
    instruction = doc.get("instruction", "")
    if instruction:
        question = f"{instruction}\n{question}"
    mcq_options = doc.get("mcq") or None
    custom_prompt = doc.get("custom_prompt") or None
    return {"llm_as_judge": (question, gold, pred, mcq_options, custom_prompt)}


class LLMJudgeMetric(BaseMetric):
    """Unified LLM-as-judge metric class."""

    def get_doc_to_text(self, original_doc_to_text: str) -> str:
        # MCQ docs must show their options to the evaluated model before the
        # judge scores the answer; non-MCQ docs keep the original prompt.
        return append_mcq_options_template(original_doc_to_text)

    def get_generation_kwargs(self) -> Dict[str, Any]:
        return {"do_sample": False, "until": []}


_llm_judge_config = MetricConfig(
    name="llm_as_judge",
    higher_is_better=True,
    aggregation_name="llm_as_judge_agg",
    process_results=process_results,
)
get_metrics_registry().register("llm_as_judge", LLMJudgeMetric(_llm_judge_config))
