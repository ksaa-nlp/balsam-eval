"""
Refactored LLM Judge system with base class and specialized MCQ/Generative classes.

The main improvement is separating concerns:
- Base class handles common logic (model calling, aggregation, batch processing)
- MCQ judge uses binary 0-1 scoring with simpler prompt
- Generative judge uses continuous 0-1 scoring for partial credit
"""

import json
import logging
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from statistics import mean, median
from typing import Any, Dict, List, Literal, Optional, Union, cast

import lm_eval.models  # noqa: F401  pylint: disable=unused-import
from lm_eval.api.instance import Instance
from lm_eval.api.registry import get_model
from tqdm import tqdm

import src.adapters  # noqa: F401  pylint: disable=unused-import
from src.adapters.chat._provider_utils import EmptyGenerationError
from src.adapters.chat._retry import is_retryable_error
from src.core.checkpoint import active, fingerprint
from src.llm_judger.web_search import SearchingJudge, SearchReply, search_instructions

# Setup logging
logger = logging.getLogger(__name__)

PROVIDER_REGISTRY: Dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "cohere": "cohere",
    "gemini": "gemini",
    "groq": "groq",
    "local": "local-adapter",
}

JUDGE_MAX_GEN_TOKENS = 8192


@dataclass
class EvaluationResult:
    """Class to hold evaluation results."""
    score: float
    raw_score: float
    explanation: str
    passed: bool


@dataclass
class ModelConfig:
    """Configuration for a model to use with the LLMJudge."""
    name: str
    provider: Literal[
        "openai", "anthropic", "cohere", "gemini", "groq", "local",
    ] = "openai"
    api_key: Optional[str] = None
    endpoint_url: Optional[str] = None
    custom_prompt: Optional[str] = None
    max_output_tokens: Optional[int] = None
    # None: no web search. Empty: the open web. Otherwise only these sites.
    web_search_sites: Optional[List[str]] = None
    other: Optional[Dict[str, Any]] = None


@dataclass
class TestCaseDict:
    """Dictionary representation of a test case."""
    question: str
    reference_answer: str
    given_answer: str
    context: Optional[str] = None
    id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


def create_model_adapter(config: ModelConfig) -> Any:
    """Create an lm-eval model adapter based on the configuration."""
    model_key = PROVIDER_REGISTRY.get(config.provider)
    if model_key is None:
        raise ValueError(f"Unsupported provider: {config.provider}")
    if config.web_search_sites is not None:
        return SearchingJudge(config, config.max_output_tokens or JUDGE_MAX_GEN_TOKENS)

    model_parameter = "model_name" if config.provider == "gemini" else "model"
    params: Dict[str, Any] = {model_parameter: config.name}
    if config.api_key and config.provider in {"gemini", "groq"}:
        params["api_key"] = config.api_key
    if config.endpoint_url:
        params["base_url"] = config.endpoint_url
    if config.other:
        params.update(config.other)

    adapter = get_model(model_key)(**params)
    if config.api_key and config.provider in {
        "openai", "anthropic", "cohere", "local",
    }:
        # lm-eval API adapters expose API keys as cached properties backed by env vars.
        # Setting the instance value keeps each judge's credentials isolated.
        setattr(adapter, "api_key", config.api_key)
    return adapter


def call_model_adapter_with_retry(
    adapter: Any,
    prompt: str,
    max_retries: int = 3,
    max_score: float = 1.0,
    provider: str | None = None,
    max_gen_tokens: int = JUDGE_MAX_GEN_TOKENS,
) -> Dict[str, Any]:
    """Call model adapter with retry logic."""

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        last_error = None
        try:
            # Try different methods to call the model based on its type
            model_response: Any = None

            if hasattr(adapter, 'generate'):
                model_response = getattr(adapter, 'generate')(prompt)
            elif hasattr(adapter, "generate_until"):
                request_prompt: Any = prompt
                if hasattr(adapter, "apply_chat_template"):
                    request_prompt = getattr(adapter, "apply_chat_template")(
                        [{"role": "user", "content": prompt}],
                        add_generation_prompt=True,
                    )
                request = Instance(
                    request_type="generate_until",
                    doc={},
                    arguments=(
                        request_prompt,
                        {
                            "until": [],
                            "do_sample": False,
                            "max_gen_toks": max_gen_tokens,
                        },
                    ),
                    idx=0,
                )
                responses = getattr(adapter, "generate_until")([request])
                model_response = responses[0] if responses else None
            elif hasattr(adapter, '_call'):  # pylint: disable=protected-access
                model_response = getattr(adapter, '_call')(prompt)
            elif hasattr(adapter, 'invoke'):
                model_response = getattr(adapter, 'invoke')(prompt)
            elif callable(adapter):
                model_response = adapter(prompt)
            else:
                # Try to find any callable method
                for method_name in ['generate', 'call', 'predict', 'complete']:
                    if hasattr(adapter, method_name):
                        method = getattr(adapter, method_name)
                        if callable(method):
                            model_response = method(prompt)
                            break

            if model_response is None:
                raise ValueError("Could not find a suitable method to call the model adapter")

            # Handle different response formats
            response_text = None
            if isinstance(model_response, tuple):
                response_text = model_response[0]
                logger.debug(
                    "Model returned tuple, using first element: %s",
                    type(model_response[0]),
                )
            elif isinstance(model_response, str):
                response_text = model_response
            elif hasattr(model_response, 'text'):
                response_text = model_response.text
            elif hasattr(model_response, 'content'):
                response_text = model_response.content
            else:
                response_text = str(model_response)

            if response_text is None:
                logger.warning("Received empty response text (attempt %d)", attempt+1)
                response_text = ""

            # Parse the response
            try:
                # Clean the response text
                raw_text = response_text.strip().replace("```json", "").replace("```", "").strip()
                parsed = json.loads(raw_text)

                score = parsed.get("score") if isinstance(parsed, dict) else None
                explanation = parsed.get("explanation") if isinstance(parsed, dict) else None
                if (
                    isinstance(explanation, str)
                    and not isinstance(score, bool)
                    and isinstance(score, (int, float))
                    and math.isfinite(score)
                    and 0 <= score <= max_score
                ):
                    result: Dict[str, Any] = {
                        "score": score,
                        "explanation": explanation,
                        "attempts": attempt + 1,
                    }
                    if isinstance(model_response, SearchReply):
                        result["sources"] = model_response.sources
                    return result

                logger.warning("Missing keys in parsed output (attempt %d): %s", attempt+1, parsed)
            except (json.JSONDecodeError, ValueError, KeyError) as e:  # pylint: disable=broad-exception-caught
                logger.warning("JSON parsing or structure error (attempt %d): %s", attempt+1, e)
                logger.debug("Raw response: %s", response_text)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Model call error (attempt %d): %s", attempt+1, e)
            last_error = e
            if not isinstance(e, EmptyGenerationError) and not is_retryable_error(
                e, provider=provider
            ):
                raise

        if attempt + 1 < max_retries:
            wait_time = min(2 ** attempt, 30)
            logger.info("Retrying after %d seconds...", wait_time)
            time.sleep(wait_time)

    raise RuntimeError(
        f"LLM judge: unable to get a valid response after {max_retries} retries"
    ) from last_error


class BaseLLMJudge(ABC):
    """
    Base class for LLM Judge systems.

    Handles common logic like:
    - Model adapter management
    - Batch processing
    - Result aggregation
    - Error handling

    Subclasses must implement:
    - get_evaluation_prompt(): Returns the prompt template
    - normalize_score(): Normalizes raw score to 0-1 range
    - get_max_score(): Returns maximum possible raw score
    """

    # What a valid score is, as told to the judge after a custom prompt.
    SCORE_RULE = "a number between 0 and 1, inclusive. Decimal scores are allowed."

    def __init__(
        self,
        model_configs: List[ModelConfig],
        aggregation_method: str = "mean",
        custom_prompt: Optional[str] = None,
        threshold: float = 0.7
    ):
        if not model_configs:
            raise ValueError("At least one judge model configuration is required")
        if aggregation_method not in {"mean", "median"}:
            raise ValueError("aggregation_method must be 'mean' or 'median'")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        self.model_configs = model_configs
        self.model_adapters = [create_model_adapter(config) for config in model_configs]
        self.aggregation_method = aggregation_method
        self.threshold = threshold
        self.custom_prompt = custom_prompt

    @abstractmethod
    def get_evaluation_prompt(self) -> str:
        """Get the evaluation prompt template. Must be implemented by subclasses."""

    def get_reference_free_prompt(self) -> str:
        """Built-in prompt for items without a ground truth; only open-ended judges grade those."""
        raise NotImplementedError(f"{type(self).__name__} requires a ground truth answer")

    @abstractmethod
    def normalize_score(self, raw_score: float) -> float:
        """
        Normalize raw score to 0-1 range.

        Args:
            raw_score: The raw score from the model

        Returns:
            Normalized score between 0 and 1
        """

    @abstractmethod
    def get_max_score(self) -> float:
        """Get the maximum possible raw score."""

    def _with_answer_format(self, criteria: str, has_reference: bool) -> str:
        """Add the reply format to custom criteria, which only say how to grade."""
        reference = " and the reference answer in [GROUND TRUTH]" if has_reference else ""
        return f"""{criteria}

Apply the criteria above to the text in [GENERATED OUTPUT], using the request in [PROMPT]\
{reference}.

**Output Format:**
Your output must be *only* a JSON object containing two keys:
1. `score`: {self.SCORE_RULE}
2. `explanation`: A brief, concise string explaining *why* you assigned that score."""

    def _evaluate_single_model(
        self,
        question: str,
        reference_answer: str,
        given_answer: str,
        context: Optional[str],
        config: ModelConfig,
        adapter: Any,
        custom_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate using a single model with proper error handling."""
        # Create the prompt (per-call > instance-level > default)
        has_reference = bool(reference_answer and reference_answer.strip())
        criteria = custom_prompt or config.custom_prompt or self.custom_prompt
        if criteria:
            prompt = self._with_answer_format(criteria, has_reference)
        elif has_reference:
            prompt = self.get_evaluation_prompt()
        else:
            prompt = self.get_reference_free_prompt()
        if config.web_search_sites is not None:
            prompt += search_instructions(config.web_search_sites)
        prompt += f'\n\n[PROMPT]\n{question}\n[/PROMPT]\n'
        if context:
            prompt += f'\n[CONTEXT]\n{context}\n[/CONTEXT]\n'
        if has_reference:
            prompt += f'[GROUND TRUTH]\n{reference_answer}\n[/GROUND TRUTH]\n'
        prompt += f'[GENERATED OUTPUT]\n{given_answer}\n[/GENERATED OUTPUT]'

        try:
            # Call the model with retry logic
            call_kwargs: Dict[str, Any] = {
                "max_score": self.get_max_score(),
                "provider": config.provider,
            }
            if config.max_output_tokens is not None:
                call_kwargs["max_gen_tokens"] = config.max_output_tokens
            checkpoint = active()
            name = fingerprint("judge", config.name, config.endpoint_url, call_kwargs, prompt)
            result = checkpoint.get(name) if checkpoint else None
            if result is None:
                result = call_model_adapter_with_retry(adapter, prompt, **call_kwargs)
                if checkpoint:
                    checkpoint.save(name, result)

            raw_score = result["score"]
            explanation = result["explanation"]

            # Normalize score using subclass-specific logic
            if raw_score is None:
                raise RuntimeError(f"LLM judge {config.name} returned no score")
            norm_score = self.normalize_score(raw_score)
            passed = norm_score >= self.threshold

            evaluation = {
                "model": config.name,
                "provider": config.provider,
                "score": norm_score,
                "raw_score": raw_score,
                "passed": passed,
                "explanation": explanation,
                "attempts": result["attempts"],
            }
            if "sources" in result:
                evaluation["sources"] = result["sources"]
            return evaluation

        except Exception:
            logger.error("Error evaluating with %s", config.name, exc_info=True)
            raise

    def evaluate_answer(
        self,
        question: str,
        reference_answer: str,
        given_answer: str,
        context: Optional[str] = None,
        test_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        custom_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate a single answer using multiple models."""
        model_results = []

        # Evaluate using each model
        for config, adapter in zip(self.model_configs, self.model_adapters):
            result = self._evaluate_single_model(
                question, reference_answer, given_answer, context, config, adapter,
                custom_prompt=custom_prompt,
            )
            model_results.append(result)

        # Aggregate results
        agg = self._aggregate_model_results(model_results)

        return {
            "overall_score": agg["overall_score"],
            "overall_raw_score": agg["overall_raw_score"],
            "overall_passed": agg["overall_score"] >= self.threshold,
            "aggregation_method": self.aggregation_method,
            "model_results": model_results,
            "aggregated_explanation": agg["aggregated_explanation"],
            "metadata": {
                "question": question,
                "reference_answer": reference_answer,
                "evaluated_answer": given_answer,
                "context": context,
                "test_id": test_id,
                **(metadata or {})
            }
        }

    def _aggregate_model_results(self, model_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate results across models."""
        valid_results = [
            res
            for res in model_results
            if res.get("score") is not None and res.get("raw_score") is not None
        ]
        if len(valid_results) != len(model_results):
            raise RuntimeError(
                "LLM judge coverage incomplete: "
                f"expected {len(model_results)} scores, scored {len(valid_results)}"
            )
        scores = [res["score"] for res in valid_results]
        raw_scores = [res["raw_score"] for res in valid_results]

        if not model_results:
            raise RuntimeError("LLM judge coverage incomplete: expected 0 scores, scored 0")
        if any(
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            for score in [*scores, *raw_scores]
        ):
            raise RuntimeError("LLM judge produced invalid model scores")

        use_median = self.aggregation_method == "median"
        agg_score = median(scores) if use_median else mean(scores)
        agg_raw = (
            (median(raw_scores) if use_median else mean(raw_scores))
            if raw_scores else 0
        )

        explanation = (f"Aggregated ({self.aggregation_method}) score: {agg_score:.4f}. " +
                      "; ".join(f"{res['model']}: {res['explanation']}" for res in model_results))

        return {
            "overall_score": agg_score,
            "overall_raw_score": agg_raw,
            "aggregated_explanation": explanation
        }

    def evaluate_batch(
        self,
        test_cases: Union[List[Any], List[Dict[str, Any]], List[TestCaseDict]],
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """Evaluate a batch of test cases."""
        results = []
        iterator = tqdm(test_cases, desc="Evaluating", unit="case") if show_progress else test_cases

        for tc in iterator:
            # Convert to standard format
            question: str
            reference_answer: str
            given_answer: str
            context: str | None = None
            test_id: str | None = None
            metadata: Dict[str, Any] | None = None

            if all(
                hasattr(tc, attr)
                for attr in ("input", "expected_output", "actual_output")
            ):
                object_case = cast(Any, tc)
                question = object_case.input or ""
                reference_answer = object_case.expected_output or ""
                given_answer = object_case.actual_output or ""
                context_list = getattr(object_case, "context", None)
                context = "\n".join(context_list) if context_list else None
                test_id = getattr(object_case, "id", None)
                metadata = getattr(object_case, "metadata", None)
            elif isinstance(tc, dict):
                question = tc.get("question", "")
                reference_answer = tc.get("reference_answer", "")
                given_answer = tc.get("given_answer", "")
                context = tc.get("context")
                test_id = tc.get("id")
                metadata = tc.get("metadata")
            elif isinstance(tc, TestCaseDict):
                question = tc.question
                reference_answer = tc.reference_answer
                given_answer = tc.given_answer
                context = tc.context
                test_id = tc.id
                metadata = tc.metadata
            else:
                raise TypeError(f"Unsupported test case type: {type(tc)}")

            result = self.evaluate_answer(
                question=question or "",
                reference_answer=reference_answer or "",
                given_answer=given_answer or "",
                context=context,
                test_id=test_id,
                metadata=metadata
            )
            results.append(result)

        return {
            "individual_results": results,
            "batch_statistics": self._calculate_batch_statistics(results)
        }

    def _calculate_batch_statistics(self, results: List[Dict[str, Any]]):
        """Calculate batch statistics."""
        scores = [r["overall_score"] for r in results]
        raw_scores = [r["overall_raw_score"] for r in results]

        return {
            "total_test_cases": len(results),
            "average_score": mean(scores),
            "median_score": median(scores),
            "average_raw_score": mean(raw_scores),
            "median_raw_score": median(raw_scores),
            "pass_rate": (
                sum(1 for s in scores if s >= self.threshold) / len(scores)
                if scores
                else 0
            ),
        }

    def save_results(self, results: Dict[str, Any], filename: str) -> None:
        """Save results to file."""
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", filename)
