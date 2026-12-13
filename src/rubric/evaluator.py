"""Runs the rubric judge for each sample and keeps the structured details."""

import logging
from statistics import mean
from typing import Any, NamedTuple, Optional

from src.llm_judger.base_llm_judge import (
    JUDGE_MAX_GEN_TOKENS,
    ModelConfig,
    call_model_adapter_with_retry,
    create_model_adapter,
)
from src.rubric.config import (
    RUBRIC_STRATEGY,
    ItemEvaluation,
    RubricConfigError,
    RubricEvaluationConfig,
    normalize_score,
)
from src.rubric.prompt import build_rubric_prompt, estimate_tokens
from src.rubric.scoring import (
    CriterionScore,
    integer_range_mean,
    parse_judge_output,
)
from src.task import _is_audio_file, _is_image_file

logger = logging.getLogger(__name__)

STATUS_EVALUATED = "evaluated"
STATUS_FAILED = "failed"
STATUS_UNSUPPORTED = "unsupported"

EMPTY_RESPONSE_EXPLANATION = "The model returned an empty response."


class RubricJudgeItem(NamedTuple):
    """Standard judge item plus the identifiers the rubric path needs."""

    question: str
    gold: Any
    pred: Any
    mcq_options: Optional[list]
    custom_prompt: Optional[str]
    item_id: str
    instruction: str
    sample_input: str


class PromptTooLargeError(RuntimeError):
    """The complete prompt does not fit the judge; nothing is truncated."""


def item_id_of(doc: dict[str, Any]) -> str:
    """Identifier used by the backend snapshot, or the file id for local runs."""
    item_id = doc.get("dataset_item_id")
    if item_id in (None, ""):
        item_id = doc.get("id")
    return str(item_id)


class RubricEvaluator:
    """Scores samples with one pinned rubric and one or more judges."""

    def __init__(self, config: RubricEvaluationConfig, judges: list[ModelConfig]):
        if not judges:
            raise RubricConfigError("Rubric evaluation requires at least one judge")
        self.config = config
        self.judges = [(judge, create_model_adapter(judge)) for judge in judges]
        self._details: dict[tuple[str, str], dict[str, Any]] = {}

    def details(self, item: RubricJudgeItem) -> dict[str, Any]:
        """Evaluate a sample once and return its ``evaluation_details``."""
        key = (item.item_id, str(item.pred))
        if key not in self._details:
            self._details[key] = self._evaluate(item)
        return self._details[key]

    def _evaluate(self, item: RubricJudgeItem) -> dict[str, Any]:
        spec = self.config.item(item.item_id)
        base: dict[str, Any] = {
            "strategy": RUBRIC_STRATEGY,
            "rubric_id": self.config.rubric_id,
            "rubric_version": self.config.rubric_version,
            "rubric_hash": self.config.content_hash,
            "active_criteria": list(spec.active_criteria),
            "excluded_criteria": list(spec.excluded_criteria),
        }
        try:
            if item.pred is None or not str(item.pred).strip():
                # Same rule as the standard judge: no answer earns no credit.
                criteria = [
                    CriterionScore(
                        criterion_id=criterion_id,
                        score=self.config.scoring.min_score,
                        explanation=EMPTY_RESPONSE_EXPLANATION,
                        evidence=[],
                    )
                    for criterion_id in spec.active_criteria
                ]
                judges: list[dict[str, Any]] = []
            else:
                criteria, judges = self._judge(item, spec)
            raw_score = integer_range_mean(criteria)
            score = normalize_score(raw_score, self.config.scoring)
        except PromptTooLargeError as exc:
            logger.error("Rubric judge skipped item %s: %s", item.item_id, exc)
            return {**base, "status": STATUS_UNSUPPORTED, "error": str(exc)}
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A judge problem is not a poor answer: record it, never score it.
            logger.error("Rubric judge failed for item %s: %s", item.item_id, exc)
            return {**base, "status": STATUS_FAILED, "error": str(exc)[:1000]}

        return {
            **base,
            "status": STATUS_EVALUATED,
            "score": score,
            "raw_score": raw_score,
            "explanation": "\n".join(
                f"{entry['criterion_id']}: {entry['explanation']}" for entry in criteria
            ),
            "criteria": criteria,
            **({"judges": judges} if len(judges) > 1 else {}),
        }

    def _judge(
        self, item: RubricJudgeItem, spec: ItemEvaluation
    ) -> tuple[list[CriterionScore], list[dict[str, Any]]]:
        gold = "" if item.gold is None else str(item.gold)
        sample_input = item.sample_input
        if item.mcq_options:
            options = "\n".join(
                f"{chr(65 + index)}) {option}"
                for index, option in enumerate(item.mcq_options)
            )
            sample_input = f"{sample_input}\n{options}"
        prompt = build_rubric_prompt(
            self.config,
            spec,
            instruction=item.instruction,
            sample_input=sample_input,
            response=str(item.pred),
            reference_output=spec.reference_output or gold,
        )

        results: list[dict[str, Any]] = []
        for judge, adapter in self.judges:
            output_tokens = judge.max_output_tokens or JUDGE_MAX_GEN_TOKENS
            needed = estimate_tokens(prompt) + output_tokens
            if needed > self.config.judge_context_tokens:
                raise PromptTooLargeError(
                    f"prompt needs about {needed} tokens but the judge context is "
                    f"{self.config.judge_context_tokens}"
                )
            criteria = call_model_adapter_with_retry(
                adapter,
                prompt,
                provider=judge.provider,
                max_gen_tokens=output_tokens,
                parse_response=lambda text: {
                    "criteria": parse_judge_output(text, self.config, spec)
                },
            )["criteria"]
            results.append({"model": judge.name, "criteria": criteria})

        if len(results) == 1:
            return results[0]["criteria"], results
        merged: list[CriterionScore] = []
        for index, criterion_id in enumerate(spec.active_criteria):
            entries = [(r["model"], r["criteria"][index]) for r in results]
            merged.append(
                CriterionScore(
                    criterion_id=criterion_id,
                    score=mean(entry["score"] for _, entry in entries),
                    explanation="; ".join(
                        f"{model}: {entry['explanation']}" for model, entry in entries
                    ),
                    evidence=list(
                        dict.fromkeys(e for _, entry in entries for e in entry["evidence"])
                    ),
                )
            )
        return merged, results

    def summary(self, details: list[dict[str, Any]]) -> dict[str, Any]:
        """Echo the pinned configuration and the coverage of one result file."""
        statuses = [entry["status"] for entry in details]
        return {
            "strategy": RUBRIC_STRATEGY,
            "rubric_id": self.config.rubric_id,
            "rubric_version": self.config.rubric_version,
            "rubric_hash": self.config.content_hash,
            "scoring": {
                "method": self.config.scoring.method,
                "min_score": self.config.scoring.min_score,
                "max_score": self.config.scoring.max_score,
                "step": self.config.scoring.step,
            },
            "coverage": {
                "expected": len(statuses),
                "evaluated": statuses.count(STATUS_EVALUATED),
                "failed": statuses.count(STATUS_FAILED),
                "unsupported": statuses.count(STATUS_UNSUPPORTED),
            },
        }


_ACTIVE: Optional[RubricEvaluator] = None


def set_rubric_evaluator(evaluator: Optional[RubricEvaluator]) -> None:
    """Enable the rubric strategy for this process, or disable it with ``None``."""
    global _ACTIVE  # pylint: disable=global-statement
    _ACTIVE = evaluator


def get_rubric_evaluator() -> Optional[RubricEvaluator]:
    """Return the active evaluator; ``None`` means the standard strategy."""
    return _ACTIVE


def validate_rubric_dataset(dataset: Any) -> None:
    """Reject a pool file the rubric strategy cannot evaluate faithfully."""
    metrics = dataset.metric if isinstance(dataset.metric, list) else [dataset.metric]
    names = [m.get("metric") if isinstance(m, dict) else m for m in metrics]
    if "llm_as_judge" not in names:
        raise RubricConfigError(
            "Rubric evaluation requires the llm_as_judge metric on every dataset"
        )
    items = dataset.data.get("test") or []
    if not items:
        raise RubricConfigError("Rubric evaluation requires test items")
    if any(
        _is_image_file(str(value)) or _is_audio_file(str(value))
        for item in items
        for value in (
            item["input"] if isinstance(item.get("input"), list) else []
        )
    ):
        # Judges only receive text, so they cannot verify image or audio criteria.
        raise RubricConfigError(
            "Rubric evaluation does not support image or audio inputs yet"
        )
    ids = [item_id_of(item) for item in items]
    if len(set(ids)) != len(ids):
        raise RubricConfigError("Rubric evaluation requires unique item ids")
