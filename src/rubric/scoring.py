"""Validation of judge output and the ``integer_range_mean`` calculation.

The judge only scores criteria. The final score is always computed here, and
output that breaks the contract is rejected instead of being corrected.
"""

import json
import re
from typing import Any, TypedDict

from src.rubric.config import (
    ItemEvaluation,
    RubricEvaluationConfig,
    is_on_scale,
)

_FENCE = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL | re.IGNORECASE)


class JudgeOutputError(ValueError):
    """Judge output broke the contract. Messages never quote judge content."""


class CriterionScore(TypedDict):
    """One validated criterion result."""

    criterion_id: str
    score: float
    explanation: str
    evidence: list[str]


def _reject_constant(_: str) -> Any:
    raise JudgeOutputError("output contains NaN or Infinity")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise JudgeOutputError("output repeats a JSON key")
    return result


def parse_judge_output(
    text: str, config: RubricEvaluationConfig, item: ItemEvaluation
) -> list[CriterionScore]:
    """Return the validated scores in rubric order, or raise ``JudgeOutputError``."""
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    try:
        payload = json.loads(
            fenced.group(1) if fenced else stripped,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except json.JSONDecodeError as exc:
        raise JudgeOutputError("output is not valid JSON") from exc

    entries = payload.get("criteria") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise JudgeOutputError("output has no criteria list")

    scores: dict[str, CriterionScore] = {}
    for entry in entries:
        score = _parse_entry(entry, config, item)
        if score["criterion_id"] in scores:
            raise JudgeOutputError(f"criterion '{score['criterion_id']}' is duplicated")
        scores[score["criterion_id"]] = score

    missing = [c for c in item.active_criteria if c not in scores]
    if missing:
        raise JudgeOutputError(f"active criteria are missing: {missing}")
    return [scores[criterion_id] for criterion_id in item.active_criteria]


def _parse_entry(
    entry: Any, config: RubricEvaluationConfig, item: ItemEvaluation
) -> CriterionScore:
    if not isinstance(entry, dict):
        raise JudgeOutputError("a criterion result is not an object")
    criterion_id = entry.get("criterion_id")
    if not isinstance(criterion_id, str) or criterion_id not in config.criteria:
        raise JudgeOutputError("output contains an unknown criterion")
    if criterion_id not in item.active_criteria:
        raise JudgeOutputError(f"criterion '{criterion_id}' is excluded but was scored")

    score = entry.get("score")
    if isinstance(score, bool) or not isinstance(score, int):
        raise JudgeOutputError(f"score of '{criterion_id}' is not an integer")
    if not is_on_scale(score, config.scoring):
        raise JudgeOutputError(f"score of '{criterion_id}' is outside the scale")
    allowed = config.criteria[criterion_id].allowed_scores
    if allowed is not None and score not in allowed:
        raise JudgeOutputError(f"score of '{criterion_id}' is not an allowed value")
    cap = item.criterion_caps.get(criterion_id)
    if cap is not None and score > cap:
        raise JudgeOutputError(f"score of '{criterion_id}' exceeds its cap")

    explanation = entry.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise JudgeOutputError(f"explanation of '{criterion_id}' is missing")
    evidence = entry.get("evidence", [])
    if not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence):
        raise JudgeOutputError(f"evidence of '{criterion_id}' is not a list of strings")
    return {
        "criterion_id": criterion_id,
        "score": score,
        "explanation": explanation,
        "evidence": evidence,
    }


def integer_range_mean(criteria: list[CriterionScore]) -> float:
    """Arithmetic mean of the active criterion scores, at full precision."""
    if not criteria:
        raise ValueError("at least one active criterion is required")
    return sum(entry["score"] for entry in criteria) / len(criteria)
