"""Immutable configuration of one rubric-based evaluation job.

The backend pins everything the judge needs (category rubric, scoring settings
and per-item judge-only metadata) in a single JSON snapshot and passes its
location in ``RUBRIC_CONFIG_PATH``. Without that variable the runner keeps its
standard behaviour. The snapshot is judge-only data: it is held in memory and
must never be written into the dataset files handed to the evaluated model.
"""

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

RUBRIC_STRATEGY = "rubric_based"
SUPPORTED_SCHEMA_VERSION = 1
INTEGER_RANGE_MEAN = "integer_range_mean"
DEFAULT_JUDGE_CONTEXT_TOKENS = 128_000


class RubricConfigError(ValueError):
    """The rubric evaluation is misconfigured and must not start."""


@dataclass(frozen=True)
class ScoringSettings:
    """Scale and aggregation applied to every active criterion."""

    method: str = INTEGER_RANGE_MEAN
    min_score: int = 0
    max_score: int = 100
    step: int = 1


@dataclass(frozen=True)
class RubricCriterion:
    """One criterion of the approved rubric."""

    criterion_id: str
    title: Optional[str] = None
    allowed_scores: Optional[tuple[int, ...]] = None


@dataclass(frozen=True)
class ItemEvaluation:
    """Judge-only metadata of one dataset item, resolved against the rubric."""

    active_criteria: tuple[str, ...]
    excluded_criteria: tuple[str, ...] = ()
    criterion_caps: Mapping[str, int] = field(default_factory=dict)
    evidence_key: Any = None
    structured_facts: Any = None
    reference_output: Optional[str] = None


@dataclass(frozen=True)
class RubricEvaluationConfig:
    """Validated rubric snapshot for one category job."""

    rubric_id: str
    rubric_version: int
    content_hash: str
    content: str
    criteria: Mapping[str, RubricCriterion]
    scoring: ScoringSettings
    items: Mapping[str, ItemEvaluation]
    global_instructions: Optional[str] = None
    judge_context_tokens: int = DEFAULT_JUDGE_CONTEXT_TOKENS

    def item(self, item_id: str) -> ItemEvaluation:
        """Return the metadata of an item; every criterion is active by default."""
        found = self.items.get(item_id)
        if found is not None:
            return found
        return ItemEvaluation(active_criteria=tuple(self.criteria))


def _fail(message: str) -> RubricConfigError:
    return RubricConfigError(f"Invalid rubric evaluation config: {message}")


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(f"{name} must be an object")
    return value


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(f"{name} must be an integer")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{name} must be a non-empty string")
    return value


def _optional_text(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise _fail(f"{name} must be a string")
    return value if value.strip() else None


def _id_list(value: Any, name: str) -> Optional[tuple[str, ...]]:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(entry, str) and entry.strip() for entry in value
    ):
        raise _fail(f"{name} must be a list of criterion ids")
    ids = tuple(entry.strip() for entry in value)
    if len(set(ids)) != len(ids):
        raise _fail(f"{name} contains duplicate criterion ids")
    return ids


def _parse_scoring(raw: Any) -> ScoringSettings:
    scoring = _object(raw, "scoring")
    settings = ScoringSettings(
        method=scoring.get("method", INTEGER_RANGE_MEAN),
        min_score=_integer(scoring.get("min_score", 0), "scoring.min_score"),
        max_score=_integer(scoring.get("max_score", 100), "scoring.max_score"),
        step=_integer(scoring.get("step", 1), "scoring.step"),
    )
    if settings.method != INTEGER_RANGE_MEAN:
        raise _fail(f"unsupported scoring method '{settings.method}'")
    if settings.max_score <= settings.min_score:
        raise _fail("scoring.max_score must be greater than scoring.min_score")
    if settings.step < 1 or (settings.max_score - settings.min_score) % settings.step:
        raise _fail("scoring.step must evenly divide the score range")
    return settings


def is_on_scale(score: int, scoring: ScoringSettings) -> bool:
    """True when ``score`` is inside the range and lands on a step."""
    return (
        scoring.min_score <= score <= scoring.max_score
        and (score - scoring.min_score) % scoring.step == 0
    )


def _parse_criteria(raw: Any, scoring: ScoringSettings) -> dict[str, RubricCriterion]:
    if not isinstance(raw, list) or not raw:
        raise _fail("rubric.criteria must be a non-empty list")
    criteria: dict[str, RubricCriterion] = {}
    for index, entry in enumerate(raw):
        criterion = _object(entry, f"rubric.criteria[{index}]")
        criterion_id = _text(criterion.get("id"), f"rubric.criteria[{index}].id").strip()
        if criterion_id in criteria:
            raise _fail(f"duplicate rubric criterion '{criterion_id}'")
        allowed = criterion.get("allowed_scores")
        if allowed is not None:
            if not isinstance(allowed, list) or not allowed:
                raise _fail(f"allowed_scores of '{criterion_id}' must be a non-empty list")
            allowed = tuple(
                sorted({_integer(v, f"allowed_scores of '{criterion_id}'") for v in allowed})
            )
            if not all(is_on_scale(value, scoring) for value in allowed):
                raise _fail(f"allowed_scores of '{criterion_id}' are outside the scale")
        criteria[criterion_id] = RubricCriterion(
            criterion_id=criterion_id,
            title=_optional_text(criterion.get("title"), f"title of '{criterion_id}'"),
            allowed_scores=allowed,
        )
    return criteria


def _parse_item(
    item_id: str,
    raw: Any,
    criteria: Mapping[str, RubricCriterion],
    scoring: ScoringSettings,
    rubric_id: str,
    rubric_version: int,
) -> ItemEvaluation:
    item = _object(raw, f"items['{item_id}']")
    excluded = _id_list(item.get("excluded_criteria"), f"excluded_criteria of '{item_id}'") or ()
    active = _id_list(item.get("active_criteria"), f"active_criteria of '{item_id}'")

    unknown = [c for c in (*(active or ()), *excluded) if c not in criteria]
    if unknown:
        raise _fail(f"item '{item_id}' uses criteria missing from the rubric: {unknown}")
    if active is None:
        active = tuple(c for c in criteria if c not in excluded)
    overlap = [c for c in active if c in excluded]
    if overlap:
        raise _fail(f"item '{item_id}' both activates and excludes {overlap}")
    if not active:
        raise _fail(f"item '{item_id}' has no active criteria")

    item_rubric_id = item.get("rubric_id")
    if item_rubric_id is not None and str(item_rubric_id) != rubric_id:
        raise _fail(f"item '{item_id}' was prepared for a different rubric")
    item_version = item.get("rubric_version")
    if item_version is not None and (
        _integer(item_version, f"rubric_version of '{item_id}'") != rubric_version
    ):
        raise _fail(
            f"item '{item_id}' was prepared for rubric version {item_version}, "
            f"but the evaluation uses version {rubric_version}"
        )

    caps: dict[str, int] = {}
    for criterion_id, cap in _object(
        item.get("criterion_caps") or {}, f"criterion_caps of '{item_id}'"
    ).items():
        if criterion_id not in criteria:
            raise _fail(f"item '{item_id}' caps unknown criterion '{criterion_id}'")
        value = _integer(cap, f"cap of '{criterion_id}' in item '{item_id}'")
        if not scoring.min_score <= value <= scoring.max_score:
            raise _fail(f"cap of '{criterion_id}' in item '{item_id}' is outside the scale")
        allowed = criteria[criterion_id].allowed_scores
        if allowed and value < allowed[0]:
            raise _fail(f"cap of '{criterion_id}' in item '{item_id}' leaves no allowed score")
        caps[criterion_id] = value

    return ItemEvaluation(
        active_criteria=active,
        excluded_criteria=excluded,
        criterion_caps=caps,
        evidence_key=item.get("evidence_key"),
        structured_facts=item.get("structured_facts"),
        reference_output=_optional_text(
            item.get("reference_output"), f"reference_output of '{item_id}'"
        ),
    )


def parse_rubric_config(raw: Any) -> RubricEvaluationConfig:
    """Validate a backend snapshot before any model is called."""
    config = _object(raw, "root")
    if config.get("schema_version") != SUPPORTED_SCHEMA_VERSION:
        raise _fail(f"unsupported schema_version {config.get('schema_version')!r}")
    if config.get("strategy") != RUBRIC_STRATEGY:
        raise _fail(f"unsupported strategy {config.get('strategy')!r}")

    scoring = _parse_scoring(config.get("scoring"))
    rubric = _object(config.get("rubric"), "rubric")
    rubric_id = str(rubric.get("id") or "").strip()
    if not rubric_id:
        raise _fail("rubric.id is required")
    rubric_version = _integer(rubric.get("version"), "rubric.version")
    content = _text(rubric.get("content"), "rubric.content")
    content_hash = _text(rubric.get("content_hash"), "rubric.content_hash")
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != content_hash:
        raise _fail("rubric.content does not match rubric.content_hash")
    criteria = _parse_criteria(rubric.get("criteria"), scoring)

    items = {
        str(item_id): _parse_item(
            str(item_id), entry, criteria, scoring, rubric_id, rubric_version
        )
        for item_id, entry in _object(config.get("items") or {}, "items").items()
    }
    context_tokens = _integer(
        config.get("judge_context_tokens", DEFAULT_JUDGE_CONTEXT_TOKENS),
        "judge_context_tokens",
    )
    if context_tokens < 1:
        raise _fail("judge_context_tokens must be positive")

    return RubricEvaluationConfig(
        rubric_id=rubric_id,
        rubric_version=rubric_version,
        content_hash=content_hash,
        content=content,
        criteria=criteria,
        scoring=scoring,
        items=items,
        global_instructions=_optional_text(
            config.get("global_instructions"), "global_instructions"
        ),
        judge_context_tokens=context_tokens,
    )


def load_rubric_config_text(text: str) -> RubricEvaluationConfig:
    """Parse and validate the snapshot JSON."""
    try:
        raw = json.loads(text)
    except ValueError as exc:
        raise _fail("not valid JSON") from exc
    return parse_rubric_config(raw)


def normalize_score(raw_score: float, scoring: ScoringSettings) -> float:
    """Map a raw score to 0-1 without rounding."""
    value = (raw_score - scoring.min_score) / (scoring.max_score - scoring.min_score)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("normalized score is outside 0-1")
    return value
