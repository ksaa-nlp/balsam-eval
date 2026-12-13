# Rubric-based evaluation

An optional strategy for the `llm_as_judge` metric. The judge scores each
criterion of an approved rubric, and the runner calculates the final score.
It is enabled only when `RUBRIC_CONFIG_PATH` is set.

## Snapshot

One JSON file per job (the platform runs one job per category):

```json
{
  "schema_version": 1,
  "strategy": "rubric_based",
  "scoring": { "method": "integer_range_mean", "min_score": 0, "max_score": 100, "step": 1 },
  "global_instructions": null,
  "judge_context_tokens": 128000,
  "rubric": {
    "id": "7",
    "version": 2,
    "content": "Full approved rubric text",
    "content_hash": "sha256 of content",
    "criteria": [
      { "id": "C1", "title": "Accuracy" },
      { "id": "C2", "allowed_scores": [0, 100] }
    ]
  },
  "items": {
    "<dataset_item_id>": {
      "active_criteria": ["C1"],
      "excluded_criteria": ["C2"],
      "criterion_caps": { "C1": 60 },
      "evidence_key": {},
      "structured_facts": {},
      "reference_output": null,
      "rubric_id": "7",
      "rubric_version": 2
    }
  }
}
```

Every `items` field is optional. An item without metadata activates every
criterion of the rubric. Local files without `dataset_item_id` are matched by `id`.

The snapshot is judge-only data. It stays in memory, is never merged into the
dataset files, and never reaches the evaluated model.

The job stops before any model call when the snapshot is invalid: unknown
criteria, no active criteria, a different rubric version, a content hash
mismatch, or a cap outside the scale. Datasets must use `llm_as_judge`, and
image or audio inputs are rejected because judges only receive text.

## Judge output

```json
{ "criteria": [{ "criterion_id": "C1", "score": 55, "explanation": "...", "evidence": ["..."] }] }
```

Invalid output is retried (three attempts) and never corrected. A sample that
still fails is marked `failed`; a prompt that does not fit `judge_context_tokens`
is marked `unsupported` and nothing is truncated. Neither counts as a score.

## Score

`raw_score` = sum of active criterion scores / number of active criteria, and
`score` = (raw_score - min) / (max - min). Values are not rounded. With several
judges, criterion scores are averaged across judges first. An empty model
response earns the minimum score, as with the standard judge.

## Result file

The usual fields are kept. Rubric jobs add `evaluation` (strategy, rubric id,
version and hash, scoring, coverage) and, per sample, `evaluation_details`
(status, score, raw_score, explanation, criteria, active and excluded criteria).
`average_scores` covers evaluated samples only, so read it with
`evaluation.coverage`.

## Custom prompts

Standard custom prompts (judge, dataset or item level) use a different output
contract and are ignored by this strategy. Use `global_instructions` instead.
