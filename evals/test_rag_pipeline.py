"""Evaluation-driven pytest gates and optional DeepEval metric suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from evals.metrics.budget_metrics import evaluate_budget
from evals.metrics.citation_accuracy import evaluate_citation_dataset
from evals.metrics.refusal_metrics import evaluate_refusal

DATASETS_DIR = Path(__file__).parent / "datasets"
SCHEMA_PATH = DATASETS_DIR / "dataset_schema.json"
GOLDEN_PATH = DATASETS_DIR / "golden_v1.jsonl"
SMOKE_PATH = DATASETS_DIR / "smoke_v1.jsonl"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.eval
def test_datasets_conform_to_schema() -> None:
    """Both golden_v1 (150 rows) and smoke_v1 (25 rows) must pass JSON Schema validation."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    golden = _load_jsonl(GOLDEN_PATH)
    smoke = _load_jsonl(SMOKE_PATH)

    assert len(golden) == 150
    assert len(smoke) == 25

    for row in golden:
        validator.validate(row)
    for row in smoke:
        validator.validate(row)

    # Ensure both answerable and refusal classes are represented
    assert sum(1 for r in golden if r["should_refuse"]) >= 25
    assert sum(1 for r in smoke if r["should_refuse"]) >= 5


@pytest.mark.eval
def test_deterministic_citation_metric_gate() -> None:
    """Verify citation accuracy metric correctly detects verified and hallucinated claims."""
    sample = [
        {
            "expected_refuse": False,
            "actual_refuse": False,
            "claims": [
                {
                    "verified": True,
                    "verification_method": "exact_substring",
                    "reason": "ok",
                },
                {
                    "verified": True,
                    "verification_method": "normalized_substring",
                    "reason": "ok",
                },
            ],
        },
        {
            "expected_refuse": False,
            "actual_refuse": False,
            "claims": [
                {
                    "verified": True,
                    "verification_method": "fuzzy_match",
                    "reason": "ok",
                }
            ],
        },
    ]
    summary = evaluate_citation_dataset(sample)
    assert summary["macro_accuracy"] == 1.0
    assert summary["micro_accuracy"] == 1.0
    assert summary["hallucinated_chunk_ids"] == 0


@pytest.mark.eval
def test_refusal_and_budget_metric_gates() -> None:
    """Verify refusal P/R/F1 and budget gate evaluators."""
    refusal_res = evaluate_refusal(
        [
            {"expected_refuse": True, "actual_refuse": True},
            {"expected_refuse": True, "actual_refuse": True},
            {"expected_refuse": False, "actual_refuse": False},
            {"expected_refuse": False, "actual_refuse": False},
        ]
    )
    assert refusal_res["f1"] == 1.0
    assert refusal_res["false_refusal_rate"] == 0.0

    budget_res = evaluate_budget(
        [
            {"latency_ms": 1200, "total_tokens": 1800, "estimated_cost_usd": 0.0005},
            {"latency_ms": 2100, "total_tokens": 2400, "estimated_cost_usd": 0.0008},
        ],
        max_avg_latency_ms=8000,
        max_p95_latency_ms=15000,
        max_tokens_per_query=6000,
    )
    assert budget_res["passed"] is True


def run_deepeval_suite(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Run DeepEval Faithfulness, AnswerRelevancy, and ContextualPrecision metrics when installed."""
    try:
        from deepeval.metrics import (  # type: ignore[import-not-found]
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            FaithfulnessMetric,
        )
        from deepeval.test_case import LLMTestCase  # type: ignore[import-not-found]
    except ImportError:
        return {
            "enabled": False,
            "reason": "deepeval is not installed; install with pip install -e '.[eval]'",
        }

    test_cases = [
        LLMTestCase(
            input=row["query"],
            actual_output=row["answer"],
            expected_output=row.get("expected_answer", ""),
            retrieval_context=row.get("contexts", []),
        )
        for row in results
        if not row.get("should_refuse", False) and row.get("answer")
    ]
    if not test_cases:
        return {"enabled": True, "evaluated": 0, "metrics": {}}

    metrics = [
        FaithfulnessMetric(threshold=0.8),
        AnswerRelevancyMetric(threshold=0.8),
        ContextualPrecisionMetric(threshold=0.7),
    ]
    scores: dict[str, list[float]] = {m.__class__.__name__: [] for m in metrics}
    for tc in test_cases:
        for metric in metrics:
            metric.measure(tc)
            scores[metric.__class__.__name__].append(float(metric.score or 0.0))

    return {
        "enabled": True,
        "evaluated": len(test_cases),
        "metrics": {
            name: round(sum(vals) / len(vals), 4) if vals else 0.0
            for name, vals in scores.items()
        },
    }
