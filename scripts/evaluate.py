"""CLI script to run deterministic and optional DeepEval evaluation over golden/smoke datasets."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from evals.metrics.budget_metrics import evaluate_budget
from evals.metrics.citation_accuracy import evaluate_citation_dataset
from evals.metrics.refusal_metrics import evaluate_refusal
from src.agent.graph import AgenticRAGRunner
from src.agent.nodes import AgentDependencies
from src.config import get_settings
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.qdrant_store import QdrantHybridStore
from src.llm.factory import create_llm_client
from src.observability.logging import configure_logging
from src.retrieval.hybrid_retriever import HybridRetriever


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


async def run_evaluation(
    dataset_path: Path,
    docs_dir: Path | None,
    output_path: Path | None,
    max_samples: int | None,
    use_deepeval: bool,
) -> int:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=False)

    dataset = load_jsonl(dataset_path)
    if max_samples:
        dataset = dataset[:max_samples]

    store = QdrantHybridStore.from_settings(settings)
    if docs_dir and docs_dir.exists():
        DocumentIngestionService(store=store, settings=settings).ingest_directory(docs_dir)

    retriever = HybridRetriever(store=store, settings=settings)
    llm = create_llm_client(settings)
    runner = AgenticRAGRunner(AgentDependencies(retriever=retriever, llm=llm, settings=settings))

    results = []
    citation_inputs = []
    refusal_inputs = []
    budget_inputs = []

    try:
        for row in dataset:
            state = await runner.run(row["query"])
            report = state.get("verification_report")
            cost_acc = state.get("cost_accumulator")
            refused = bool(state.get("refused", False))
            should_refuse = bool(row.get("should_refuse", False))

            citation_inputs.append(
                {
                    "claims": [c.model_dump() for c in (report.claims if report else [])],
                    "expected_refuse": should_refuse,
                    "actual_refuse": refused,
                }
            )
            refusal_inputs.append(
                {"expected_refuse": should_refuse, "actual_refuse": refused}
            )
            budget_inputs.append(
                {
                    "latency_ms": float(state.get("total_latency_ms", 0.0)),
                    "total_tokens": cost_acc.total_tokens if cost_acc else 0,
                    "estimated_cost_usd": cost_acc.estimated_cost_usd if cost_acc else 0.0,
                }
            )
            results.append(
                {
                    "id": row["id"],
                    "query": row["query"],
                    "category": row.get("category"),
                    "should_refuse": should_refuse,
                    "actual_refuse": refused,
                    "route": state.get("route"),
                    "rewrite_count": state.get("rewrite_count", 0),
                    "citation_accuracy": report.accuracy if report else 0.0,
                    "total_tokens": cost_acc.total_tokens if cost_acc else 0,
                    "latency_ms": state.get("total_latency_ms", 0.0),
                    "answer": state.get("final_answer", ""),
                    "contexts": [c.text for c in state.get("retrieved_chunks", [])],
                    "expected_answer": row.get("expected_answer", ""),
                }
            )
    finally:
        await llm.aclose()

    citation_summary = evaluate_citation_dataset(citation_inputs)
    refusal_summary = evaluate_refusal(refusal_inputs)
    budget_summary = evaluate_budget(
        budget_inputs,
        max_avg_latency_ms=settings.eval_max_avg_latency_ms,
        max_p95_latency_ms=settings.eval_max_p95_latency_ms,
        max_tokens_per_query=settings.eval_max_tokens_per_query,
    )

    deepeval_summary = None
    if use_deepeval:
        from evals.test_rag_pipeline import run_deepeval_suite

        deepeval_summary = run_deepeval_suite(results)

    passed = (
        citation_summary["macro_accuracy"] >= settings.eval_min_citation_accuracy
        and refusal_summary["f1"] >= settings.eval_min_refusal_f1
        and budget_summary["passed"]
    )
    payload = {
        "dataset": str(dataset_path),
        "samples": len(results),
        "passed": passed,
        "citation": citation_summary,
        "refusal": refusal_summary,
        "budget": budget_summary,
        "deepeval": deepeval_summary,
        "items": results,
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "dataset": payload["dataset"],
                "samples": payload["samples"],
                "passed": payload["passed"],
                "citation": payload["citation"],
                "refusal": payload["refusal"],
                "budget": payload["budget"],
            },
            indent=2,
        )
    )
    return 0 if passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agentic RAG evaluation suite.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/smoke_v1.jsonl"),
    )
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/results/latest_eval.json"),
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--deepeval", action="store_true")
    args = parser.parse_args()
    sys.exit(
        asyncio.run(
            run_evaluation(
                args.dataset,
                args.docs_dir,
                args.output,
                args.max_samples,
                args.deepeval,
            )
        )
    )


if __name__ == "__main__":
    main()
