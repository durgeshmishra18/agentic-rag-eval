"""CLI wrapper for running the retrieval ablation benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from evals.benchmark_ablation import run_ablation_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG retrieval ablation benchmark.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/datasets/smoke_v1.jsonl"),
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=Path("data/documents"),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/results/ablation_report.json"),
    )
    parser.add_argument(
        "--skip-reranker",
        action="store_true",
        help="Skip the Hybrid + Cross-Encoder Rerank arm.",
    )
    parser.add_argument(
        "--qdrant-mode",
        choices=["http", "memory", "path"],
        default="memory",
    )
    args = parser.parse_args()
    run_ablation_benchmark(
        dataset_path=args.dataset,
        docs_dir=args.docs_dir,
        top_k=args.top_k,
        output_path=args.output,
        include_reranker=not args.skip_reranker,
        qdrant_mode=args.qdrant_mode,
    )


if __name__ == "__main__":
    main()
