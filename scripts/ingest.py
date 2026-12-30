"""CLI script to ingest PDF and Markdown documents into Qdrant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import get_settings
from src.ingestion.document_service import DocumentIngestionService
from src.ingestion.qdrant_store import QdrantHybridStore
from src.observability.logging import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest technical documents into Qdrant.")
    parser.add_argument(
        "path",
        type=Path,
        nargs="?",
        default=Path("data/documents"),
        help="File or directory containing .pdf/.md/.markdown files.",
    )
    parser.add_argument(
        "--tags",
        type=str,
        default="",
        help="Optional comma-separated tags attached to every ingested chunk.",
    )
    parser.add_argument(
        "--no-replace",
        action="store_true",
        help="Do not delete prior chunks with the same doc_id before upserting.",
    )
    parser.add_argument(
        "--qdrant-mode",
        choices=["http", "memory", "path"],
        default=None,
        help="Override QDRANT_MODE from environment.",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.qdrant_mode:
        settings = settings.model_copy(update={"qdrant_mode": args.qdrant_mode})

    configure_logging(level=settings.log_level, json_logs=settings.log_json)
    store = QdrantHybridStore.from_settings(settings)
    service = DocumentIngestionService(store=store, settings=settings)

    tags = [t.strip() for t in args.tags.split(",") if t.strip()] or None
    replace = not args.no_replace

    if args.path.is_file():
        results = [service.ingest_file(args.path, tags=tags, replace_existing=replace)]
    else:
        results = service.ingest_directory(args.path, tags=tags, replace_existing=replace)

    summary = {
        "documents_ingested": len(results),
        "total_chunks": sum(r.chunk_count for r in results),
        "items": [
            {
                "doc_id": r.doc_id,
                "source": r.source,
                "chunks": r.chunk_count,
                "replaced": r.replaced_existing,
                "latency_ms": r.latency_ms,
            }
            for r in results
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
