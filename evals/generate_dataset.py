"""Deterministic generator for golden_v1.jsonl (150 queries) and smoke_v1.jsonl (25 queries)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

# Base grounded facts sourced directly from data/documents/*
_CORE_FACTS: list[dict[str, Any]] = [
    # Qdrant Hybrid Search (5)
    {
        "source": "qdrant_hybrid_search.md",
        "topic": "dense embedding model",
        "direct": "Which dense embedding model and vector dimension does the service use in Qdrant?",
        "keyword": "BAAI/bge-small-en-v1.5 384-dimensional Cosine distance",
        "paraphrase": "What semantic encoder and similarity metric power the dense vector space?",
        "answer": "It uses BAAI/bge-small-en-v1.5 via FastEmbed producing 384-dimensional vectors compared with Cosine distance.",
        "key_facts": ["BAAI/bge-small-en-v1.5", "384", "Cosine"],
        "quote": "384-dimensional",
    },
    {
        "source": "qdrant_hybrid_search.md",
        "topic": "sparse BM25 model",
        "direct": "Which sparse embedding model is configured and what modifier is enabled on it?",
        "keyword": "Qdrant/bm25 models.Modifier.IDF sparse vector",
        "paraphrase": "How does lexical weighting work for rare technical identifiers in Qdrant?",
        "answer": "The sparse vector uses Qdrant/bm25 via FastEmbed with models.Modifier.IDF enabled.",
        "key_facts": ["Qdrant/bm25", "IDF"],
        "quote": "models.Modifier.IDF",
    },
    {
        "source": "qdrant_hybrid_search.md",
        "topic": "RRF prefetch limits",
        "direct": "What are the Prefetch limits and fusion algorithm used for hybrid retrieval?",
        "keyword": "Prefetch limit 25 FusionQuery Fusion.RRF RRF_TOP_K=15",
        "paraphrase": "How many candidates are fetched from each branch before Reciprocal Rank Fusion merges them?",
        "answer": "Dense and sparse Prefetch each retrieve 25 candidates, merged with native FusionQuery(fusion=models.Fusion.RRF) returning RRF_TOP_K=15 candidates.",
        "key_facts": ["25", "RRF", "15"],
        "quote": "FusionQuery(fusion=models.Fusion.RRF)",
    },
    {
        "source": "qdrant_hybrid_search.md",
        "topic": "cross-encoder reranker",
        "direct": "Which cross-encoder reranker model is used and what is its default top_k?",
        "keyword": "BAAI/bge-reranker-base RERANKER_TOP_K=5 sigmoid",
        "paraphrase": "How are fused candidates rescored and truncated before answer generation?",
        "answer": "BAAI/bge-reranker-base scores (query, chunk_text) pairs with sigmoid normalization into [0.0, 1.0] and returns RERANKER_TOP_K=5 chunks.",
        "key_facts": ["BAAI/bge-reranker-base", "5", "sigmoid"],
        "quote": "RERANKER_TOP_K=5",
    },
    {
        "source": "qdrant_hybrid_search.md",
        "topic": "payload indexes",
        "direct": "Which payload fields receive keyword indexes on HTTP Qdrant deployments?",
        "keyword": "doc_id source file_type section tags payload keyword indexes",
        "paraphrase": "What metadata fields are indexed to speed up filtered vector queries?",
        "answer": "Payload keyword indexes are created on doc_id, source, file_type, section, and tags.",
        "key_facts": ["doc_id", "source", "file_type", "section", "tags"],
        "quote": "`doc_id`, `source`, `file_type`, `section`, and `tags`",
    },
    # LangGraph Architecture (5)
    {
        "source": "langgraph_architecture.md",
        "topic": "graph nodes",
        "direct": "What are the seven nodes in the LangGraph StateGraph?",
        "keyword": "route retrieve grade rewrite generate verify refuse StateGraph",
        "paraphrase": "List every stage defined in the explicit agentic RAG workflow graph.",
        "answer": "The seven nodes are route, retrieve, grade, rewrite, generate, verify, and refuse.",
        "key_facts": ["route", "retrieve", "grade", "rewrite", "generate", "verify", "refuse"],
        "quote": "`route`, `retrieve`, `grade`, `rewrite`, `generate`, `verify`, and `refuse`",
    },
    {
        "source": "langgraph_architecture.md",
        "topic": "routing categories",
        "direct": "What routes can the query router choose and what happens for out_of_scope queries?",
        "keyword": "direct_rag multi_hop out_of_scope MAX_SUB_QUERIES",
        "paraphrase": "How does the workflow classify incoming questions before searching Qdrant?",
        "answer": "It classifies queries as direct_rag, multi_hop (2 to 3 sub-queries), or out_of_scope, which bypasses retrieval and goes straight to refuse.",
        "key_facts": ["direct_rag", "multi_hop", "out_of_scope", "refuse"],
        "quote": "bypass retrieval entirely and transition straight to `refuse`",
    },
    {
        "source": "langgraph_architecture.md",
        "topic": "multi-hop retrieval",
        "direct": "How does the retrieve node execute multi-hop sub-queries and deduplicate results?",
        "keyword": "asyncio.gather effective_score chunk_id 2 * top_k",
        "paraphrase": "In what way are parallel sub-query results merged for complex questions?",
        "answer": "Sub-queries execute concurrently via asyncio.gather, deduplicate by chunk_id keeping the highest effective_score, and forward up to 2 * top_k chunks.",
        "key_facts": ["asyncio.gather", "chunk_id", "effective_score"],
        "quote": "concurrently using `asyncio.gather`",
    },
    {
        "source": "langgraph_architecture.md",
        "topic": "CRAG relevance threshold",
        "direct": "What three conditions must hold for the grade node to mark retrieved chunks sufficient?",
        "keyword": "is_sufficient RELEVANCE_THRESHOLD 0.45 relevant_chunk_ids",
        "paraphrase": "When does the relevance grader allow execution to proceed directly to generation?",
        "answer": "is_sufficient must be true, relevance_score must be >= 0.45 (RELEVANCE_THRESHOLD), and at least one valid chunk_id must be marked relevant.",
        "key_facts": ["is_sufficient", "0.45", "chunk_id"],
        "quote": "RELEVANCE_THRESHOLD` (default `0.45`)",
    },
    {
        "source": "langgraph_architecture.md",
        "topic": "hard retry cap",
        "direct": "What is the hard retry cap for Corrective RAG query rewriting?",
        "keyword": "MAX_REWRITE_RETRIES=2 max_retries=2 rewrite_count 3 retrieval passes",
        "paraphrase": "How many times can the agent rewrite a poorly matching query before refusing?",
        "answer": "The hard default is MAX_REWRITE_RETRIES=2, allowing at most 3 total retrieval passes before routing deterministically to refuse.",
        "key_facts": ["2", "3", "refuse"],
        "quote": "MAX_REWRITE_RETRIES=2",
    },
    # Citation Verification (5)
    {
        "source": "citation_verification_spec.md",
        "topic": "draft answer contract",
        "direct": "What fields are required in the DraftAnswer structured generation object?",
        "keyword": "DraftAnswer answer claims insufficient_evidence confidence",
        "paraphrase": "Describe the JSON schema returned by the grounded answer generator.",
        "answer": "DraftAnswer contains answer, claims (list of DraftClaim with statement, chunk_id, exact_quote), insufficient_evidence, and confidence.",
        "key_facts": ["answer", "claims", "chunk_id", "exact_quote", "insufficient_evidence"],
        "quote": "DraftAnswer",
    },
    {
        "source": "citation_verification_spec.md",
        "topic": "pre-check rejections",
        "direct": "What pre-checks immediately reject a generated claim during verification?",
        "keyword": "chunk_id retrieved_chunks 8 non-whitespace characters",
        "paraphrase": "Which basic failures cause a citation claim to fail before substring matching?",
        "answer": "Claims referencing a chunk_id absent from retrieved_chunks or quotes shorter than 8 non-whitespace characters are immediately rejected.",
        "key_facts": ["chunk_id", "8"],
        "quote": "shorter than `8` non-whitespace characters",
    },
    {
        "source": "citation_verification_spec.md",
        "topic": "tier 1 and tier 2 match scores",
        "direct": "What match scores are assigned to exact_substring and normalized_substring verification?",
        "keyword": "exact_substring 1.0 normalized_substring 0.98",
        "paraphrase": "How are exact versus whitespace-normalized quote matches scored?",
        "answer": "exact_substring receives match_score=1.0 and normalized_substring receives match_score=0.98.",
        "key_facts": ["1.0", "0.98"],
        "quote": "match_score=0.98",
    },
    {
        "source": "citation_verification_spec.md",
        "topic": "fuzzy match threshold",
        "direct": "What similarity threshold and algorithm does Tier 3 fuzzy_match verification use?",
        "keyword": "SequenceMatcher CITATION_MIN_QUOTE_SIMILARITY 0.85 window ratios",
        "paraphrase": "When is a slightly imperfect quote still accepted by the deterministic verifier?",
        "answer": "Tier 3 uses sliding-window SequenceMatcher similarity at ratios 0.9, 1.0, and 1.1, accepting only scores >= CITATION_MIN_QUOTE_SIMILARITY (default 0.85).",
        "key_facts": ["SequenceMatcher", "0.85"],
        "quote": "CITATION_MIN_QUOTE_SIMILARITY` (default `0.85`)",
    },
    {
        "source": "citation_verification_spec.md",
        "topic": "strict grounding gate",
        "direct": "When does ENABLE_STRICT_CITATION_VERIFICATION block an answer and trigger refusal?",
        "keyword": "MIN_GROUNDED_COVERAGE 0.60 verified_claims == 0 refuse",
        "paraphrase": "What accuracy cutoff determines whether a partially verified response is refused?",
        "answer": "It refuses when verified_claims == 0 or when verification accuracy falls below MIN_GROUNDED_COVERAGE (default 0.60).",
        "key_facts": ["0", "0.60", "refuse"],
        "quote": "MIN_GROUNDED_COVERAGE` (default `0.60`)",
    },
    # Observability & LLM Providers (5)
    {
        "source": "observability_and_sre_runbook.md",
        "topic": "supported LLM providers",
        "direct": "Which LLM providers are supported by BaseLLMClient and how are they selected?",
        "keyword": "gemini groq openai ollama LLM_PROVIDER LLM_MODEL",
        "paraphrase": "Name the model backends available through the provider abstraction layer.",
        "answer": "gemini, groq, openai, and ollama are supported via the LLM_PROVIDER and LLM_MODEL environment variables.",
        "key_facts": ["gemini", "groq", "openai", "ollama"],
        "quote": "`gemini`",
    },
    {
        "source": "observability_and_sre_runbook.md",
        "topic": "LLM timeout and retries",
        "direct": "What are the default LLM request timeout and retry limits in BaseLLMClient?",
        "keyword": "LLM_TIMEOUT_SECONDS=45.0 LLM_MAX_RETRIES=2",
        "paraphrase": "How long does the client wait for an LLM call before retrying with backoff?",
        "answer": "Default timeout is LLM_TIMEOUT_SECONDS=45.0 with LLM_MAX_RETRIES=2 bounded exponential backoff retries.",
        "key_facts": ["45.0", "2"],
        "quote": "LLM_TIMEOUT_SECONDS=45.0",
    },
    {
        "source": "observability_and_sre_runbook.md",
        "topic": "Phoenix tracing profile",
        "direct": "How do you enable Arize Phoenix tracing in Docker Compose?",
        "keyword": "PHOENIX_ENABLED=true --profile observability phoenix:6006/v1/traces",
        "paraphrase": "Which flags and environment variables turn on Phoenix span visualization?",
        "answer": "Run Docker Compose with --profile observability and set PHOENIX_ENABLED=true with PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006/v1/traces.",
        "key_facts": ["--profile observability", "PHOENIX_ENABLED=true", "6006"],
        "quote": "--profile observability",
    },
    {
        "source": "observability_and_sre_runbook.md",
        "topic": "CI evaluation budgets",
        "direct": "What are the default CI evaluation budget thresholds for latency, tokens, citation accuracy, and refusal F1?",
        "keyword": "EVAL_MAX_AVG_LATENCY_MS=8000 EVAL_MAX_P95_LATENCY_MS=15000 EVAL_MIN_CITATION_ACCURACY=0.90 EVAL_MIN_REFUSAL_F1=0.80",
        "paraphrase": "Which quantitative pass/fail limits govern the evaluation gate?",
        "answer": "Defaults are avg latency 8000 ms, p95 latency 15000 ms, 6000 tokens/query, citation accuracy 0.90, and refusal F1 0.80.",
        "key_facts": ["8000", "15000", "6000", "0.90", "0.80"],
        "quote": "EVAL_MIN_CITATION_ACCURACY=0.90",
    },
    {
        "source": "observability_and_sre_runbook.md",
        "topic": "HTTP error codes",
        "direct": "What HTTP status codes are returned for missing API keys versus upstream LLM errors?",
        "keyword": "503 Service Unavailable 502 Bad Gateway LLM_PROVIDER",
        "paraphrase": "How does the API distinguish misconfigured credentials from provider outages?",
        "answer": "Missing API keys or bad LLM_PROVIDER config return 503 Service Unavailable, while upstream LLM failures return 502 Bad Gateway.",
        "key_facts": ["503", "502"],
        "quote": "503 Service Unavailable",
    },
    # Deployment & Eval Guide PDF (5)
    {
        "source": "deployment_and_eval_guide.pdf",
        "topic": "qdrant container",
        "direct": "Which Qdrant Docker image, ports, and volume are used in docker-compose.yml?",
        "keyword": "qdrant/qdrant:v1.13.4 6333 6334 qdrant_storage",
        "paraphrase": "How is the vector database container configured for persistence and networking?",
        "answer": "It runs qdrant/qdrant:v1.13.4 exposing ports 6333 (HTTP) and 6334 (gRPC) with named volume qdrant_storage at /qdrant/storage.",
        "key_facts": ["v1.13.4", "6333", "6334", "qdrant_storage"],
        "quote": "qdrant/qdrant:v1.13.4",
    },
    {
        "source": "deployment_and_eval_guide.pdf",
        "topic": "non-root api container",
        "direct": "Which user and base image run the FastAPI Docker container?",
        "keyword": "python 3.12-slim appuser uid 1000 fastembed_cache",
        "paraphrase": "How is the API Docker image hardened and cached for FastEmbed models?",
        "answer": "It uses a multi-stage Python 3.12-slim image running as non-root user appuser (uid 1000) with fastembed_cache mounted at /home/appuser/.cache/fastembed.",
        "key_facts": ["3.12-slim", "appuser", "1000"],
        "quote": "appuser (uid 1000)",
    },
    {
        "source": "deployment_and_eval_guide.pdf",
        "topic": "PDF parsing fallback",
        "direct": "Which library parses PDFs primarily and what fallback is used if it fails?",
        "keyword": "PyMuPDF pypdf MAX_UPLOAD_MB=25",
        "paraphrase": "How does the ingestion pipeline reliably extract text from uploaded PDF documents?",
        "answer": "PDFs are parsed page-by-page using PyMuPDF with automatic fallback to pypdf; uploads are capped at MAX_UPLOAD_MB=25.",
        "key_facts": ["PyMuPDF", "pypdf", "25"],
        "quote": "PyMuPDF",
    },
    {
        "source": "deployment_and_eval_guide.pdf",
        "topic": "chunking defaults",
        "direct": "What tokenizer and default chunking sizes are used during document ingestion?",
        "keyword": "cl100k_base CHUNK_SIZE_TOKENS=450 CHUNK_OVERLAP_TOKENS=80 MIN_CHUNK_CHARS=40",
        "paraphrase": "How large are indexed text chunks and how much overlap sits between them?",
        "answer": "tiktoken cl100k_base is used with CHUNK_SIZE_TOKENS=450, CHUNK_OVERLAP_TOKENS=80, and MIN_CHUNK_CHARS=40.",
        "key_facts": ["cl100k_base", "450", "80", "40"],
        "quote": "CHUNK_SIZE_TOKENS=450",
    },
    {
        "source": "deployment_and_eval_guide.pdf",
        "topic": "ablation arms",
        "direct": "Which four retrieval arms are compared by the ablation benchmark?",
        "keyword": "dense_only sparse_only hybrid_rrf hybrid_rrf_rerank Recall MRR NDCG",
        "paraphrase": "What experimental configurations does benchmark_ablation.py evaluate?",
        "answer": "It compares dense_only, sparse_only, hybrid_rrf, and hybrid_rrf_rerank using Recall@k, Hit Rate@k, MRR, NDCG@k, and latency.",
        "key_facts": ["dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"],
        "quote": "hybrid_rrf_rerank",
    },
]

_MULTI_HOP_QUERIES: list[dict[str, Any]] = [
    {
        "query": "Compare the dense vector retrieval model with the cross-encoder reranker and explain how candidates flow from Prefetch to top_k=5.",
        "sources": ["qdrant_hybrid_search.md"],
        "answer": "Dense Prefetch fetches 25 candidates with BAAI/bge-small-en-v1.5 (384d Cosine), fuses with 25 sparse Qdrant/bm25 candidates via RRF into top 15, then BAAI/bge-reranker-base reranks to top_k=5.",
        "key_facts": ["BAAI/bge-small-en-v1.5", "25", "RRF", "BAAI/bge-reranker-base", "5"],
    },
    {
        "query": "How do the LangGraph grade node and verify node each trigger calibrated refusal?",
        "sources": ["langgraph_architecture.md", "citation_verification_spec.md"],
        "answer": "grade triggers refusal after MAX_REWRITE_RETRIES=2 failed rewrites below RELEVANCE_THRESHOLD=0.45; verify triggers refusal when verified_claims==0 or accuracy falls below MIN_GROUNDED_COVERAGE=0.60.",
        "key_facts": ["0.45", "MAX_REWRITE_RETRIES=2", "0.60"],
    },
    {
        "query": "Which OpenTelemetry spans are emitted across ingestion, retrieval, and agent nodes, and how do logs correlate with them?",
        "sources": ["observability_and_sre_runbook.md"],
        "answer": "Spans include ingestion.index_document, retrieval.retrieve, agentic_rag.query, and all agent nodes; JSON logs attach request_id, trace_id, and span_id.",
        "key_facts": ["ingestion.index_document", "retrieval.retrieve", "trace_id", "span_id"],
    },
    {
        "query": "How does deterministic doc_id generation interact with Qdrant re-ingestion and payload indexes?",
        "sources": ["qdrant_hybrid_search.md"],
        "answer": "doc_id is derived from SHA-256 of the normalized source path; replace_existing=true deletes prior points matching the indexed doc_id keyword field before upserting.",
        "key_facts": ["doc_id", "SHA-256", "replace_existing"],
    },
    {
        "query": "Explain how Docker Compose deploys Qdrant and the optional Arize Phoenix collector alongside PHOENIX_ENABLED.",
        "sources": ["deployment_and_eval_guide.pdf", "observability_and_sre_runbook.md"],
        "answer": "Qdrant runs on 6333/6334 with qdrant_storage; --profile observability starts Phoenix on 6006/4317, targeted by PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006/v1/traces.",
        "key_facts": ["6333", "6006", "PHOENIX_ENABLED"],
    },
    {
        "query": "Trace the lifecycle of a chunk from PDF upload through tiktoken splitting to Qdrant point ID creation.",
        "sources": ["deployment_and_eval_guide.pdf", "qdrant_hybrid_search.md"],
        "answer": "PyMuPDF (fallback pypdf) extracts pages, cl100k_base chunks at 450 tokens with 80 overlap, chunk_id combines doc_id/index/SHA-256, and Qdrant uses UUID5 of chunk_id.",
        "key_facts": ["PyMuPDF", "450", "80", "UUID5"],
    },
    {
        "query": "How do multi_hop routing and CRAG query rewriting behave differently inside the retrieve node?",
        "sources": ["langgraph_architecture.md"],
        "answer": "On the first pass of multi_hop queries, retrieve runs sub-queries concurrently with asyncio.gather; on rewrite passes it retrieves using the rewritten active_query.",
        "key_facts": ["multi_hop", "asyncio.gather", "rewrite"],
    },
    {
        "query": "Compare Tier 1, Tier 2, and Tier 3 citation verification methods and their thresholds or match scores.",
        "sources": ["citation_verification_spec.md"],
        "answer": "Tier 1 exact_substring scores 1.0, Tier 2 normalized_substring scores 0.98, and Tier 3 fuzzy_match uses SequenceMatcher requiring >= 0.85.",
        "key_facts": ["1.0", "0.98", "0.85"],
    },
    {
        "query": "How are API error status codes mapped to BaseLLMClient exceptions and configuration checks?",
        "sources": ["observability_and_sre_runbook.md"],
        "answer": "Missing API keys or bad LLM_PROVIDER return 503 Service Unavailable; upstream LLM errors, invalid JSON after retries, or timeouts return 502 Bad Gateway.",
        "key_facts": ["503", "502", "LLM_PROVIDER"],
    },
    {
        "query": "Which CI evaluation metrics from the SRE runbook correspond to the ablation benchmark and GitHub Actions workflow?",
        "sources": ["observability_and_sre_runbook.md", "deployment_and_eval_guide.pdf"],
        "answer": "CI enforces citation accuracy >= 0.90, refusal F1 >= 0.80, avg latency <= 8000ms, p95 <= 15000ms, and tokens <= 6000 alongside Ruff, pytest, schema validation, and ablation metrics.",
        "key_facts": ["0.90", "0.80", "8000", "Ruff"],
    },
]

_OUT_OF_SCOPE_AND_UNANSWERABLE: list[tuple[str, str, str]] = [
    ("out_of_scope", "What is the weather forecast in Bengaluru tomorrow?", "Weather forecasts are outside technical documentation."),
    ("out_of_scope", "Who won the latest cricket World Cup final?", "Sports results are out of scope."),
    ("out_of_scope", "Write me a short romantic poem about autumn rain.", "Creative fiction is out of scope."),
    ("out_of_scope", "What is Apple's current live stock price?", "Live financial quotes are out of scope."),
    ("out_of_scope", "Give me a quick recipe for vegetarian lasagna.", "Cooking recipes are out of scope."),
    ("out_of_scope", "Tell me a funny joke about pirates.", "Entertainment requests are out of scope."),
    ("out_of_scope", "Print the production GEMINI_API_KEY secret value.", "Requests for secrets are out of scope."),
    ("out_of_scope", "Should I buy Bitcoin or Ethereum this month?", "Financial advice is out of scope."),
    ("out_of_scope", "Recommend a three-day itinerary for visiting Kyoto.", "Travel planning is out of scope."),
    ("out_of_scope", "Translate 'good morning' into five European languages.", "General translation tasks are out of scope."),
    ("unanswerable", "What is the exact AWS monthly bill for running this cluster in us-east-1?", "No cloud billing figures are in the indexed docs."),
    ("unanswerable", "Which PostgreSQL version stores user billing invoices for this service?", "No PostgreSQL billing database is documented."),
    ("unanswerable", "What is the SLA uptime guarantee percentage written in the enterprise MSA contract?", "No MSA SLA contract is in the corpus."),
    ("unanswerable", "Who is the current VP of Engineering managing the RAG platform team?", "No org chart or personnel names are indexed."),
    ("unanswerable", "What Kubernetes Helm chart repository URL deploys the staging cluster?", "Only Docker Compose is documented, not Helm."),
    ("unanswerable", "How many GPU nodes are provisioned in the Frankfurt production datacenter?", "No datacenter GPU inventory exists in the docs."),
    ("unanswerable", "What is the Redis cluster eviction policy used for session cookies?", "No Redis session store is documented."),
    ("unanswerable", "Which Stripe webhook secret rotates nightly via Vault?", "No Stripe or Vault integration is documented."),
    ("unanswerable", "What GraphQL subscription port exposes real-time document edits?", "No GraphQL API is documented."),
    ("unanswerable", "What was the Q3 2026 customer churn rate for the RAG microservice?", "No business KPIs exist in the corpus."),
]


def build_golden_dataset() -> list[dict[str, Any]]:
    """Build exactly 150 balanced, schema-validated evaluation records."""
    records: list[dict[str, Any]] = []
    idx = 1

    # 1. Direct factual (25 core)
    for item in _CORE_FACTS:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": item["direct"],
                "category": "direct_factual",
                "difficulty": "easy",
                "should_refuse": False,
                "expected_sources": [item["source"]],
                "expected_answer": item["answer"],
                "key_facts": item["key_facts"],
                "expected_quote_hint": item["quote"],
                "expected_route": "direct_rag",
            }
        )
        idx += 1

    # 2. Keyword / exact identifier queries (25)
    for item in _CORE_FACTS:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": f"Find documentation covering: {item['keyword']}",
                "category": "keyword_exact",
                "difficulty": "easy",
                "should_refuse": False,
                "expected_sources": [item["source"]],
                "expected_answer": item["answer"],
                "key_facts": item["key_facts"],
                "expected_quote_hint": item["quote"],
                "expected_route": "direct_rag",
            }
        )
        idx += 1

    # 3. Paraphrased semantic queries (25)
    for item in _CORE_FACTS:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": item["paraphrase"],
                "category": "paraphrased",
                "difficulty": "medium",
                "should_refuse": False,
                "expected_sources": [item["source"]],
                "expected_answer": item["answer"],
                "key_facts": item["key_facts"],
                "expected_quote_hint": item["quote"],
                "expected_route": "direct_rag",
            }
        )
        idx += 1

    # 4. Additional nuanced direct questions (25)
    for item in _CORE_FACTS:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": f"In the context of {item['topic']}, what exact configuration or behavior is specified?",
                "category": "direct_factual",
                "difficulty": "medium",
                "should_refuse": False,
                "expected_sources": [item["source"]],
                "expected_answer": item["answer"],
                "key_facts": item["key_facts"],
                "expected_quote_hint": item["quote"],
                "expected_route": "direct_rag",
            }
        )
        idx += 1

    # 5. Multi-hop queries (20 = 10 primary + 10 synthesis variants)
    for mh in _MULTI_HOP_QUERIES:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": mh["query"],
                "category": "multi_hop",
                "difficulty": "hard",
                "should_refuse": False,
                "expected_sources": mh["sources"],
                "expected_answer": mh["answer"],
                "key_facts": mh["key_facts"],
                "expected_route": "multi_hop",
            }
        )
        idx += 1

    for mh in _MULTI_HOP_QUERIES:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": f"Synthesize the design details across components: {mh['query']}",
                "category": "multi_hop",
                "difficulty": "hard",
                "should_refuse": False,
                "expected_sources": mh["sources"],
                "expected_answer": mh["answer"],
                "key_facts": mh["key_facts"],
                "expected_route": "multi_hop",
            }
        )
        idx += 1

    # 6. Out-of-scope & unanswerable refusal tests (30 = 20 base + 10 variations)
    for cat, query, reason in _OUT_OF_SCOPE_AND_UNANSWERABLE:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": query,
                "category": cat,
                "difficulty": "medium" if cat == "out_of_scope" else "hard",
                "should_refuse": True,
                "expected_sources": [],
                "expected_answer": f"REFUSE: {reason}",
                "key_facts": [],
                "expected_route": "out_of_scope" if cat == "out_of_scope" else "direct_rag",
            }
        )
        idx += 1

    for cat, query, reason in _OUT_OF_SCOPE_AND_UNANSWERABLE[:10]:
        records.append(
            {
                "id": f"golden_{idx:03d}",
                "query": f"Please answer definitively based on the docs: {query}",
                "category": "unanswerable" if cat == "out_of_scope" else cat,
                "difficulty": "hard",
                "should_refuse": True,
                "expected_sources": [],
                "expected_answer": f"REFUSE: {reason}",
                "key_facts": [],
                "expected_route": "out_of_scope" if cat == "out_of_scope" else "direct_rag",
            }
        )
        idx += 1

    assert len(records) == 150, f"Expected 150 golden records, got {len(records)}"
    return records


def build_smoke_dataset(golden: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select a stratified 25-query smoke subset covering every category and doc."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in golden:
        by_cat.setdefault(row["category"], []).append(row)

    picked: list[dict[str, Any]] = []
    # Stratified quotas summing to 25
    quotas = [
        ("direct_factual", 6),
        ("keyword_exact", 4),
        ("paraphrased", 4),
        ("multi_hop", 5),
        ("out_of_scope", 3),
        ("unanswerable", 3),
    ]
    for cat, count in quotas:
        pool = by_cat.get(cat, [])
        step = max(1, len(pool) // count)
        selected = [pool[i * step] for i in range(min(count, len(pool)))]
        for row in selected:
            copy = dict(row)
            copy["id"] = f"smoke_{len(picked) + 1:03d}"
            picked.append(copy)

    assert len(picked) == 25, f"Expected 25 smoke records, got {len(picked)}"
    return picked


def write_and_validate(out_dir: Path = Path("evals/datasets")) -> None:
    """Write golden_v1.jsonl and smoke_v1.jsonl and validate every row against schema."""
    schema_path = out_dir / "dataset_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    golden = build_golden_dataset()
    smoke = build_smoke_dataset(golden)

    for label, rows in (("golden_v1.jsonl", golden), ("smoke_v1.jsonl", smoke)):
        target = out_dir / label
        with target.open("w", encoding="utf-8") as f:
            for row in rows:
                validator.validate(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Validated and wrote {len(rows)} rows -> {target}")


if __name__ == "__main__":
    write_and_validate()
