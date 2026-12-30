"""Corrective RAG query rewriter for improving low-relevance retrievals."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from src.retrieval.models import RetrievedChunk

REWRITE_SYSTEM_PROMPT = """You are a search query optimizer for a hybrid dense + BM25 technical documentation retriever.
The previous search query failed to retrieve sufficiently relevant chunks.
Rewrite the query to maximize recall and precision by:
- Expanding abbreviations or acronyms with likely technical terms.
- Replacing vague words with concrete technical terminology, config names, or API identifiers.
- Removing conversational filler.
- Preserving the exact original intent — never invent unrelated topics."""


class RewriteDecision(BaseModel):
    """Structured query rewrite output."""

    rewritten_query: str = Field(..., min_length=3)
    keywords: list[str] = Field(default_factory=list)
    reasoning: str = Field(...)


async def rewrite_query(
    original_query: str,
    current_query: str,
    feedback: str,
    previous_chunks: Sequence[RetrievedChunk],
    previous_rewrites: Sequence[str],
    llm: BaseLLMClient,
) -> LLMResponse[RewriteDecision]:
    """Rewrite a poorly performing query for the next Corrective RAG retrieval attempt."""
    sample_sections = ", ".join(
        sorted({c.section for c in previous_chunks if c.section})[:6]
    )
    user_prompt = (
        f"Original user query: {original_query}\n"
        f"Last query tried: {current_query}\n"
        f"Prior rewrites: {list(previous_rewrites)}\n"
        f"Grader feedback: {feedback}\n"
        f"Sections retrieved previously (insufficient): {sample_sections or 'none'}\n\n"
        "Produce a significantly better search query that avoids repeating prior queries."
    )
    return await llm.generate_structured(
        messages=[
            LLMMessage(role="system", content=REWRITE_SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_prompt),
        ],
        schema=RewriteDecision,
        temperature=0.0,
    )
