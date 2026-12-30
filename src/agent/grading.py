"""Retrieval relevance grading for Corrective RAG (CRAG)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from src.retrieval.models import RetrievedChunk

GRADING_SYSTEM_PROMPT = """You are a strict relevance grader for a Corrective RAG system.
Given a user question and retrieved documentation chunks, judge whether the chunks contain sufficient, accurate factual evidence to answer the question directly without guessing.

Rules:
- List only chunk_id values that directly contain facts relevant to answering the question.
- Assign relevance_score in [0.0, 1.0]:
  - 0.8-1.0: Directly and completely answers the question.
  - 0.5-0.79: Partially answers or supports most key aspects.
  - 0.0-0.49: Off-topic, missing key facts, or too generic to answer faithfully.
- Set is_sufficient=true ONLY if a faithful, cited answer can be written from these chunks alone.
- Do not assume facts that are not explicitly written in the chunks."""


class GradingDecision(BaseModel):
    """Structured relevance grading output."""

    relevant_chunk_ids: list[str] = Field(default_factory=list)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    is_sufficient: bool = Field(...)
    reasoning: str = Field(...)


def _format_chunks_for_grading(chunks: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for chunk in chunks:
        snippet = chunk.text[:1200]
        blocks.append(
            f"[chunk_id={chunk.chunk_id} | source={chunk.source} | section={chunk.section}]\n"
            f"{snippet}"
        )
    return "\n\n---\n\n".join(blocks)


async def grade_retrieved_chunks(
    query: str,
    chunks: Sequence[RetrievedChunk],
    llm: BaseLLMClient,
    *,
    relevance_threshold: float = 0.45,
) -> LLMResponse[GradingDecision]:
    """Grade whether retrieved chunks sufficiently answer the query."""
    if not chunks:
        return LLMResponse(
            content="{}",
            provider="system",
            model="deterministic",
            parsed=GradingDecision(
                relevant_chunk_ids=[],
                relevance_score=0.0,
                is_sufficient=False,
                reasoning="No chunks were retrieved for this query.",
            ),
        )

    context = _format_chunks_for_grading(chunks)
    response = await llm.generate_structured(
        messages=[
            LLMMessage(role="system", content=GRADING_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=f"Question: {query}\n\nRetrieved chunks:\n{context}",
            ),
        ],
        schema=GradingDecision,
        temperature=0.0,
    )
    decision = response.parsed
    assert decision is not None

    valid_ids = {c.chunk_id for c in chunks}
    decision.relevant_chunk_ids = [cid for cid in decision.relevant_chunk_ids if cid in valid_ids]
    decision.is_sufficient = (
        decision.is_sufficient
        and decision.relevance_score >= relevance_threshold
        and len(decision.relevant_chunk_ids) > 0
    )
    response.parsed = decision
    return response
