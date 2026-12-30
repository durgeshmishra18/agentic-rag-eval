"""Grounded answer generator enforcing claim-level chunk_id and verbatim exact_quote citations."""

from __future__ import annotations

from collections.abc import Sequence

from src.agent.state import DraftAnswer
from src.llm.base import BaseLLMClient, LLMMessage, LLMResponse
from src.retrieval.models import RetrievedChunk

GENERATION_SYSTEM_PROMPT = """You are a precise, strictly grounded technical documentation assistant.
Answer the user's question using ONLY the provided context chunks.

CRITICAL CITATION RULES:
1. Every factual statement in your answer MUST appear in the `claims` list.
2. Each claim MUST include:
   - `statement`: a clear, atomic factual statement.
   - `chunk_id`: the EXACT chunk_id from the context below containing the evidence.
   - `exact_quote`: a VERBATIM substring copied character-for-character from that chunk that directly supports the statement. Do NOT paraphrase inside `exact_quote`.
3. Do NOT fabricate facts, numbers, defaults, API names, or chunk IDs.
4. If the provided context does not contain enough evidence to answer the question, set `insufficient_evidence` to true and leave `claims` empty.
5. Keep the `answer` concise, technical, and directly tied to the verified claims."""


def format_context_chunks(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit IDs and metadata for citation generation."""
    blocks = []
    for chunk in chunks:
        page_label = f" | page={chunk.page_number}" if chunk.page_number is not None else ""
        blocks.append(
            f"### CHUNK chunk_id={chunk.chunk_id} | source={chunk.source} "
            f"| section={chunk.section}{page_label}\n{chunk.text}"
        )
    return "\n\n".join(blocks)


async def generate_grounded_answer(
    query: str,
    chunks: Sequence[RetrievedChunk],
    llm: BaseLLMClient,
) -> LLMResponse[DraftAnswer]:
    """Generate a structured DraftAnswer with atomic claims and verbatim quotes."""
    if not chunks:
        return LLMResponse(
            content="{}",
            provider="system",
            model="deterministic",
            parsed=DraftAnswer(
                answer="",
                claims=[],
                insufficient_evidence=True,
                confidence=0.0,
            ),
        )

    context = format_context_chunks(chunks)
    return await llm.generate_structured(
        messages=[
            LLMMessage(role="system", content=GENERATION_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"Question: {query}\n\n"
                    f"Context chunks:\n{context}\n\n"
                    "Respond with a DraftAnswer JSON object."
                ),
            ),
        ],
        schema=DraftAnswer,
        temperature=0.0,
    )
