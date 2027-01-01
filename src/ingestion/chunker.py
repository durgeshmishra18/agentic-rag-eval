"""Token-aware, heading-preserving recursive chunker with deterministic chunk IDs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from src.ingestion.parser import ParsedDocument

try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - fallback when offline
    _ENCODER = None

_WORD_RE = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    """Count tokens using cl100k_base when available, falling back to word estimate."""
    if not text:
        return 0
    if _ENCODER is not None:
        return len(_ENCODER.encode(text))
    return max(1, int(len(_WORD_RE.findall(text)) * 1.3))


@dataclass(slots=True)
class DocumentChunk:
    """Indexed text chunk with full provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    file_type: str
    section: str
    page_number: int | None
    chunk_index: int
    token_count: int
    text: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        """Serialize chunk metadata and text into a Qdrant point payload."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "file_type": self.file_type,
            "section": self.section,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
            "text": self.text,
            "content_hash": self.content_hash,
            "tags": self.metadata.get("tags", []),
            "owner_id": self.metadata.get("owner_id"),
            "collection_id": self.metadata.get("collection_id"),
            "metadata": self.metadata,
        }


def _split_paragraphs_preserving_blocks(text: str) -> list[str]:
    """Split text into paragraph units without splitting fenced code blocks."""
    lines = text.splitlines()
    units: list[str] = []
    current: list[str] = []
    in_fence = False

    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            current.append(line)
            continue

        if not in_fence and not line.strip():
            if current:
                units.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)

    if current:
        units.append("\n".join(current).strip())

    return [u for u in units if u]


def _split_long_unit(unit: str, chunk_size_tokens: int) -> list[str]:
    """Fallback splitter for an oversized paragraph or code block."""
    sentences = re.split(r"(?<=[.!?])\s+", unit)
    if len(sentences) > 1:
        parts: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for sent in sentences:
            s_tok = count_tokens(sent)
            if buf and buf_tokens + s_tok > chunk_size_tokens:
                parts.append(" ".join(buf).strip())
                buf = [sent]
                buf_tokens = s_tok
            else:
                buf.append(sent)
                buf_tokens += s_tok
        if buf:
            parts.append(" ".join(buf).strip())
        if all(count_tokens(p) <= chunk_size_tokens * 1.25 for p in parts):
            return parts

    # Hard word-window split for huge unbroken blocks
    words = unit.split()
    max_words = max(20, int(chunk_size_tokens / 1.3))
    return [
        " ".join(words[i : i + max_words]).strip()
        for i in range(0, len(words), max_words)
        if words[i : i + max_words]
    ]


def _tail_overlap(units: list[str], overlap_tokens: int) -> list[str]:
    """Return trailing units fitting within the target overlap token budget."""
    if overlap_tokens <= 0 or not units:
        return []
    kept: list[str] = []
    running = 0
    for unit in reversed(units):
        tok = count_tokens(unit)
        if running + tok > overlap_tokens and kept:
            break
        kept.append(unit)
        running += tok
        if running >= overlap_tokens:
            break
    kept.reverse()
    return kept


def make_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    """Create a deterministic chunk ID stable across identical re-ingestions."""
    digest = hashlib.sha256(f"{doc_id}:{chunk_index}:{text[:200]}".encode()).hexdigest()[:12]
    return f"{doc_id}_c{chunk_index:04d}_{digest}"


def chunk_document(
    document: ParsedDocument,
    *,
    chunk_size_tokens: int = 450,
    chunk_overlap_tokens: int = 80,
    min_chunk_chars: int = 40,
) -> list[DocumentChunk]:
    """Chunk a ParsedDocument into overlapping, section-aware DocumentChunk records."""
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be strictly less than chunk_size_tokens")

    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for sec in document.sections:
        raw_units = _split_paragraphs_preserving_blocks(sec.text)
        units: list[str] = []
        for u in raw_units:
            if count_tokens(u) > chunk_size_tokens:
                units.extend(_split_long_unit(u, chunk_size_tokens))
            else:
                units.append(u)

        current_units: list[str] = []
        current_tokens = 0

        def _emit(unit_list: list[str], section_name: str, page_num: int | None) -> None:
            nonlocal chunk_idx
            text = "\n\n".join(unit_list).strip()
            if len(text) < min_chunk_chars:
                return
            cid = make_chunk_id(document.doc_id, chunk_idx, text)
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    doc_id=document.doc_id,
                    source=document.source,
                    title=document.title,
                    file_type=document.file_type,
                    section=section_name,
                    page_number=page_num,
                    chunk_index=chunk_idx,
                    token_count=count_tokens(text),
                    text=text,
                    content_hash=document.content_hash,
                    metadata=dict(document.metadata),
                )
            )
            chunk_idx += 1

        for unit in units:
            unit_tok = count_tokens(unit)
            if current_units and current_tokens + unit_tok > chunk_size_tokens:
                _emit(current_units, sec.section, sec.page_number)
                overlap_units = _tail_overlap(current_units, chunk_overlap_tokens)
                current_units = [*overlap_units, unit]
                current_tokens = sum(count_tokens(u) for u in current_units)
            else:
                current_units.append(unit)
                current_tokens += unit_tok

        if current_units:
            _emit(current_units, sec.section, sec.page_number)

    return chunks
