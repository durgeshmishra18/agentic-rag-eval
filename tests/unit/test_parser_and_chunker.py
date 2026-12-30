"""Unit tests for PDF/Markdown parsing and token-aware chunking."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.chunker import chunk_document, count_tokens
from src.ingestion.parser import parse_document_bytes, parse_document_file, parse_markdown_bytes


def test_parse_markdown_preserves_frontmatter_headings_and_code_fences() -> None:
    md = (
        b"---\n"
        b"title: Vector Guide\n"
        b"category: retrieval\n"
        b"---\n\n"
        b"# Vector Guide\n\n"
        b"Intro paragraph explaining hybrid search.\n\n"
        b"## Prefetch Settings\n\n"
        b"```python\n"
        b"# Not a heading inside code fence\n"
        b"prefetch_limit = 25\n"
        b"```\n\n"
        b"RRF combines dense and sparse ranks.\n"
    )

    doc = parse_markdown_bytes(md, "docs/vector_guide.md")
    assert doc.file_type == "markdown"
    assert doc.title == "Vector Guide"
    assert doc.metadata["category"] == "retrieval"
    assert doc.doc_id.startswith("doc_")
    sections = [s.section for s in doc.sections]
    assert "Vector Guide > Prefetch Settings" in sections
    assert not any("Not a heading" in s for s in sections)


def test_parse_real_pdf_fixture() -> None:
    pdf_path = Path("data/documents/deployment_and_eval_guide.pdf")
    doc = parse_document_file(pdf_path, base_dir=pdf_path.parent)
    assert doc.file_type == "pdf"
    assert len(doc.sections) == 3
    assert doc.sections[0].page_number == 1
    assert "qdrant/qdrant:v1.13.4" in doc.full_text
    assert "CHUNK_SIZE_TOKENS=450" in doc.full_text


def test_chunk_document_deterministic_ids_and_overlap() -> None:
    para = " ".join(f"token{i}" for i in range(120))
    md = f"# Spec\n\n## Details\n\n{para}\n\n{para}\n\n{para}\n".encode()
    doc = parse_markdown_bytes(md, "spec.md")

    chunks_a = chunk_document(doc, chunk_size_tokens=160, chunk_overlap_tokens=30, min_chunk_chars=20)
    chunks_b = chunk_document(doc, chunk_size_tokens=160, chunk_overlap_tokens=30, min_chunk_chars=20)

    assert len(chunks_a) >= 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert all(c.section == "Spec > Details" for c in chunks_a)
    assert all(c.token_count == count_tokens(c.text) for c in chunks_a)


def test_chunk_document_rejects_invalid_overlap() -> None:
    doc = parse_markdown_bytes(b"# Title\n\nEnough text to test overlap checks properly.", "t.md")
    with pytest.raises(ValueError, match="strictly less"):
        chunk_document(doc, chunk_size_tokens=100, chunk_overlap_tokens=100)


def test_parse_document_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError, match="Unsupported file extension"):
        parse_document_bytes(b"hello", "malware.exe")
