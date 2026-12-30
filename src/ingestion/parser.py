"""PDF and Markdown technical document parser preserving page and heading structure."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.observability.logging import get_logger

logger = get_logger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(slots=True)
class ParsedSection:
    """A logical section or page extracted from a document."""

    text: str
    section: str = "General"
    page_number: int | None = None
    heading_level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    """Normalized representation of a parsed technical document."""

    doc_id: str
    source: str
    title: str
    file_type: str
    content_hash: str
    sections: list[ParsedSection]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text.strip())


def compute_doc_id(source: str, content_bytes: bytes) -> str:
    """Generate a stable deterministic document ID from normalized source name."""
    normalized = source.strip().lower().replace("\\", "/")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


def compute_content_hash(content_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(content_bytes).hexdigest()


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value YAML-like frontmatter from Markdown text."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            meta[key.strip().lower()] = val.strip().strip('"').strip("'")
    return meta, text[match.end() :]


def parse_markdown_bytes(
    content_bytes: bytes,
    source: str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Parse Markdown bytes into heading-scoped sections without breaking code fences."""
    raw_text = content_bytes.decode("utf-8", errors="replace")
    frontmatter, body = _parse_frontmatter(raw_text)

    heading_stack: list[tuple[int, str]] = []
    sections: list[ParsedSection] = []
    buffer: list[str] = []
    in_code_fence = False
    current_section = "Introduction"
    current_level = 0
    doc_title = frontmatter.get("title") or Path(source).stem.replace("_", " ").replace("-", " ")

    def _flush() -> None:
        nonlocal buffer
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            sections.append(
                ParsedSection(
                    text=chunk_text,
                    section=current_section,
                    page_number=1,
                    heading_level=current_level,
                )
            )
        buffer = []

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                _flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level == 1 and "title" not in frontmatter:
                    doc_title = title
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_section = " > ".join(t for _, t in heading_stack)
                current_level = level
                buffer.append(line)
                continue

        buffer.append(line)

    _flush()

    metadata = {**frontmatter, **(extra_metadata or {})}
    return ParsedDocument(
        doc_id=compute_doc_id(source, content_bytes),
        source=source,
        title=doc_title,
        file_type="markdown",
        content_hash=compute_content_hash(content_bytes),
        sections=sections,
        metadata=metadata,
    )


def parse_pdf_bytes(
    content_bytes: bytes,
    source: str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Parse PDF bytes page-by-page using PyMuPDF (with pypdf fallback)."""
    sections: list[ParsedSection] = []
    pdf_meta: dict[str, Any] = {}
    doc_title = Path(source).stem.replace("_", " ").replace("-", " ")

    try:
        import pymupdf  # type: ignore[import-not-found]

        with pymupdf.open(stream=content_bytes, filetype="pdf") as pdf:
            raw_meta = pdf.metadata or {}
            if raw_meta.get("title"):
                doc_title = str(raw_meta["title"]).strip()
            for key in ("author", "subject", "keywords", "creator"):
                if raw_meta.get(key):
                    pdf_meta[key] = str(raw_meta[key]).strip()
            pdf_meta["page_count"] = len(pdf)

            for page_idx, page in enumerate(pdf, start=1):
                page_text = page.get_text("text").strip()
                if not page_text:
                    continue
                first_line = page_text.splitlines()[0].strip()
                section_name = (
                    first_line[:80] if 0 < len(first_line) <= 80 else f"Page {page_idx}"
                )
                sections.append(
                    ParsedSection(
                        text=page_text,
                        section=section_name,
                        page_number=page_idx,
                        heading_level=1,
                    )
                )
    except Exception as exc:
        logger.warning(
            "pymupdf_parse_failed_trying_pypdf",
            extra={"source": source, "error": str(exc)},
        )
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content_bytes))
        if reader.metadata and reader.metadata.title:
            doc_title = str(reader.metadata.title).strip()
        pdf_meta["page_count"] = len(reader.pages)
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if not page_text:
                continue
            sections.append(
                ParsedSection(
                    text=page_text,
                    section=f"Page {page_idx}",
                    page_number=page_idx,
                    heading_level=1,
                )
            )

    metadata = {**pdf_meta, **(extra_metadata or {})}
    return ParsedDocument(
        doc_id=compute_doc_id(source, content_bytes),
        source=source,
        title=doc_title,
        file_type="pdf",
        content_hash=compute_content_hash(content_bytes),
        sections=sections,
        metadata=metadata,
    )


def parse_document_bytes(
    content_bytes: bytes,
    filename: str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Dispatch document bytes to the appropriate parser based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return parse_pdf_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    if ext in {".md", ".markdown"}:
        return parse_markdown_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    raise ValueError(
        f"Unsupported file extension {ext!r} for {filename!r}. Supported: .pdf, .md, .markdown"
    )


def parse_document_file(
    path: Path,
    *,
    base_dir: Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Read and parse a PDF or Markdown file from disk."""
    content = path.read_bytes()
    source = str(path.relative_to(base_dir)) if base_dir else path.name
    return parse_document_bytes(content, source, extra_metadata=extra_metadata)
