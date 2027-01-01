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


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    base = Path(filename.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(" ._")
    if not cleaned:
        raise ValueError("Uploaded filename is empty or invalid after sanitization.")
    return cleaned[:200]


def parse_txt_bytes(
    content_bytes: bytes,
    source: str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Parse plain-text UTF-8 bytes into paragraph-grouped logical sections."""
    raw_text = content_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
    doc_title = Path(source).stem.replace("_", " ").replace("-", " ")
    # Split on triple blank lines or explicit markdown-free dividers if long, else single section
    blocks = [b.strip() for b in re.split(r"\n{3,}", raw_text) if b.strip()]
    sections: list[ParsedSection] = []
    if len(blocks) <= 1:
        if raw_text.strip():
            sections.append(
                ParsedSection(
                    text=raw_text.strip(),
                    section="Document Body",
                    page_number=1,
                    heading_level=1,
                )
            )
    else:
        for idx, block in enumerate(blocks, start=1):
            first = block.splitlines()[0].strip()
            sec_title = first[:80] if 0 < len(first) <= 80 else f"Section {idx}"
            sections.append(
                ParsedSection(
                    text=block,
                    section=sec_title,
                    page_number=1,
                    heading_level=1,
                )
            )
    return ParsedDocument(
        doc_id=compute_doc_id(source, content_bytes),
        source=source,
        title=doc_title,
        file_type="txt",
        content_hash=compute_content_hash(content_bytes),
        sections=sections,
        metadata=dict(extra_metadata or {}),
    )


def parse_docx_bytes(
    content_bytes: bytes,
    source: str,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Parse Microsoft Word (.docx) bytes preserving heading hierarchy and table rows."""
    import io
    import zipfile

    if not zipfile.is_zipfile(io.BytesIO(content_bytes)):
        raise ValueError(f"File {source!r} is not a valid DOCX archive.")

    from docx import Document  # type: ignore[import-not-found]

    word_doc = Document(io.BytesIO(content_bytes))
    doc_title = (
        word_doc.core_properties.title.strip()
        if word_doc.core_properties and word_doc.core_properties.title
        else Path(source).stem.replace("_", " ").replace("-", " ")
    )

    sections: list[ParsedSection] = []
    buffer: list[str] = []
    current_section = "Introduction"
    current_level = 0

    def _flush() -> None:
        nonlocal buffer
        text = "\n\n".join(buffer).strip()
        if text:
            sections.append(
                ParsedSection(
                    text=text,
                    section=current_section,
                    page_number=1,
                    heading_level=current_level,
                )
            )
        buffer = []

    for para in word_doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "") if para.style else ""
        if style_name.lower().startswith("heading"):
            _flush()
            digits = "".join(ch for ch in style_name if ch.isdigit())
            current_level = int(digits) if digits else 1
            current_section = text[:120]
            buffer.append(text)
        else:
            buffer.append(text)

    # Extract tables as pipe-separated rows for technical specs
    for table in word_doc.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            buffer.append("\n".join(rows_text))

    _flush()

    meta = dict(extra_metadata or {})
    if word_doc.core_properties and word_doc.core_properties.author:
        meta["author"] = word_doc.core_properties.author.strip()

    return ParsedDocument(
        doc_id=compute_doc_id(source, content_bytes),
        source=source,
        title=doc_title,
        file_type="docx",
        content_hash=compute_content_hash(content_bytes),
        sections=sections,
        metadata=meta,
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
        if not content_bytes.lstrip().startswith(b"%PDF-"):
            raise ValueError(f"File {filename!r} does not have a valid PDF header.")
        return parse_pdf_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    if ext in {".md", ".markdown"}:
        return parse_markdown_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    if ext == ".txt":
        return parse_txt_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    if ext == ".docx":
        return parse_docx_bytes(content_bytes, filename, extra_metadata=extra_metadata)
    raise ValueError(
        f"Unsupported file extension {ext!r} for {filename!r}. "
        "Supported: .pdf, .md, .markdown, .txt, .docx"
    )


def parse_document_file(
    path: Path,
    *,
    base_dir: Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> ParsedDocument:
    """Read and parse a supported document file from disk."""
    content = path.read_bytes()
    source = str(path.relative_to(base_dir)) if base_dir else path.name
    return parse_document_bytes(content, source, extra_metadata=extra_metadata)
