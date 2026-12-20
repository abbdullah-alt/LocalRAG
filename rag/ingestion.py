"""Document loaders for PDF, Markdown, and plain-text files."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from pypdf import PdfReader

from rag.models import Document, DocumentPage

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt"}


def clean_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph breaks."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars (keep newline & tab)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse horizontal whitespace on each line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to a standard paragraph break
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _make_doc_id(filename: str, content: bytes) -> str:
    digest = hashlib.sha256(content).hexdigest()[:12]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(filename).stem).strip("_").lower()
    stem = stem[:32] or "doc"
    return f"{stem}_{digest}"


def _extract_pdf_pages(data: bytes) -> list[DocumentPage]:
    reader = PdfReader(io.BytesIO(data))
    pages: list[DocumentPage] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_text(raw_text)
        if cleaned:
            pages.append(DocumentPage(page_number=page_idx, text=cleaned))
    return pages


def _extract_text_pages(data: bytes) -> list[DocumentPage]:
    raw_text = data.decode("utf-8", errors="replace")
    cleaned = clean_text(raw_text)
    if not cleaned:
        return []
    return [DocumentPage(page_number=1, text=cleaned)]


def load_document_bytes(
    filename: str,
    data: bytes,
    source_path: str = "",
    doc_id: str | None = None,
) -> Document:
    """Parse raw file bytes into a cleaned Document with page-level provenance."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{ext or '<none>'}' for '{filename}'. "
            f"Supported formats: {supported}"
        )

    if ext == ".pdf":
        pages = _extract_pdf_pages(data)
    else:
        pages = _extract_text_pages(data)

    return Document(
        doc_id=doc_id or _make_doc_id(filename, data),
        filename=Path(filename).name,
        pages=pages,
        source_path=source_path,
    )


def load_document(path: str | Path, doc_id: str | None = None) -> Document:
    """Load a .pdf, .md, or .txt file from disk into a Document."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Expected a file path, got directory: {file_path}")

    data = file_path.read_bytes()
    return load_document_bytes(
        filename=file_path.name,
        data=data,
        source_path=str(file_path.resolve()),
        doc_id=doc_id,
    )
