"""Unit tests for Phase 1: Document ingestion and RecursiveTextChunker."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.chunker import RecursiveTextChunker
from rag.ingestion import clean_text, load_document, load_document_bytes
from rag.models import Chunk, Document, DocumentPage


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a valid, multi-page PDF in pure Python for deterministic testing."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Font
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_obj_nums: list[int] = []
    # Placeholder for Pages object (index 1 -> obj 2)
    objects.append(b"")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for page_text in pages:
        content_obj_num = len(objects) + 1
        lines = [line for line in page_text.split("\n") if line.strip()]
        stream_cmds = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                stream_cmds.append(f"({escaped}) Tj")
            else:
                stream_cmds.append(f"T* ({escaped}) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("latin-1")
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )

        page_obj_num = len(objects) + 1
        page_obj_nums.append(page_obj_num)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_obj_num} 0 R >>"
            ).encode("ascii")
        )

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>".encode(
        "ascii"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, obj_body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(obj_body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def test_chunker_invalid_params() -> None:
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=100, chunk_overlap=-5)
    with pytest.raises(ValueError):
        RecursiveTextChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_overlap_continuity_and_size_bounds() -> None:
    sentences = [
        f"Sentence number {i} explains how local retrieval systems index focused knowledge."
        for i in range(1, 16)
    ]
    text = " ".join(sentences)
    chunker = RecursiveTextChunker(chunk_size=260, chunk_overlap=60)
    chunks = chunker.split_text(text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 260

    # Verify adjacent chunks share meaningful overlapping words
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_tail_words = prev_chunk.split()[-5:]
        assert any(word in next_chunk[:100] for word in prev_tail_words)


def test_chunker_handles_long_token_without_infinite_loop() -> None:
    long_token = "A" * 350
    chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.split_text(long_token)
    assert len(chunks) >= 4
    assert all(len(c) <= 100 for c in chunks)


def test_chunker_skips_empty_pages_and_preserves_metadata() -> None:
    doc = Document(
        doc_id="notes_001",
        filename="notes.pdf",
        pages=[
            DocumentPage(page_number=1, text="First page introduces vector embeddings. They encode meaning."),
            DocumentPage(page_number=2, text="   \n\n  "),
            DocumentPage(page_number=3, text="Third page covers BM25 keyword scoring and RRF fusion."),
        ],
    )
    chunker = RecursiveTextChunker(chunk_size=120, chunk_overlap=20)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].doc_id == "notes_001"
    assert chunks[0].filename == "notes.pdf"

    assert chunks[1].page_number == 3
    assert chunks[1].chunk_index == 1


def test_pdf_ingestion_multipage_and_blank_page(tmp_path: Path) -> None:
    pdf_bytes = build_minimal_pdf(
        [
            "Page one discusses Transformer self-attention.\nAttention weighs token relevance.",
            "",
            "Page three explains Reciprocal Rank Fusion.\nRRF combines vector and BM25 ranks.",
        ]
    )
    pdf_path = tmp_path / "attention_rag.pdf"
    pdf_path.write_bytes(pdf_bytes)

    doc = load_document(pdf_path)
    assert doc.filename == "attention_rag.pdf"
    assert doc.num_pages == 2  # Blank page 2 is cleanly skipped
    assert [p.page_number for p in doc.pages] == [1, 3]
    assert "self-attention" in doc.pages[0].text
    assert "Reciprocal Rank Fusion" in doc.pages[1].text


def test_markdown_txt_and_unsupported_extensions(tmp_path: Path) -> None:
    md_path = tmp_path / "guide.md"
    md_path.write_text("# LocalRAG\r\n\r\n\r\nBuilt   from scratch.", encoding="utf-8")
    md_doc = load_document(md_path)
    assert md_doc.num_pages == 1
    assert md_doc.pages[0].text == "# LocalRAG\n\nBuilt from scratch."

    txt_doc = load_document_bytes("notes.txt", b"Plain text\r\nwith lines.")
    assert txt_doc.pages[0].text == "Plain text\nwith lines."

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document_bytes("archive.zip", b"PK\x03\x04")


def test_chunk_serialization_roundtrip() -> None:
    chunk = Chunk(
        chunk_id="doc_c0000",
        doc_id="doc",
        filename="sample.pdf",
        page_number=2,
        chunk_index=0,
        text="Cosine similarity measures the angle between normalized vectors.",
        char_start=10,
        char_end=72,
    )
    restored = Chunk.from_dict(chunk.to_dict())
    assert restored == chunk


def test_clean_text_normalizes_whitespace() -> None:
    assert clean_text("Hello   world\r\n\r\n\r\n\r\nNext\t\tline") == "Hello world\n\nNext line"
