"""Core data models for the LocalRAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class DocumentPage:
    """A single extracted page (or full text for non-paginated formats)."""

    page_number: int
    text: str


@dataclass(slots=True)
class Document:
    """An ingested source document prior to chunking."""

    doc_id: str
    filename: str
    pages: list[DocumentPage]
    source_path: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def num_pages(self) -> int:
        return len(self.pages)

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)


@dataclass(slots=True)
class Chunk:
    """A focused text segment with source provenance for citations."""

    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    char_start: int = 0
    char_end: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            filename=str(data["filename"]),
            page_number=int(data["page_number"]),
            chunk_index=int(data["chunk_index"]),
            text=str(data["text"]),
            char_start=int(data.get("char_start", 0)),
            char_end=int(data.get("char_end", len(data["text"]))),
        )


@dataclass(slots=True)
class SearchResult:
    """A retrieved chunk enriched with per-method scores and ranks for observability."""

    chunk: Chunk
    score: float
    vector_score: float | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    rrf_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": round(self.score, 6),
            "vector_score": (
                round(self.vector_score, 6) if self.vector_score is not None else None
            ),
            "vector_rank": self.vector_rank,
            "bm25_score": (
                round(self.bm25_score, 6) if self.bm25_score is not None else None
            ),
            "bm25_rank": self.bm25_rank,
            "rrf_score": (
                round(self.rrf_score, 6) if self.rrf_score is not None else None
            ),
        }


@dataclass(slots=True)
class RAGResponse:
    """Final grounded generation response with retrieved citation sources."""

    answer: str
    sources: list[SearchResult]
    mode: str = "hybrid"
    latency_ms: float = 0.0
