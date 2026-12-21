"""End-to-end RAGPipeline orchestrating ingestion, hybrid retrieval, and grounded streaming."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from rag.bm25 import BM25Index
from rag.chunker import RecursiveTextChunker
from rag.embeddings import OllamaEmbeddingClient
from rag.generator import OllamaGenerator
from rag.ingestion import load_document, load_document_bytes
from rag.models import Document, RAGResponse, SearchResult
from rag.prompt import REFUSAL_MESSAGE, build_chat_messages
from rag.retriever import HybridRetriever, RetrievalMode
from rag.vector_store import NumPyVectorStore


class RAGPipeline:
    """Cohesive local RAG engine combining ingestion, persistence, hybrid search, and generation."""

    def __init__(
        self,
        index_dir: str | Path = "data/index",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        rrf_k: int = 60,
        embedder: OllamaEmbeddingClient | None = None,
        generator: OllamaGenerator | None = None,
        auto_load: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.chunker = RecursiveTextChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.embedder = embedder or OllamaEmbeddingClient()
        self.generator = generator or OllamaGenerator()

        if auto_load and self.index_dir.exists():
            self.vector_store = NumPyVectorStore.load(self.index_dir)
        else:
            self.vector_store = NumPyVectorStore()

        self.bm25_index = BM25Index()
        if self.vector_store.size > 0:
            self.bm25_index.rebuild(self.vector_store.chunks)

        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            embedder=self.embedder,
            rrf_k=rrf_k,
        )

    def _index_document(self, document: Document) -> dict[str, Any]:
        chunks = self.chunker.chunk_document(document)
        if not chunks:
            return {
                "doc_id": document.doc_id,
                "filename": document.filename,
                "num_pages": document.num_pages,
                "num_chunks": 0,
            }

        # Replace existing document cleanly if re-uploaded
        self.vector_store.delete_document(document.doc_id)
        self.bm25_index.delete_document(document.doc_id)

        embeddings = self.embedder.embed_batch([c.text for c in chunks])
        self.vector_store.add_chunks(chunks, embeddings)
        self.bm25_index.add_chunks(chunks)
        self.vector_store.save(self.index_dir)

        return {
            "doc_id": document.doc_id,
            "filename": document.filename,
            "num_pages": document.num_pages,
            "num_chunks": len(chunks),
        }

    def ingest_file(self, path: str | Path) -> dict[str, Any]:
        """Load, chunk, embed, and persist a document from disk."""
        doc = load_document(path)
        return self._index_document(doc)

    def ingest_bytes(self, filename: str, data: bytes) -> dict[str, Any]:
        """Load, chunk, embed, and persist a document from raw bytes."""
        doc = load_document_bytes(filename=filename, data=data)
        return self._index_document(doc)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata for all indexed documents."""
        return self.vector_store.list_documents()

    def delete_document(self, doc_id: str) -> int:
        """Delete a document from both vector and BM25 indices and persist."""
        removed_vec = self.vector_store.delete_document(doc_id)
        self.bm25_index.delete_document(doc_id)
        if removed_vec > 0:
            self.vector_store.save(self.index_dir)
        return removed_vec

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
    ) -> tuple[list[SearchResult], float]:
        """Run retrieval and return ``(results, retrieval_latency_ms)``."""
        t0 = time.perf_counter()
        results = self.retriever.retrieve(query=query, mode=mode, top_k=top_k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return results, latency_ms

    async def stream_answer(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        max_context_chars: int = 6000,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield structured SSE-ready events: ``sources``, ``token``..., and ``done``."""
        t_start = time.perf_counter()
        results, retrieval_ms = self.search(query=query, mode=mode, top_k=top_k)

        if not results:
            yield {
                "type": "sources",
                "mode": mode,
                "retrieval_ms": round(retrieval_ms, 2),
                "sources": [],
            }
            yield {"type": "token", "content": REFUSAL_MESSAGE}
            total_ms = (time.perf_counter() - t_start) * 1000.0
            yield {
                "type": "done",
                "total_ms": round(total_ms, 2),
                "retrieval_ms": round(retrieval_ms, 2),
            }
            return

        messages, used_sources = build_chat_messages(
            query=query,
            results=results,
            max_context_chars=max_context_chars,
        )
        yield {
            "type": "sources",
            "mode": mode,
            "retrieval_ms": round(retrieval_ms, 2),
            "sources": [s.to_dict() for s in used_sources],
        }

        async for token in self.generator.stream_chat(messages):
            yield {"type": "token", "content": token}

        total_ms = (time.perf_counter() - t_start) * 1000.0
        yield {
            "type": "done",
            "total_ms": round(total_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
        }

    async def answer(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        max_context_chars: int = 6000,
    ) -> RAGResponse:
        """Run full retrieval + grounded generation and return a RAGResponse."""
        t_start = time.perf_counter()
        results, _ = self.search(query=query, mode=mode, top_k=top_k)
        if not results:
            return RAGResponse(
                answer=REFUSAL_MESSAGE,
                sources=[],
                mode=mode,
                latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        messages, used_sources = build_chat_messages(
            query=query,
            results=results,
            max_context_chars=max_context_chars,
        )
        answer_text = await self.generator.generate(messages)
        return RAGResponse(
            answer=answer_text,
            sources=used_sources,
            mode=mode,
            latency_ms=(time.perf_counter() - t_start) * 1000.0,
        )
