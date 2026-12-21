"""Hybrid retriever combining dense Vector Search and BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Literal, Protocol, Sequence

import numpy as np

from rag.bm25 import BM25Index
from rag.models import Chunk, SearchResult
from rag.vector_store import NumPyVectorStore

RetrievalMode = Literal["vector", "bm25", "hybrid"]
VALID_MODES: frozenset[str] = frozenset({"vector", "bm25", "hybrid"})


class TextEmbedder(Protocol):
    """Minimal protocol satisfied by OllamaEmbeddingClient or synthetic test embedders."""

    def embed_text(self, text: str) -> np.ndarray: ...


class HybridRetriever:
    """Unified retriever supporting 'vector', 'bm25', and 'hybrid' (RRF) modes.

    Reciprocal Rank Fusion formula:
        RRF(d) = sum(1 / (rrf_k + rank_m(d)))  for each retrieval method m
    """

    def __init__(
        self,
        vector_store: NumPyVectorStore,
        bm25_index: BM25Index,
        embedder: TextEmbedder,
        rrf_k: int = 60,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.rrf_k = rrf_k

    def sync_bm25_from_vector_store(self) -> None:
        """Rebuild the BM25 index to match all chunks currently in the vector store."""
        self.bm25_index.rebuild(self.vector_store.chunks)

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[SearchResult]:
        """Retrieve Top-k chunks using 'vector', 'bm25', or 'hybrid' (RRF)."""
        if mode not in VALID_MODES:
            raise ValueError(
                f"Invalid retrieval mode '{mode}'. Choose from: {sorted(VALID_MODES)}."
            )
        if top_k <= 0 or not query.strip():
            return []

        if mode == "vector":
            query_vec = self.embedder.embed_text(query)
            return self.vector_store.search(query_vec, top_k=top_k)

        if mode == "bm25":
            return self.bm25_index.search(query, top_k=top_k)

        # Hybrid mode: gather deeper candidate pools from both retrievers, then fuse via RRF
        pool_size = candidate_k or max(top_k * 4, 20)
        query_vec = self.embedder.embed_text(query)
        vector_hits = self.vector_store.search(query_vec, top_k=pool_size)
        bm25_hits = self.bm25_index.search(query, top_k=pool_size)

        return self.fuse_rrf(vector_hits, bm25_hits, top_k=top_k)

    def fuse_rrf(
        self,
        vector_hits: Sequence[SearchResult],
        bm25_hits: Sequence[SearchResult],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Merge ranked vector and BM25 results using Reciprocal Rank Fusion."""
        merged: dict[str, dict] = {}

        for hit in vector_hits:
            cid = hit.chunk.chunk_id
            rank = hit.vector_rank
            entry = merged.setdefault(
                cid,
                {
                    "chunk": hit.chunk,
                    "vector_score": None,
                    "vector_rank": None,
                    "bm25_score": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                },
            )
            entry["vector_score"] = hit.vector_score
            entry["vector_rank"] = rank
            if rank is not None:
                entry["rrf_score"] += 1.0 / (self.rrf_k + rank)

        for hit in bm25_hits:
            cid = hit.chunk.chunk_id
            rank = hit.bm25_rank
            entry = merged.setdefault(
                cid,
                {
                    "chunk": hit.chunk,
                    "vector_score": None,
                    "vector_rank": None,
                    "bm25_score": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                },
            )
            entry["bm25_score"] = hit.bm25_score
            entry["bm25_rank"] = rank
            if rank is not None:
                entry["rrf_score"] += 1.0 / (self.rrf_k + rank)

        ranked_entries = sorted(
            merged.values(),
            key=lambda e: (
                -e["rrf_score"],
                -(e["vector_score"] if e["vector_score"] is not None else -1e9),
                -(e["bm25_score"] if e["bm25_score"] is not None else -1e9),
                e["chunk"].chunk_index,
            ),
        )

        results: list[SearchResult] = []
        for entry in ranked_entries[:top_k]:
            rrf = float(entry["rrf_score"])
            results.append(
                SearchResult(
                    chunk=entry["chunk"],
                    score=rrf,
                    vector_score=entry["vector_score"],
                    vector_rank=entry["vector_rank"],
                    bm25_score=entry["bm25_score"],
                    bm25_rank=entry["bm25_rank"],
                    rrf_score=rrf,
                )
            )
        return results
