"""Unit tests for Phase 3: BM25Index and HybridRetriever (Reciprocal Rank Fusion)."""

from __future__ import annotations

import numpy as np
import pytest

from rag.bm25 import BM25Index, tokenize
from rag.models import Chunk
from rag.retriever import HybridRetriever
from rag.vector_store import NumPyVectorStore


class _SyntheticEmbedder:
    """Deterministic embedder for testing vector + hybrid retrieval without Ollama."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_text(self, text: str) -> np.ndarray:
        return np.asarray(self._mapping[text], dtype=np.float32)


def _chunk(idx: int, text: str, doc_id: str = "doc1") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_c{idx:04d}",
        doc_id=doc_id,
        filename=f"{doc_id}.pdf",
        page_number=idx + 1,
        chunk_index=idx,
        text=text,
    )


def test_tokenize_preserves_codes_and_optional_stopwords() -> None:
    tokens = tokenize("Error ERR_4092 occurred in module k1=1.5!")
    assert "err_4092" in tokens
    assert "k1" in tokens
    assert "1" in tokens

    filtered = tokenize("The quick fox is in the box", remove_stopwords=True)
    assert filtered == ["quick", "fox", "box"]


def test_bm25_exact_identifier_and_length_normalization() -> None:
    chunks = [
        _chunk(0, "System status check returned ERR_4092 during vector index reload."),
        _chunk(1, "General overview of system status checks " + "filler " * 40 + "status."),
        _chunk(2, "Transformers compute self-attention weights over input tokens."),
    ]
    bm25 = BM25Index(k1=1.5, b=0.75)
    bm25.add_chunks(chunks)

    res = bm25.search("ERR_4092", top_k=3)
    assert len(res) == 1
    assert res[0].chunk.chunk_index == 0
    assert res[0].bm25_rank == 1
    assert (res[0].bm25_score or 0.0) > 0.0

    # Shorter focused doc beats bloated doc for shared term "status"
    status_res = bm25.search("status", top_k=2)
    assert status_res[0].chunk.chunk_index == 0


def test_bm25_delete_document() -> None:
    bm25 = BM25Index()
    bm25.add_chunks(
        [
            _chunk(0, "Alpha token only", doc_id="doc_a"),
            _chunk(1, "Beta token only", doc_id="doc_b"),
        ]
    )
    assert bm25.delete_document("doc_a") == 1
    assert bm25.size == 1
    assert bm25.search("alpha") == []
    assert len(bm25.search("beta")) == 1


def test_hybrid_rrf_math_and_consensus_promotion() -> None:
    # Chunk 0: #1 in vector, not in BM25
    # Chunk 1: #2 in vector, #1 in BM25 -> consensus winner in RRF!
    # Chunk 2: #3 in vector, #2 in BM25
    chunks = [
        _chunk(0, "Semantic meaning via geometric angles in space."),
        _chunk(1, "ERR_4092 cosine hybrid consensus for ERR_4092."),
        _chunk(2, "Exact error code ERR_4092 troubleshooting guide."),
    ]
    vectors = np.array(
        [
            [1.0, 0.0],    # rank 1 vector
            [0.8, 0.6],    # rank 2 vector
            [0.0, 1.0],    # rank 3 vector
        ],
        dtype=np.float32,
    )
    vs = NumPyVectorStore()
    vs.add_chunks(chunks, vectors)

    bm25 = BM25Index()
    bm25.add_chunks(chunks)

    embedder = _SyntheticEmbedder({"ERR_4092": [1.0, 0.0]})
    retriever = HybridRetriever(vs, bm25, embedder, rrf_k=60)

    hybrid_res = retriever.retrieve("ERR_4092", mode="hybrid", top_k=3)
    assert hybrid_res[0].chunk.chunk_index == 1  # Consensus chunk promoted to #1!
    assert hybrid_res[0].vector_rank == 2
    assert hybrid_res[0].bm25_rank in (1, 2)
    expected_rrf = 1.0 / (60 + hybrid_res[0].vector_rank) + 1.0 / (
        60 + (hybrid_res[0].bm25_rank or 0)
    )
    assert np.isclose(hybrid_res[0].rrf_score or 0.0, expected_rrf, atol=1e-6)


def test_hybrid_catches_both_paraphrase_and_exact_code_queries() -> None:
    chunks = [
        _chunk(0, "Attention layers weigh each token relationship."),
        _chunk(1, "Error code ERR_4092 indicates a corrupted index header."),
    ]
    vectors = np.array(
        [
            [1.0, 0.0],  # Semantic chunk 0
            [0.0, 1.0],  # Code chunk 1
        ],
        dtype=np.float32,
    )
    vs = NumPyVectorStore()
    vs.add_chunks(chunks, vectors)
    bm25 = BM25Index()
    bm25.add_chunks(chunks)

    paraphrase = "which mechanism prioritizes important words"
    embedder = _SyntheticEmbedder(
        {
            # Paraphrase with zero shared keywords -> vector catches chunk 0, BM25 returns []
            paraphrase: [0.99, 0.01],
            # Exact code where a weak vector mistakenly leans toward chunk 0 -> BM25 rescues chunk 1
            "ERR_4092": [0.55, 0.45],
        }
    )
    retriever = HybridRetriever(vs, bm25, embedder, rrf_k=60)

    # 1) Paraphrase query
    assert retriever.retrieve(paraphrase, mode="bm25") == []
    paraphrase_hybrid = retriever.retrieve(paraphrase, mode="hybrid", top_k=2)
    assert paraphrase_hybrid[0].chunk.chunk_index == 0

    # 2) Exact code query
    code_bm25 = retriever.retrieve("ERR_4092", mode="bm25", top_k=2)
    assert code_bm25[0].chunk.chunk_index == 1
    code_hybrid = retriever.retrieve("ERR_4092", mode="hybrid", top_k=2)
    assert code_hybrid[0].chunk.chunk_index == 1

    # Invalid mode raises ValueError
    with pytest.raises(ValueError, match="Invalid retrieval mode"):
        retriever.retrieve("ERR_4092", mode="invalid")  # type: ignore[arg-type]
