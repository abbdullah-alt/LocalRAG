"""Unit tests for Phase 2: L2 normalization, OllamaEmbeddingClient, and NumPyVectorStore."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from rag.embeddings import OllamaEmbeddingClient, l2_normalize
from rag.models import Chunk
from rag.vector_store import NumPyVectorStore


def _make_chunk(idx: int, doc_id: str = "doc_a", text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}_c{idx:04d}",
        doc_id=doc_id,
        filename=f"{doc_id}.pdf",
        page_number=1,
        chunk_index=idx,
        text=text or f"Chunk {idx} content for {doc_id}",
    )


def test_l2_normalize_unit_length_and_zero_vector_safety() -> None:
    vec = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.allclose(vec, np.array([0.6, 0.8], dtype=np.float32))
    assert np.isclose(np.linalg.norm(vec), 1.0)

    zero_vec = l2_normalize(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert np.all(zero_vec == 0.0)
    assert not np.any(np.isnan(zero_vec))

    mat = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(mat[0], np.array([0.6, 0.8], dtype=np.float32))
    assert np.all(mat[1] == 0.0)


def test_vector_store_exact_cosine_similarity_ranking() -> None:
    store = NumPyVectorStore()
    chunks = [
        _make_chunk(0, text="Exact match direction"),
        _make_chunk(1, text="Partially aligned direction"),
        _make_chunk(2, text="Orthogonal direction"),
        _make_chunk(3, text="Opposite direction"),
    ]
    # Deliberately unnormalized vectors to confirm store normalizes on add
    embeddings = np.array(
        [
            [2.0, 0.0, 0.0],    # cos = 1.0
            [8.0, 6.0, 0.0],    # cos = 0.8
            [0.0, 5.0, 0.0],    # cos = 0.0
            [-3.0, 0.0, 0.0],   # cos = -1.0
        ],
        dtype=np.float32,
    )
    store.add_chunks(chunks, embeddings)

    results = store.search(np.array([10.0, 0.0, 0.0], dtype=np.float32), top_k=4)
    assert [r.chunk.chunk_index for r in results] == [0, 1, 2, 3]
    assert [r.vector_rank for r in results] == [1, 2, 3, 4]
    assert np.isclose(results[0].vector_score or 0.0, 1.0, atol=1e-5)
    assert np.isclose(results[1].vector_score or 0.0, 0.8, atol=1e-5)
    assert np.isclose(results[2].vector_score or 0.0, 0.0, atol=1e-5)
    assert np.isclose(results[3].vector_score or 0.0, -1.0, atol=1e-5)


def test_vector_store_save_load_roundtrip(tmp_path: Path) -> None:
    store = NumPyVectorStore()
    chunks = [_make_chunk(0, "doc_1"), _make_chunk(1, "doc_2")]
    vecs = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    store.add_chunks(chunks, vecs)

    index_dir = tmp_path / "index"
    store.save(index_dir)

    reloaded = NumPyVectorStore.load(index_dir)
    assert reloaded.size == 2
    assert reloaded.dim == 3
    assert reloaded.chunks == chunks

    query = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    orig_res = store.search(query, top_k=2)
    load_res = reloaded.search(query, top_k=2)
    assert [r.chunk.chunk_id for r in orig_res] == [r.chunk.chunk_id for r in load_res]
    assert np.isclose(orig_res[0].score, load_res[0].score, atol=1e-6)


def test_vector_store_delete_document_and_list_documents() -> None:
    store = NumPyVectorStore()
    chunks = [
        _make_chunk(0, "doc_a"),
        _make_chunk(1, "doc_a"),
        _make_chunk(2, "doc_b"),
    ]
    vecs = np.array(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
        dtype=np.float32,
    )
    store.add_chunks(chunks, vecs)

    docs = store.list_documents()
    assert len(docs) == 2

    removed = store.delete_document("doc_a")
    assert removed == 2
    assert store.size == 1
    assert store.chunks[0].doc_id == "doc_b"

    # Deleting nonexistent doc returns 0
    assert store.delete_document("missing_doc") == 0


def test_vector_store_empty_and_validation() -> None:
    store = NumPyVectorStore()
    assert store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=5) == []

    store.add_chunks([_make_chunk(0)], np.array([[1.0, 0.0]], dtype=np.float32))
    assert store.search(np.array([0.0, 0.0], dtype=np.float32), top_k=5) == []

    with pytest.raises(ValueError, match="dimension"):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=5)


def test_ollama_embedding_client_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embeddings"
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["prompt"]
        vec = [3.0, 4.0] if "alpha" in prompt else [0.0, 5.0]
        return httpx.Response(200, json={"embedding": vec})

    client = OllamaEmbeddingClient(
        base_url="http://mock-ollama:11434",
        model="nomic-embed-text",
        transport=httpx.MockTransport(handler),
    )
    single = client.embed_text("alpha query")
    assert np.allclose(single, np.array([0.6, 0.8], dtype=np.float32))

    batch = client.embed_batch(["alpha doc", "beta doc"], batch_size=1)
    assert batch.shape == (2, 2)
    assert np.allclose(batch[0], np.array([0.6, 0.8], dtype=np.float32))
    assert np.allclose(batch[1], np.array([0.0, 1.0], dtype=np.float32))
