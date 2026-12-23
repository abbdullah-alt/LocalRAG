"""API tests for Phase 5 FastAPI backend (upload, documents, search, SSE chat, delete)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app
from rag.pipeline import RAGPipeline
from tests.test_prompt_pipeline import _DeterministicEmbedder, _mock_chat_generator


def _make_client(tmp_path: Path) -> TestClient:
    pipeline = RAGPipeline(
        index_dir=tmp_path / "api_index",
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
        generator=_mock_chat_generator(["BM25 ", "uses k1 = 1.5 [1]."]),
        auto_load=False,
    )
    return TestClient(create_app(pipeline))


def test_api_upload_list_search_chat_and_delete(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["documents"] == 0

    # Upload a text document
    upload = client.post(
        "/api/upload",
        files={"file": ("rag_notes.txt", b"BM25 uses k1 = 1.5 and RRF fuses vector ranks.", "text/plain")},
    )
    assert upload.status_code == 201
    doc_meta = upload.json()
    assert doc_meta["filename"] == "rag_notes.txt"
    assert doc_meta["num_chunks"] == 1
    doc_id = doc_meta["doc_id"]

    # List documents
    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    assert docs_resp.json()["total_documents"] == 1

    # Search endpoint across modes
    for mode in ("vector", "bm25", "hybrid"):
        search = client.post(
            "/api/search",
            json={"query": "BM25 k1", "mode": mode, "top_k": 3},
        )
        assert search.status_code == 200
        body = search.json()
        assert body["mode"] == mode
        assert len(body["results"]) == 1

    # SSE chat endpoint
    with client.stream(
        "POST",
        "/api/chat",
        json={"query": "What is k1?", "mode": "hybrid", "top_k": 3},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) == 1
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert streamed == "BM25 uses k1 = 1.5 [1]."
    assert events[-1]["type"] == "done"

    # Delete document
    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["removed_chunks"] == 1

    # Deleting again returns 404
    missing = client.delete(f"/api/documents/{doc_id}")
    assert missing.status_code == 404


def test_api_rejects_unsupported_and_empty_uploads(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    bad_ext = client.post(
        "/api/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    empty = client.post(
        "/api/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400
