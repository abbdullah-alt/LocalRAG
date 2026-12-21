"""Unit tests for Phase 4: grounded prompt builder, async OllamaGenerator, and RAGPipeline."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np

from rag.generator import OllamaGenerator
from rag.models import Chunk, SearchResult
from rag.pipeline import RAGPipeline
from rag.prompt import REFUSAL_MESSAGE, build_chat_messages, format_context_blocks


class _DeterministicEmbedder:
    """Fast hash-free bag-of-dimensions embedder for offline pipeline tests."""

    def embed_text(self, text: str) -> np.ndarray:
        low = text.lower()
        vec = np.array(
            [
                1.0 if ("rrf" in low or "fusion" in low) else 0.1,
                1.0 if ("bm25" in low or "k1" in low) else 0.1,
                1.0 if ("cosine" in low or "vector" in low) else 0.1,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def embed_batch(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return np.vstack([self.embed_text(t) for t in texts]).astype(np.float32)


def _mock_chat_generator(tokens: list[str]) -> OllamaGenerator:
    lines = [
        json.dumps({"message": {"role": "assistant", "content": tok}, "done": False})
        for tok in tokens
    ]
    lines.append(json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}))
    payload = ("\n".join(lines) + "\n").encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(200, content=payload)

    return OllamaGenerator(
        base_url="http://mock-ollama:11434",
        model="qwen2.5:3b",
        transport=httpx.MockTransport(handler),
    )


def test_prompt_builder_numbers_blocks_and_respects_budget() -> None:
    results = [
        SearchResult(
            chunk=Chunk("c0", "d1", "doc.pdf", 1, 0, "A" * 120),
            score=0.9,
        ),
        SearchResult(
            chunk=Chunk("c1", "d1", "doc.pdf", 2, 1, "B" * 120),
            score=0.8,
        ),
    ]
    context, included = format_context_blocks(results, max_context_chars=180)
    assert len(included) == 1
    assert "[1] doc.pdf (p. 1):" in context
    assert "[2]" not in context

    messages, used = build_chat_messages("What is A?", results, max_context_chars=500)
    assert len(used) == 2
    assert messages[0]["role"] == "system"
    assert REFUSAL_MESSAGE in messages[0]["content"]
    assert "[1] doc.pdf (p. 1):" in messages[1]["content"]
    assert "[2] doc.pdf (p. 2):" in messages[1]["content"]


def test_ollama_generator_streams_tokens() -> None:
    gen = _mock_chat_generator(["LocalRAG ", "uses ", "RRF [1]."])
    answer = asyncio.run(gen.generate([{"role": "user", "content": "hi"}]))
    assert answer == "LocalRAG uses RRF [1]."


def test_rag_pipeline_ingest_stream_persist_and_refusal(tmp_path: Path) -> None:
    index_dir = tmp_path / "idx"
    pipeline = RAGPipeline(
        index_dir=index_dir,
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
        generator=_mock_chat_generator(["BM25 uses ", "k1 = 1.5 [1]."]),
    )

    # Empty index returns refusal cleanly without calling LLM
    empty_resp = asyncio.run(pipeline.answer("What is k1?"))
    assert empty_resp.answer == REFUSAL_MESSAGE
    assert empty_resp.sources == []

    # Ingest bytes and verify streaming events
    meta = pipeline.ingest_bytes(
        "bm25.txt",
        b"BM25 uses term frequency saturation with k1 = 1.5 and b = 0.75.",
    )
    assert meta["num_chunks"] == 1
    assert len(pipeline.list_documents()) == 1

    async def collect_events():
        out = []
        async for ev in pipeline.stream_answer("What is k1 in BM25?", mode="hybrid", top_k=3):
            out.append(ev)
        return out

    events = asyncio.run(collect_events())
    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) == 1
    streamed = "".join(e["content"] for e in events if e["type"] == "token")
    assert streamed == "BM25 uses k1 = 1.5 [1]."
    assert events[-1]["type"] == "done"

    # Reload from disk into fresh pipeline
    reloaded = RAGPipeline(
        index_dir=index_dir,
        embedder=_DeterministicEmbedder(),  # type: ignore[arg-type]
        generator=_mock_chat_generator(["Reloaded [1]."]),
    )
    assert len(reloaded.list_documents()) == 1
    assert reloaded.delete_document(meta["doc_id"]) == 1
    assert reloaded.list_documents() == []
