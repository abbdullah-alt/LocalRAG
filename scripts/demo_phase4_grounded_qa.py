"""Phase 4 milestone CLI demo: test grounded inline citations AND out-of-scope refusal."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.pipeline import RAGPipeline
from scripts.demo_phase1_chunking import SAMPLE_PDF_PAGES
from tests.test_chunker import build_minimal_pdf


async def ask_and_stream(pipeline: RAGPipeline, question: str) -> None:
    print(f"\nQ: {question}")
    print("A: ", end="", flush=True)
    sources = []
    async for event in pipeline.stream_answer(question, mode="hybrid", top_k=3):
        if event["type"] == "sources":
            sources = event["sources"]
        elif event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "done":
            print(f"\n   [retrieval={event['retrieval_ms']}ms | total={event['total_ms']}ms | sources={len(sources)}]")


async def main() -> None:
    sample_pdf = ROOT / "data" / "sample_localrag_notes.pdf"
    if not sample_pdf.exists():
        sample_pdf.parent.mkdir(parents=True, exist_ok=True)
        sample_pdf.write_bytes(build_minimal_pdf(SAMPLE_PDF_PAGES))

    pipeline = RAGPipeline(
        index_dir=ROOT / "data" / "index_phase4_demo",
        chunk_size=360,
        chunk_overlap=75,
        auto_load=False,
    )
    info = pipeline.ingest_file(sample_pdf)
    print(f"Indexed {info['filename']} ({info['num_pages']} pages, {info['num_chunks']} chunks)")

    # 1) Grounded answerable question
    await ask_and_stream(
        pipeline,
        "What values of k1 and b does BM25 use, and what formula does RRF use?",
    )

    # 2) Out-of-scope question (should refuse cleanly)
    await ask_and_stream(pipeline, "What is the weather on Mars today?")


if __name__ == "__main__":
    asyncio.run(main())
