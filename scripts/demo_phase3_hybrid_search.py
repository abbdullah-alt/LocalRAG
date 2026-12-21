"""Phase 3 milestone demo: compare vector, bm25, and hybrid (RRF) side by side."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.bm25 import BM25Index
from rag.chunker import RecursiveTextChunker
from rag.embeddings import OllamaEmbeddingClient
from rag.ingestion import load_document
from rag.retriever import HybridRetriever, RetrievalMode
from rag.vector_store import NumPyVectorStore
from scripts.demo_phase1_chunking import SAMPLE_PDF_PAGES
from tests.test_chunker import build_minimal_pdf


def print_table(mode: RetrievalMode, results) -> None:
    print(f"  Mode: {mode.upper()}")
    if not results:
        print("    (no results)")
        return
    print("    Rank | Chunk | Page | VecScore (R) | BM25Score (R) | RRFScore | Snippet")
    print("    -----+-------+------+--------------+---------------+----------+--------")
    for rank, res in enumerate(results, start=1):
        vs = f"{res.vector_score:.3f} (#{res.vector_rank})" if res.vector_score is not None else "   -      "
        bs = f"{res.bm25_score:.3f} (#{res.bm25_rank})" if res.bm25_score is not None else "    -      "
        rrf = f"{res.rrf_score:.4f}" if res.rrf_score is not None else "   -  "
        snippet = res.chunk.text.replace("\n", " ")[:52]
        print(
            f"    #{rank:<3} | c{res.chunk.chunk_index:<4} | p.{res.chunk.page_number:<2} | "
            f"{vs:<12} | {bs:<13} | {rrf:<8} | {snippet}..."
        )


def main() -> None:
    sample_pdf = ROOT / "data" / "sample_localrag_notes.pdf"
    if not sample_pdf.exists():
        sample_pdf.parent.mkdir(parents=True, exist_ok=True)
        sample_pdf.write_bytes(build_minimal_pdf(SAMPLE_PDF_PAGES))

    doc = load_document(sample_pdf)
    chunks = RecursiveTextChunker(chunk_size=360, chunk_overlap=75).chunk_document(doc)

    embedder = OllamaEmbeddingClient()
    vectors = embedder.embed_batch([c.text for c in chunks])

    vs = NumPyVectorStore()
    vs.add_chunks(chunks, vectors)
    bm25 = BM25Index()
    bm25.add_chunks(chunks)

    retriever = HybridRetriever(vs, bm25, embedder, rrf_k=60)

    queries = [
        "ERR_4092",
        "How does RRF combine semantic similarity and BM25 k1 = 1.5?",
    ]

    for query in queries:
        print(f"\n=== Query: {query!r} ===")
        for mode in ("vector", "bm25", "hybrid"):
            results = retriever.retrieve(query, mode=mode, top_k=3)  # type: ignore[arg-type]
            print_table(mode, results)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
