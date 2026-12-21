"""Phase 2 milestone demo: embed a multi-page PDF locally and run paraphrased cosine search."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.chunker import RecursiveTextChunker
from rag.embeddings import OllamaEmbeddingClient
from rag.ingestion import load_document
from rag.vector_store import NumPyVectorStore
from scripts.demo_phase1_chunking import SAMPLE_PDF_PAGES
from tests.test_chunker import build_minimal_pdf


def main() -> None:
    sample_pdf = ROOT / "data" / "sample_localrag_notes.pdf"
    if not sample_pdf.exists():
        sample_pdf.parent.mkdir(parents=True, exist_ok=True)
        sample_pdf.write_bytes(build_minimal_pdf(SAMPLE_PDF_PAGES))

    doc = load_document(sample_pdf)
    chunks = RecursiveTextChunker(chunk_size=360, chunk_overlap=75).chunk_document(doc)

    embedder = OllamaEmbeddingClient()
    print(f"Embedding {len(chunks)} chunks with '{embedder.model}'...")
    matrix = embedder.embed_batch([c.text for c in chunks])
    print(f"Embedded matrix shape: {matrix.shape} (dtype={matrix.dtype})")

    index_dir = ROOT / "data" / "index_phase2_demo"
    store = NumPyVectorStore()
    store.add_chunks(chunks, matrix)
    store.save(index_dir)

    # Reload from disk to prove persistence round-trip
    reloaded = NumPyVectorStore.load(index_dir)
    print(f"Saved and reloaded {reloaded.size} vectors ({reloaded.dim}-dim) from {index_dir.name}/\n")

    queries = [
        "How can linear algebra measure whether two sentences have the same meaning?",
        "Why should adjacent text segments share repeated words at their edges?",
    ]

    for query in queries:
        print(f"Query: {query!r}")
        q_vec = embedder.embed_text(query)
        results = reloaded.search(q_vec, top_k=3)
        for res in results:
            preview = res.chunk.text.replace("\n", " ")[:110]
            print(
                f"  #{res.vector_rank} | cosine={res.vector_score:.4f} | "
                f"p.{res.chunk.page_number} | {preview}..."
            )
        print()


if __name__ == "__main__":
    main()
