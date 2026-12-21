"""Phase 1 milestone demo: ingest a multi-page PDF and inspect the first 5 chunks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.chunker import RecursiveTextChunker
from rag.ingestion import load_document
from tests.test_chunker import build_minimal_pdf

SAMPLE_PDF_PAGES = [
    (
        "LocalRAG Architecture Overview.\n"
        "Retrieval-Augmented Generation combines an information retrieval index with a local language model.\n"
        "Instead of stuffing a 100-page manual into a limited context window, the pipeline breaks text into focused chunks.\n"
        "Each chunk captures one coherent idea of roughly 400 to 600 characters so semantic search stays sharp.\n"
        "Recursive chunking prefers paragraph breaks first, then newlines, then sentence boundaries, and finally words.\n"
        "Adding 15 to 20 percent overlap ensures that facts sitting near chunk boundaries are never lost during retrieval."
    ),
    (
        "Dense Vector Embeddings and Cosine Similarity.\n"
        "An embedding model such as nomic-embed-text maps every chunk into a 768-dimensional vector space.\n"
        "Sentences with similar meaning point in nearly the same direction even when they share zero exact words.\n"
        "When every vector is L2-normalized to unit length, cosine similarity reduces to a single NumPy dot product.\n"
        "Storing normalized float32 vectors in an .npz archive alongside JSON metadata allows instant index reloads."
    ),
    (
        "BM25 Lexical Search and Reciprocal Rank Fusion.\n"
        "Pure dense vector search can occasionally miss exact identifiers, acronyms, or error codes like ERR_4092.\n"
        "BM25 scores exact keyword matches using term frequency saturation (k1 = 1.5) and length normalization (b = 0.75).\n"
        "Reciprocal Rank Fusion merges vector ranks and BM25 ranks with RRF(d) = 1/(60 + rank_v) + 1/(60 + rank_b).\n"
        "Chunks ranked highly by both semantic similarity and lexical precision rise cleanly to the top of the list."
    ),
]


def main() -> None:
    sample_path = ROOT / "data" / "sample_localrag_notes.pdf"
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.write_bytes(build_minimal_pdf(SAMPLE_PDF_PAGES))

    doc = load_document(sample_path)
    chunker = RecursiveTextChunker(chunk_size=360, chunk_overlap=75)
    chunks = chunker.chunk_document(doc)

    print(f"Loaded '{doc.filename}' (doc_id={doc.doc_id}, pages={doc.num_pages})")
    print(f"Produced {len(chunks)} chunks (chunk_size=360, chunk_overlap=75)\n")

    for chunk in chunks[:5]:
        print(
            f"--- Chunk #{chunk.chunk_index} | Page {chunk.page_number} | "
            f"{len(chunk.text)} chars | id={chunk.chunk_id} ---"
        )
        print(chunk.text)
        print()


if __name__ == "__main__":
    main()
