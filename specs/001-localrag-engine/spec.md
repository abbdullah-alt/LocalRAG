# Specification: LocalRAG — Local Hybrid RAG Engine

**Feature ID:** `001-localrag-engine`  
**Status:** Active  
**Source Guide:** `LocalRAG_Phase_by_Phase_Guide.docx`

## Problem Statement
Most RAG tutorials hide chunking, embeddings, lexical search, rank fusion, and prompt grounding behind opaque abstractions. Users and developers cannot see *why* an answer succeeded or failed. LocalRAG solves this by providing a 100% local, inspectable hybrid RAG engine with real-time retrieval observability and quantitative IR benchmarking.

## User Stories
1. **Local Setup (Phase 0):** As a developer, I can run local embedding and chat models through Ollama with a clean Python virtual environment and verify connectivity with a smoke test.
2. **Document Ingestion (Phase 1):** As a user, I can ingest `.pdf`, `.md`, and `.txt` files into overlapping chunks that preserve `doc_id`, `filename`, `page_number`, and `chunk_index`.
3. **Semantic Vector Search (Phase 2):** As a user, I can embed chunks locally and search by meaning using L2-normalized cosine similarity stored persistently on disk.
4. **Hybrid Lexical + Semantic Search (Phase 3):** As a user, I can query using `vector`, `bm25`, or `hybrid` (Reciprocal Rank Fusion) modes so both paraphrases and exact identifiers rank accurately.
5. **Grounded Streaming Generation (Phase 4):** As a user, I receive streamed answers with inline `[1]`, `[2]` citations grounded strictly in retrieved chunks, and a clean refusal when evidence is absent.
6. **Web UI & Retrieval Inspector (Phase 5):** As a user, I can upload documents, chat with SSE streaming, click citation badges to highlight source chunks, and compare `vector` / `bm25` / `hybrid` scores live.
7. **Evaluation Harness (Phase 6):** As a developer, I can run a reproducible benchmark reporting `Recall@5`, `MRR`, and average retrieval latency across all three retrieval modes.

## Functional Requirements
- **FR-01:** Support `.pdf` (page-by-page via `pypdf`), `.md`, and `.txt` ingestion with text normalization and empty-page skipping.
- **FR-02:** Implement `RecursiveTextChunker` splitting on `["\n\n", "\n", ". ", " ", ""]` with configurable `chunk_size` and `chunk_overlap`.
- **FR-03:** Compute 768-dim L2-normalized float32 embeddings via Ollama `/api/embeddings` and persist vectors (`.npz`) + metadata (`.json`).
- **FR-04:** Implement from-scratch BM25 (`k1=1.5`, `b=0.75`) with tokenization and exact-term scoring.
- **FR-05:** Implement `HybridRetriever` supporting `vector`, `bm25`, and `hybrid` (RRF with `k=60`) returning full per-chunk debug scores and ranks.
- **FR-06:** Build grounded citation prompts with token/character budget enforcement and stream responses asynchronously via Ollama `/api/chat`.
- **FR-07:** Expose FastAPI endpoints: `POST /api/upload`, `GET /api/documents`, `DELETE /api/documents/{doc_id}`, `POST /api/search`, and `POST /api/chat` (SSE).
- **FR-08:** Provide a responsive Web UI with drag-and-drop upload, streaming chat, clickable `[n]` citations, and a Retrieval Inspector panel with mode switcher and Top-k selector.
- **FR-09:** Provide `eval/dataset.json` (15–25 Q&A pairs) and `eval/benchmark.py` printing a Markdown comparison table for Vector, BM25, and Hybrid modes.

## Non-Goals
- Cloud LLM providers (OpenAI, Anthropic, Gemini APIs).
- Multi-user authentication, RBAC, or distributed cluster indexing.
- External vector database services.

## Edge Cases
- Empty or image-only PDF pages (must skip cleanly without crashing).
- Single words or lines longer than `chunk_size` (fallback to character split without infinite loop).
- Zero-norm embeddings or empty index queries (return empty results safely, never divide by zero).
- Deleting a document must remove it from both the vector store and BM25 index.
- Out-of-scope questions must trigger explicit refusal rather than hallucination.

## Acceptance Criteria
- **AC-0 (Phase 0):** Smoke test confirms 768-float embedding vector and streamed reply from local Ollama.
- **AC-1 (Phase 1):** `pytest tests/test_chunker.py` passes; multi-page PDF chunks preserve sentence boundaries, overlap, and page numbers.
- **AC-2 (Phase 2):** `pytest tests/test_vector_store.py` passes; cosine ranking and `.npz`/`.json` save/load round-trips are exact.
- **AC-3 (Phase 3):** `pytest tests/test_retriever.py` passes; Hybrid RRF beats single-mode search on mixed semantic + exact-identifier queries.
- **AC-4 (Phase 4):** CLI test streams grounded `[1]`-cited answer for in-doc question and refuses out-of-scope question.
- **AC-5 (Phase 5):** Browser E2E check confirms upload, SSE streaming, citation highlighting, mode toggling, and zero console errors.
- **AC-6 (Phase 6):** `py eval/benchmark.py` outputs reproducible Recall@5, MRR, and latency table; full `pytest` passes 100%; `README.md` includes live screenshot and results.
