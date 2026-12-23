# LocalRAG — File-by-File Code Walkthrough & Learning Guide

This guide explains **what happens inside every file** of LocalRAG, why it exists, and which AI/IR concept it implements—so you can read the codebase top-to-bottom like a textbook.

---

## End-to-End Data Flow

```
  PDF / MD / TXT File
         │
         ▼  rag/ingestion.py        Extract text page-by-page & clean whitespace
     Document
         │
         ▼  rag/chunker.py          Recursive split (\n\n -> \n -> . -> space) + overlap
    List[Chunk]
         │
    ┌────┴────────────────────────────┐
    ▼  rag/embeddings.py              ▼  rag/bm25.py
  nomic-embed-text (768-D)          Tokenize + TF/IDF/avgdl
  + L2 unit normalization           (Okapi BM25: k1=1.5, b=0.75)
    │                                 │
    ▼  rag/vector_store.py            │
  NumPy float32 matrix (.npz)         │
  scores = matrix @ query_vec         │
    └────┬────────────────────────────┘
         ▼  rag/retriever.py        Reciprocal Rank Fusion (RRF, k=60)
   Top-k SearchResults  (with vector_score, bm25_score, rrf_score, ranks)
         │
         ▼  rag/prompt.py           Numbered [1], [2] evidence blocks + refusal rule
         ▼  rag/generator.py        Async token streaming via Ollama /api/chat (qwen2.5:3b)
         ▼  backend/main.py         FastAPI REST + Server-Sent Events (SSE)
         ▼  frontend/               Chat UI + clickable [1] citations + Retrieval Inspector
```

---

## Phase 0 — Environment, Spec Kit & Smoke Test

| File | What Happens Inside |
| :--- | :--- |
| `.gitignore` | Keeps `.venv/`, Python caches, `.gemini/`, `.playwright-mcp/`, and runtime `.npz`/`.json` indices out of git history. |
| `requirements.txt` | Pins the minimal dependency stack (`fastapi`, `uvicorn`, `numpy`, `pypdf`, `httpx`, `python-multipart`, `pytest`) — zero LangChain/LlamaIndex/vector DB wrappers. |
| `.specify/memory/constitution.md` | Non-negotiable engineering rules: 100% local, from-scratch core, strict grounding, full retrieval observability. |
| `specs/001-localrag-engine/spec.md` | Functional requirements, user stories, edge cases, and acceptance criteria for Phases 0–6. |
| `specs/001-localrag-engine/plan.md` | System architecture diagram, module boundaries, and verification strategy. |
| `specs/001-localrag-engine/tasks.md` | Granular implementation checklist (`T001`–`T025`) tracking progress across every phase. |
| `scripts/smoke_test_ollama.py` | Calls `http://localhost:11434/api/embeddings` (`nomic-embed-text`) to confirm a 768-float vector and `/api/generate` (`qwen2.5:3b`, `stream=True`) to confirm local token streaming. |

---

## Phase 1 — Document Ingestion & Custom Chunking

### `rag/models.py`
Defines the 5 typed dataclasses shared across the entire system:
- `DocumentPage`: Pairs a 1-based `page_number` with extracted page `text`.
- `Document`: Represents an ingested file (`doc_id`, `filename`, `pages`, `source_path`, `created_at`).
- `Chunk`: A focused text slice carrying provenance metadata (`chunk_id`, `doc_id`, `filename`, `page_number`, `chunk_index`, `char_start`, `char_end`) plus `to_dict()` / `from_dict()` for JSON persistence.
- `SearchResult`: Wraps a `Chunk` alongside observability fields (`score`, `vector_score`, `vector_rank`, `bm25_score`, `bm25_rank`, `rrf_score`).
- `RAGResponse`: Holds the final grounded `answer`, `sources`, `mode`, and `latency_ms`.

### `rag/ingestion.py`
- `clean_text()`: Normalizes `\r\n` line endings, strips control characters, collapses repeated spaces, and preserves `\n\n` paragraph breaks.
- `load_document(path)` & `load_document_bytes(filename, data)`: Parses `.pdf` **page by page** using `pypdf` (skipping blank pages cleanly while keeping real page numbers intact), plus `.md`, `.markdown`, and `.txt`. Generates a deterministic content-hashed `doc_id` so re-uploading the same file replaces it cleanly instead of duplicating chunks.

### `rag/chunker.py`
- `RecursiveTextChunker(chunk_size=500, chunk_overlap=100)`:
  - `_split_recursive()`: Splits along natural semantic boundaries in priority order (`"\n\n"` → `"\n"` → `". "` → `" "` → `""`), guaranteeing termination even on giant unspaced tokens.
  - `_merge_with_overlap()`: Greedily packs pieces up to `chunk_size`, then copies up to `chunk_overlap` trailing characters (snapped to a word boundary via `_extract_overlap()`) onto the start of the next chunk so facts at chunk edges are never lost.
  - `chunk_document()`: Processes every non-empty page and attaches exact `page_number`, `chunk_index`, and character offsets.

### `tests/test_chunker.py` & `scripts/demo_phase1_chunking.py`
- Unit tests verify invalid parameter checks, overlap continuity, giant-token safety, blank-page skipping, multi-page PDF extraction, and serialization round-trips.
- The demo script builds a 3-page sample PDF and prints the first 5 chunks to visually inspect sentence boundaries and overlap.

---

## Phase 2 — From-Scratch Vector Store

### `rag/embeddings.py`
- `l2_normalize(vectors)`: Scales 1D vectors or 2D matrices to unit length (`||v|| = 1`) in `float32`, safely leaving zero-norm vectors as zeros instead of `NaN`.
- `OllamaEmbeddingClient`: Sends text to local Ollama's `/api/embeddings` (`nomic-embed-text`) with `embed_text()` and batched `embed_batch()`. Supports an injectable `httpx.BaseTransport` for offline unit testing.

### `rag/vector_store.py`
- `NumPyVectorStore`: Stores all chunk embeddings in a single 2D unit-normalized `float32` matrix (`N × 768`) paired with `list[Chunk]`.
  - `add_chunks()`: Validates shapes, normalizes, and vertically stacks rows.
  - `search(query_vector, top_k)`: Normalizes the query vector and computes exact cosine similarity across all chunks in **one line of linear algebra**: `scores = self._vectors @ q`.
  - `delete_document(doc_id)`: Removes matching chunks and matrix rows cleanly.
  - `save()` / `load()`: Persists vectors to compressed `vectors.npz` and chunk metadata to `chunks.json` for instant reloads without any external database server.

### `tests/test_vector_store.py` & `scripts/demo_phase2_vector_search.py`
- Deterministic tests verify L2 normalization, exact cosine rankings (`1.0`, `0.8`, `0.0`, `-1.0`), `.npz`/`.json` persistence round-trips, document deletion, and mocked Ollama HTTP calls.
- The live demo embeds the sample PDF and verifies paraphrased queries rank the right semantic chunks #1 even with zero overlapping keywords.

---

## Phase 3 — From-Scratch BM25 & Hybrid Search (RRF)

### `rag/bm25.py`
- `tokenize(text, remove_stopwords=False)`: Lowercases text and extracts `[a-z0-9_]+` tokens so exact codes like `ERR_4092` and `k1` stay intact.
- `BM25Index(k1=1.5, b=0.75)`: Full Okapi BM25 implementation from scratch:
  - Tracks per-document term frequencies (`tf`), corpus document frequencies (`df`), and average document length (`avgdl`).
  - `idf(term)`: Non-negative Robertson–Sparck Jones IDF (`log((N - df + 0.5)/(df + 0.5) + 1)`).
  - `score_document()`: Applies term-frequency saturation (`k1=1.5`) and length normalization (`b=0.75`).
  - `search()` & `delete_document()`: Ranks positive lexical matches and supports clean document removal.

### `rag/retriever.py`
- `HybridRetriever`: Unified interface over `NumPyVectorStore`, `BM25Index`, and any `TextEmbedder` supporting three explicit modes:
  - `"vector"` — Pure semantic cosine similarity.
  - `"bm25"` — Pure lexical keyword scoring.
  - `"hybrid"` — Pulls candidate pools from both retrievers and fuses them with **Reciprocal Rank Fusion**:
    `RRF(d) = 1 / (60 + rank_vector) + 1 / (60 + rank_bm25)`
  - Every returned `SearchResult` exposes `vector_score`, `vector_rank`, `bm25_score`, `bm25_rank`, and `rrf_score` for the Retrieval Inspector.

### `tests/test_retriever.py` & `scripts/demo_phase3_hybrid_search.py`
- Proves exact RRF consensus math and demonstrates that Hybrid mode catches *both* semantic paraphrases (where BM25 returns nothing) and exact error codes like `ERR_4092` (where pure vector search has thin margins).

---

## Phase 4 — Grounded Generation & Inline Citations

### `rag/prompt.py`
- `GROUNDED_SYSTEM_PROMPT` & `REFUSAL_MESSAGE`: Instructs the local LLM to answer *only* from numbered evidence blocks `[1]`, `[2]`, cite sources inline, and respond with `"I couldn't find this in your uploaded documents."` when evidence is missing.
- `format_context_blocks()` & `build_chat_messages()`: Packs numbered evidence blocks (`[1] file.pdf (p. 3): ...`) within a strict `max_context_chars` budget.

### `rag/generator.py`
- `OllamaGenerator`: Async streaming HTTP client (`httpx.AsyncClient`) calling Ollama's `/api/chat` (`qwen2.5:3b`, `temperature=0.15`, `stream=True`) and yielding incremental tokens via `stream_chat()`.

### `rag/pipeline.py`
- `RAGPipeline`: Ties every module together into one clean orchestrator:
  - Auto-loads persisted `.npz`/`.json` indices on startup and rebuilds the in-memory `BM25Index`.
  - `ingest_file()` / `ingest_bytes()` / `delete_document()` keep vector store, BM25 index, and disk storage strictly synchronized.
  - `search()` returns `(results, retrieval_ms)`.
  - `stream_answer()` yields structured events (`sources` → `token`... → `done`) ready for Server-Sent Events (SSE), and short-circuits to `REFUSAL_MESSAGE` if the index is empty.

### `tests/test_prompt_pipeline.py` & `scripts/demo_phase4_grounded_qa.py`
- Tests prompt context budgeting, mocked async token streaming, persistence reload, and empty-index refusal.
- The live CLI demo streams a `[1]`/`[2]`-cited answer for BM25/RRF and verifies clean refusal on *"What is the weather on Mars today?"*.

---

## Phase 5 — FastAPI Backend & Web UI with Retrieval Inspector

### `backend/main.py`
- `create_app(pipeline)` exposes:
  - `GET /api/health` — Model names, document count, and chunk count.
  - `GET /api/documents` — Indexed document list.
  - `POST /api/upload` — Multipart `.pdf`/`.md`/`.txt` upload and local indexing.
  - `DELETE /api/documents/{doc_id}` — Removes a document from both indices and disk.
  - `POST /api/search` — Fast retrieval-only preview powering live mode/Top-k toggling.
  - `POST /api/chat` — SSE `StreamingResponse` emitting `sources`, `token`, and `done` JSON frames.
  - Serves `frontend/index.html`, `/css`, and `/js`.

### `frontend/index.html`, `frontend/css/style.css`, `frontend/js/app.js`
- **Left panel:** Drag-and-drop / click file uploader, live indexing status, document list with remove buttons.
- **Center panel:** Streaming grounded Q&A bubbles where `[1]`, `[2]` citations render as clickable pills that highlight and scroll to the matching source card in the Retrieval Inspector.
- **Right panel (Retrieval Inspector):** Segmented `Hybrid` / `Vector` / `BM25` switcher and `Top-k` slider that immediately re-query `/api/search` on the active question so you can inspect `Vector`, `BM25`, and `RRF` scores side-by-side in real time. Includes a persisted Light/Dark theme toggle.

### `tests/test_api.py`
- Uses FastAPI `TestClient` with deterministic mocks to verify `/api/health`, `/api/upload`, `/api/documents`, `/api/search` across all 3 modes, `/api/chat` SSE framing, `/api/documents/{id}` deletion, and `400`/`404` validation errors.

---

## Phase 6 — Evaluation Harness & Portfolio Polish

### `eval/corpus/*.md` & `eval/dataset.json`
- A 3-document local corpus (`rag_architecture.md`, `vector_and_bm25.md`, `operations_and_errors.md`) paired with 18 golden evaluation questions spanning **semantic paraphrases**, **exact lexical codes** (`ERR_4092`, `ERR_5104`, `ERR_6208`, env vars), and **hybrid queries**.

### `eval/benchmark.py`
- Indexes the corpus once, warms up `nomic-embed-text`, evaluates all 18 queries across `vector`, `bm25`, and `hybrid` modes at `top_k=5`, computes **Recall@5**, **MRR**, and **Average Retrieval Latency (ms)**, prints a Markdown table, and writes `eval/results.json`.

### `docs/screenshots/localrag-ui.png` & `README.md`
- Captures the real running Web UI & Retrieval Inspector via Playwright and packages the full architecture, setup steps, live screenshot, and reproducible benchmark results into `README.md`.
