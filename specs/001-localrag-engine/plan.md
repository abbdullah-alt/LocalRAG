# Technical Plan: LocalRAG

## System Architecture
```
[Web UI (HTML/CSS/JS)] <-- REST + SSE --> [FastAPI Backend (backend/main.py)]
                                                    |
                                           [RAGPipeline (rag/pipeline.py)]
                                            /       |        \
                             Ingestion+Chunker   Retriever   Prompt+Generator
                              (rag/ingestion,    (Vector +     (rag/prompt,
                               rag/chunker)       BM25 + RRF)   rag/generator)
                                                    |               |
                                         [NumPy .npz + JSON]   [Ollama :11434]
```

## Directory Layout
- `rag/`
  - `__init__.py` — Package exports
  - `models.py` — `Document`, `Chunk`, `SearchResult`, `RAGResponse` dataclasses
  - `ingestion.py` — `.pdf`, `.md`, `.txt` loaders
  - `chunker.py` — `RecursiveTextChunker`
  - `embeddings.py` — `OllamaEmbeddingClient` + L2 normalization
  - `vector_store.py` — `NumPyVectorStore` (`.npz` + `.json` persistence)
  - `bm25.py` — `BM25Index` (from-scratch Okapi BM25)
  - `retriever.py` — `HybridRetriever` (`vector`, `bm25`, `hybrid` RRF)
  - `prompt.py` — Grounded citation prompt builder
  - `generator.py` — Async streaming `OllamaGenerator`
  - `pipeline.py` — End-to-end `RAGPipeline` orchestrator
- `backend/`
  - `__init__.py`
  - `main.py` — FastAPI app, static mount, REST & SSE endpoints
- `frontend/`
  - `index.html`, `css/style.css`, `js/app.js`
- `eval/`
  - `dataset.json`, `benchmark.py`
- `tests/`
  - `test_chunker.py`, `test_vector_store.py`, `test_retriever.py`, `test_prompt_pipeline.py`
- `scripts/`
  - `smoke_test_ollama.py` — Phase 0 milestone verification
- `data/` — Local persisted index & uploaded sample docs (gitignored except `.gitkeep` / sample doc)
- `docs/screenshots/` — Live UI screenshots for `README.md`

## Ollama Configuration
- Base URL: `http://localhost:11434` (configurable via `OLLAMA_BASE_URL`)
- Embedding model: `nomic-embed-text` (768 dimensions)
- Chat model: `qwen2.5:3b` (default `temperature=0.15`)

## Verification Strategy
- **Phase 0:** `py scripts/smoke_test_ollama.py` confirms live local embedding + generation.
- **Phases 1–4:** Unit tests (`pytest`) with deterministic synthetic data + phase milestone scripts.
- **Phase 5:** FastAPI TestClient + Playwright browser verification (upload, streaming, citations, mode switch, zero console errors).
- **Phase 6:** `py eval/benchmark.py` + `pytest` + CodeRabbit review.
