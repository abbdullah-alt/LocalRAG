# Implementation Tasks: LocalRAG

## Phase 0: Environment & Repository Setup
- [x] T001 Initialize git repo, Spec Kit constitution, and `001-localrag-engine` specs
- [x] T002 Create `.gitignore` and `requirements.txt`
- [x] T003 Scaffold package directories (`rag/`, `backend/`, `frontend/`, `eval/`, `tests/`, `data/`, `scripts/`)
- [x] T004 Create Python `.venv`, install dependencies, install Ollama, and pull `nomic-embed-text` + `qwen2.5:3b`
- [x] T005 Add `scripts/smoke_test_ollama.py` and verify 768-dim embedding + streamed generation

## Phase 1: Document Ingestion & Custom Chunking
- [x] T006 Define dataclasses (`Document`, `Chunk`, `SearchResult`, `RAGResponse`) in `rag/models.py`
- [x] T007 Implement `.pdf`, `.md`, `.txt` loaders in `rag/ingestion.py`
- [x] T008 Implement `RecursiveTextChunker` in `rag/chunker.py`
- [x] T009 Add unit tests in `tests/test_chunker.py` and verify Phase 1 milestone

## Phase 2: From-Scratch Vector Store
- [x] T010 Implement `OllamaEmbeddingClient` with L2 normalization in `rag/embeddings.py`
- [x] T011 Implement `NumPyVectorStore` (`.npz` + `.json`) in `rag/vector_store.py`
- [x] T012 Add unit tests in `tests/test_vector_store.py` and verify Phase 2 milestone

## Phase 3: BM25 & Hybrid Search (RRF)
- [x] T013 Implement from-scratch `BM25Index` in `rag/bm25.py`
- [x] T014 Implement `HybridRetriever` (`vector`, `bm25`, `hybrid` RRF) in `rag/retriever.py`
- [x] T015 Add unit tests in `tests/test_retriever.py` and verify Phase 3 milestone

## Phase 4: Grounded Generation & Inline Citations
- [x] T016 Implement grounded citation prompt builder in `rag/prompt.py`
- [x] T017 Implement async streaming `OllamaGenerator` in `rag/generator.py`
- [x] T018 Implement `RAGPipeline` orchestrator in `rag/pipeline.py` and verify Phase 4 milestone

## Phase 5: FastAPI Backend & Web UI with Retrieval Inspector
- [x] T019 Implement FastAPI REST + SSE backend in `backend/main.py`
- [x] T020 Build Web UI (`frontend/index.html`, `frontend/css/style.css`, `frontend/js/app.js`) with Retrieval Inspector
- [x] T021 Verify full-stack flow in Playwright browser (zero console errors, citations, mode toggle)

## Phase 6: Evaluation Harness & GitHub Polish
- [x] T022 Create evaluation corpus & `eval/dataset.json` (15–25 Q&A pairs)
- [x] T023 Implement `eval/benchmark.py` (Recall@5, MRR, latency) and run benchmarks
- [x] T024 Capture live UI screenshot into `docs/screenshots/localrag-ui.png`
- [x] T025 Write portfolio-grade `README.md` with architecture diagram, screenshot, and benchmark table
