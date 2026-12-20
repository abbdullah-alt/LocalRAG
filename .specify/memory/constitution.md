# LocalRAG Constitution

## Mission
Build **LocalRAG**, a 100% local, transparent, hybrid Retrieval-Augmented Generation (RAG) engine from scratch in Python—without wrapping black-box frameworks—so every stage of retrieval and grounded generation is inspectable, testable, and educational.

## Non-Negotiable Engineering Principles

### 1. From-Scratch Core (No Black-Box RAG Frameworks)
- Do **not** depend on LangChain, LlamaIndex, ChromaDB, Pinecone, Qdrant, or FAISS.
- Implement recursive text chunking, L2-normalized NumPy vector search, BM25 lexical scoring, Reciprocal Rank Fusion (RRF), grounded citation prompt assembly, and streaming Ollama clients directly in `rag/`.

### 2. 100% Local & Privacy-First
- Zero external cloud LLM or embedding API keys.
- All embeddings (`nomic-embed-text`, 768-dim) and chat generation (`qwen2.5:3b`) run locally via Ollama on `http://localhost:11434`.
- Persist vector indices (`.npz`) and metadata (`.json`) locally under `data/`.

### 3. Tech Stack & Boundaries
- **Language:** Python 3.14+ with strict type annotations and `dataclasses`.
- **Core dependencies:** `numpy`, `pypdf`, `httpx`, `fastapi`, `uvicorn`, `python-multipart`, `pytest`.
- **Architecture layers:**
  - `rag/` — Pure Python/NumPy RAG engine (zero FastAPI or UI imports).
  - `backend/` — Thin FastAPI REST + SSE streaming layer wrapping `RAGPipeline`.
  - `frontend/` — Framework-free HTML/CSS/JS web app with live Retrieval Inspector.
  - `eval/` — Reproducible IR benchmark suite (Recall@5, MRR, latency).
  - `tests/` — Fast, deterministic unit tests (no live Ollama dependency required for unit tests).

### 4. Grounding & Observability First
- Every `SearchResult` must expose `vector_score`, `vector_rank`, `bm25_score`, `bm25_rank`, and `rrf_score`.
- Generation prompts must enforce inline `[1]`, `[2]` citations and explicit refusal when context lacks evidence (`temperature` 0.1–0.2).

### 5. Verification & Atomic Commits
- Every phase ends with a verifiable milestone check and passing `pytest` suite.
- Break all implementation work into small, logical, atomic commits.
