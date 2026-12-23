# LocalRAG

A **100% local, from-scratch Hybrid Retrieval-Augmented Generation (RAG) engine** built in Python 3.14, Ollama, NumPy, FastAPI, and a framework-free Web UI with a live **Retrieval Inspector**.

Zero cloud API keys. Zero LangChain/LlamaIndex/vector-DB wrappers. Every core component—recursive chunking, L2-normalized NumPy cosine search, Okapi BM25, Reciprocal Rank Fusion (RRF), grounded inline-citation prompting, and SSE token streaming—is implemented transparently from scratch.

![LocalRAG Web UI and Live Retrieval Inspector](docs/screenshots/localrag-ui.png)

## Architecture

```
[Web UI + Retrieval Inspector]  <-- REST + SSE -->  [FastAPI Backend (backend/main.py)]
                                                              |
                                                     [RAGPipeline (rag/pipeline.py)]
                                                      /            |             \
                                    Ingestion & Chunker      HybridRetriever     Prompt & Generator
                                  (pypdf + RecursiveSplit) (NumPy Cosine + BM25   (Grounded [1] Citations
                                                               + RRF k=60)          + Ollama SSE Stream)
                                                                   |                       |
                                                         [vectors.npz + chunks.json]  [Ollama :11434]
```

## Key Features
- **Custom Recursive Chunker (`rag/chunker.py`)**: Splits along `\n\n` → `\n` → `. ` → ` ` → chars with word-aligned overlap and exact `doc_id` / `filename` / `page_number` provenance.
- **From-Scratch NumPy Vector Store (`rag/vector_store.py`)**: L2-normalized `float32` embeddings searched via a single matrix-vector dot product (`matrix @ query_vec`), persisted to `vectors.npz` + `chunks.json`.
- **From-Scratch Okapi BM25 + RRF (`rag/bm25.py`, `rag/retriever.py`)**: Preserves exact codes/identifiers (e.g., `ERR_4092`, `k1=1.5`) and fuses semantic + lexical ranks with `RRF(d) = 1/(60 + rank_v) + 1/(60 + rank_b)`.
- **Grounded Generation & Refusal (`rag/prompt.py`, `rag/generator.py`)**: Streams tokens asynchronously from `qwen2.5:3b` (`temperature=0.15`) with inline `[1]`, `[2]` citations and explicit refusal when evidence is absent.
- **Live Retrieval Inspector UI (`frontend/`)**: Drag-and-drop `.pdf`/`.md`/`.txt` upload, clickable `[1]` citation pills that highlight source chunks, Dark/Light themes, and real-time `Hybrid` / `Vector` / `BM25` + `Top-k` inspection.
- **File-by-File Learning Guide**: Read [docs/CODE_WALKTHROUGH.md](docs/CODE_WALKTHROUGH.md) for a plain-English explanation of every file in the repository.

## Benchmark Results (`eval/benchmark.py`)

Measured locally on 3 corpus documents (14 chunks) across 18 golden queries spanning semantic paraphrases, exact error codes (`ERR_4092`, `ERR_5104`, `ERR_6208`), and hybrid questions (`top_k=5`, `nomic-embed-text`):

| Retrieval Mode | Hits / 18 | Recall@5 | MRR | Avg Retrieval Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `vector` | 18 / 18 | **100.0%** | **0.9444** | 2126.33 ms |
| `bm25` | 17 / 18 | **94.4%** | **0.9444** | 0.03 ms |
| `hybrid` | 18 / 18 | **100.0%** | **0.9306** | 2126.88 ms |

> `bm25` runs purely in-memory in `0.03 ms`; `vector` and `hybrid` latency includes the local CPU Ollama HTTP embedding call for each query while the NumPy dot product itself runs in sub-millisecond time.

## Quick Start

### 1. Install Ollama & Pull Local Models
```powershell
winget install Ollama.Ollama
ollama pull nomic-embed-text
ollama pull qwen2.5:3b
```

### 2. Set Up Python Virtual Environment
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Verify Local Models (Smoke Test)
```powershell
.\.venv\Scripts\python.exe scripts\smoke_test_ollama.py
```

### 4. Launch LocalRAG Web App
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000), upload a `.pdf`, `.md`, or `.txt` file, and start asking grounded questions.

### 5. Run Tests & Evaluation Benchmark
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe eval\benchmark.py
```

## Project Structure
```text
LocalRAG/
├── rag/
│   ├── models.py          # Document, DocumentPage, Chunk, SearchResult, RAGResponse
│   ├── ingestion.py       # PDF (pypdf), Markdown, and TXT loaders + text cleaning
│   ├── chunker.py         # Custom recursive text chunker with word-aligned overlap
│   ├── embeddings.py      # Ollama /api/embeddings client + L2 normalization
│   ├── vector_store.py    # From-scratch NumPy cosine store (.npz + .json persistence)
│   ├── bm25.py            # From-scratch Okapi BM25 lexical search engine
│   ├── retriever.py       # Vector, BM25, and Hybrid RRF retriever
│   ├── prompt.py          # Grounded inline-citation prompt builder + refusal rule
│   ├── generator.py       # Async streaming Ollama /api/chat client
│   └── pipeline.py        # End-to-end RAGPipeline orchestrator
├── backend/main.py        # FastAPI REST + SSE streaming server
├── frontend/              # HTML/CSS/JS Chat UI + Live Retrieval Inspector
├── eval/                  # Corpus, 18-query dataset.json, and Recall@5/MRR benchmark
├── tests/                 # 24 deterministic unit & API tests
├── docs/
│   ├── CODE_WALKTHROUGH.md
│   └── screenshots/localrag-ui.png
├── scripts/               # Phase 0–4 verification & demo scripts
└── requirements.txt
```
