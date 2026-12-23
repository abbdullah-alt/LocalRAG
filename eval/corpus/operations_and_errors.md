# LocalRAG Operations, Persistence, and Error Reference

## Local Model Serving with Ollama
Ollama serves quantized open-source models locally over HTTP on http://localhost:11434 with zero external cloud API keys. LocalRAG pairs nomic-embed-text (274 MB) for embeddings with qwen2.5:3b (1.9 GB) for grounded chat streaming.

## Lightweight Disk Persistence
Instead of requiring an external vector database server, NumPyVectorStore saves unit-normalized float32 embeddings in a compressed vectors.npz archive alongside a human-readable chunks.json metadata file for instant startup reloads.

## FastAPI Server-Sent Events Streaming
The POST /api/chat endpoint streams JSON frames over text/event-stream with Cache-Control: no-cache and X-Accel-Buffering: no headers. The first frame emits retrieved sources and latency, followed by incremental token frames and a final done event.

## Environment Variables
Operators can override defaults using OLLAMA_BASE_URL for the Ollama host, LOCALRAG_EMBED_MODEL for the embedding model name, LOCALRAG_CHAT_MODEL for the chat model name, and LOCALRAG_INDEX_DIR for the on-disk persistence folder.

## Diagnostic Error Codes
Code ERR_4092 indicates a corrupted or unreadable .npz vector index header during startup load. Code ERR_5104 signals an embedding dimension mismatch between a newly loaded model and an existing persisted matrix. Code ERR_6208 means the local Ollama daemon on port 11434 refused the HTTP connection.
