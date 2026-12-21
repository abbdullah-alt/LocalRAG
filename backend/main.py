"""FastAPI REST + Server-Sent Events (SSE) backend for LocalRAG."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline
from rag.retriever import RetrievalMode

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT_DIR / "frontend"
DEFAULT_INDEX_DIR = Path(os.getenv("LOCALRAG_INDEX_DIR", str(ROOT_DIR / "data" / "index")))


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create a configured FastAPI application wrapping a RAGPipeline instance."""
    rag_pipeline = pipeline or RAGPipeline(index_dir=DEFAULT_INDEX_DIR)

    app = FastAPI(
        title="LocalRAG API",
        description="100% local hybrid Retrieval-Augmented Generation engine.",
        version="1.0.0",
    )
    app.state.pipeline = rag_pipeline

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docs = rag_pipeline.list_documents()
        return {
            "status": "ok",
            "documents": len(docs),
            "chunks": rag_pipeline.vector_store.size,
            "embed_model": getattr(rag_pipeline.embedder, "model", "custom"),
            "chat_model": getattr(rag_pipeline.generator, "model", "custom"),
        }

    @app.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        docs = rag_pipeline.list_documents()
        return {
            "documents": docs,
            "total_documents": len(docs),
            "total_chunks": rag_pipeline.vector_store.size,
        }

    @app.post("/api/upload", status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            meta = rag_pipeline.ingest_bytes(filename=file.filename, data=raw)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed to index document (is Ollama running?): {exc}",
            ) from exc
        return meta

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str) -> dict[str, Any]:
        removed = rag_pipeline.delete_document(doc_id)
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": True, "doc_id": doc_id, "removed_chunks": removed}

    @app.post("/api/search")
    def search_chunks(payload: SearchRequest) -> dict[str, Any]:
        mode: RetrievalMode = payload.mode
        try:
            results, retrieval_ms = rag_pipeline.search(
                query=payload.query,
                mode=mode,
                top_k=payload.top_k,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Retrieval failed: {exc}",
            ) from exc

        return {
            "query": payload.query,
            "mode": mode,
            "top_k": payload.top_k,
            "retrieval_ms": round(retrieval_ms, 2),
            "results": [r.to_dict() for r in results],
        }

    @app.post("/api/chat")
    async def chat_stream(payload: ChatRequest) -> StreamingResponse:
        mode: RetrievalMode = payload.mode

        async def event_generator():
            try:
                async for event in rag_pipeline.stream_answer(
                    query=payload.query,
                    mode=mode,
                    top_k=payload.top_k,
                ):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                err_payload = {"type": "error", "message": str(exc)}
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Mount static frontend assets when present
    css_dir = FRONTEND_DIR / "css"
    js_dir = FRONTEND_DIR / "js"
    if css_dir.exists():
        app.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
    if js_dir.exists():
        app.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

    @app.get("/")
    def serve_index() -> FileResponse:
        index_html = FRONTEND_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_html))

    return app


app = create_app()
