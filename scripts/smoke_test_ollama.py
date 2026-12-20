"""Phase 0 milestone smoke test for local Ollama embeddings and streamed generation."""

from __future__ import annotations

import json
import os
import sys

import httpx

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("LOCALRAG_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("LOCALRAG_CHAT_MODEL", "qwen2.5:3b")


def check_embeddings(client: httpx.Client) -> int:
    """Verify local embedding model returns a dense float vector."""
    resp = client.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": "LocalRAG runs 100% locally with Ollama."},
    )
    resp.raise_for_status()
    data = resp.json()
    embedding = data.get("embedding", [])
    if not embedding or not all(isinstance(x, (int, float)) for x in embedding):
        raise RuntimeError(f"Invalid embedding response: {data}")
    print(f"[OK] Embedding model '{EMBED_MODEL}' returned {len(embedding)}-dim vector.")
    print(f"     First 5 values: {[round(v, 4) for v in embedding[:5]]}")
    return len(embedding)


def check_generation(client: httpx.Client) -> str:
    """Verify local generation model streams tokens over HTTP."""
    print(f"[..] Streaming from '{CHAT_MODEL}': ", end="", flush=True)
    chunks: list[str] = []
    with client.stream(
        "POST",
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": CHAT_MODEL,
            "prompt": "In one short sentence, what does Retrieval-Augmented Generation (RAG) do?",
            "stream": True,
            "options": {"temperature": 0.1},
        },
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            payload = json.loads(line)
            token = payload.get("response", "")
            if token:
                chunks.append(token)
                print(token, end="", flush=True)
            if payload.get("done"):
                break
    print()
    full_reply = "".join(chunks).strip()
    if not full_reply:
        raise RuntimeError("Generation returned empty response.")
    print(f"[OK] Streamed {len(chunks)} token chunks ({len(full_reply)} chars).")
    return full_reply


def main() -> int:
    try:
        with httpx.Client(timeout=120.0) as client:
            dim = check_embeddings(client)
            if dim != 768:
                print(f"[WARN] Expected 768-dim vector for {EMBED_MODEL}, got {dim}.")
            check_generation(client)
        print("\nPhase 0 Milestone PASSED: Local Ollama embeddings + streaming generation verified.")
        return 0
    except httpx.ConnectError:
        print(
            f"[ERROR] Could not connect to Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is installed and running (`ollama serve`).",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"[ERROR] Smoke test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
