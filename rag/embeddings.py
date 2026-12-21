"""Local Ollama embedding client with L2 vector normalization."""

from __future__ import annotations

import os
from typing import Sequence

import httpx
import numpy as np

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D vector or 2D matrix of row vectors to unit length.

    Zero-norm vectors are left as zeros instead of producing NaNs.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr / norm).astype(np.float32, copy=False)

    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        normalized = np.where(norms == 0.0, 0.0, arr / safe_norms)
        return normalized.astype(np.float32, copy=False)

    raise ValueError(f"Expected 1D or 2D array for l2_normalize, got {arr.ndim}D.")


class OllamaEmbeddingClient:
    """HTTP client for generating L2-normalized dense embeddings via local Ollama."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
        ).rstrip("/")
        self.model = model or os.getenv("LOCALRAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)
        self.timeout = timeout
        self._transport = transport

    def _build_client(self) -> httpx.Client:
        kwargs: dict = {"timeout": self.timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string into a 1D unit-normalized float32 vector."""
        with self._build_client() as client:
            return self._embed_single(client, text)

    def embed_batch(
        self, texts: Sequence[str], batch_size: int = 16
    ) -> np.ndarray:
        """Embed a sequence of texts into a 2D (N, D) unit-normalized float32 matrix."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        vectors: list[np.ndarray] = []
        with self._build_client() as client:
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                for item in batch:
                    vectors.append(self._embed_single(client, item))

        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        return l2_normalize(matrix)

    def _embed_single(self, client: httpx.Client, text: str) -> np.ndarray:
        response = client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
        )
        response.raise_for_status()
        payload = response.json()
        raw_vector = payload.get("embedding")
        if not raw_vector:
            raise RuntimeError(
                f"Ollama returned empty embedding for model '{self.model}'."
            )
        vec = np.asarray(raw_vector, dtype=np.float32)
        return l2_normalize(vec)
