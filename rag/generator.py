"""Async streaming Ollama chat generator for grounded RAG answers."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from typing import Sequence

import httpx

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_CHAT_MODEL = "qwen2.5:3b"


class OllamaGenerator:
    """Async streaming client for Ollama's /api/chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float = 0.15,
        timeout: float = 120.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
        ).rstrip("/")
        self.model = model or os.getenv("LOCALRAG_CHAT_MODEL", DEFAULT_CHAT_MODEL)
        self.temperature = temperature
        self.timeout = timeout
        self._transport = transport

    def _build_client(self) -> httpx.AsyncClient:
        kwargs: dict = {"timeout": self.timeout}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.AsyncClient(**kwargs)

    async def stream_chat(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental text tokens streamed from Ollama /api/chat."""
        payload = {
            "model": self.model,
            "messages": list(messages),
            "stream": True,
            "options": {
                "temperature": (
                    self.temperature if temperature is None else temperature
                )
            },
        }
        async with self._build_client() as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    token = data.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break

    async def generate(
        self,
        messages: Sequence[dict[str, str]],
        temperature: float | None = None,
    ) -> str:
        """Collect all streamed tokens into a single completed answer string."""
        parts: list[str] = []
        async for token in self.stream_chat(messages, temperature=temperature):
            parts.append(token)
        return "".join(parts).strip()
