"""Grounded citation prompt builder with context budget control."""

from __future__ import annotations

from typing import Sequence

from rag.models import SearchResult

REFUSAL_MESSAGE = "I couldn't find this in your uploaded documents."

GROUNDED_SYSTEM_PROMPT = (
    "You are LocalRAG, a strict, factual research assistant.\n"
    "Follow these rules without exception:\n"
    "1. Answer ONLY using the numbered evidence blocks provided in the Context.\n"
    "2. Cite supporting evidence inline using square brackets like [1] or [1][2].\n"
    "3. Never invent facts, numbers, or external knowledge not present in the Context.\n"
    f'4. If the Context does not contain enough information to answer the question, reply ONLY with: "{REFUSAL_MESSAGE}"\n'
    "5. Keep answers concise, accurate, and directly tied to the cited evidence."
)


def format_context_blocks(
    results: Sequence[SearchResult],
    max_context_chars: int = 6000,
) -> tuple[str, list[SearchResult]]:
    """Format retrieved chunks as numbered evidence blocks within a character budget."""
    blocks: list[str] = []
    included: list[SearchResult] = []
    used_chars = 0

    for idx, res in enumerate(results, start=1):
        header = f"[{idx}] {res.chunk.filename} (p. {res.chunk.page_number}):\n"
        body = res.chunk.text.strip()
        block = f"{header}{body}"

        if blocks and used_chars + len(block) + 2 > max_context_chars:
            break
        if not blocks and len(block) > max_context_chars:
            block = block[:max_context_chars]

        blocks.append(block)
        included.append(res)
        used_chars += len(block) + 2

    return "\n\n".join(blocks), included


def build_chat_messages(
    query: str,
    results: Sequence[SearchResult],
    max_context_chars: int = 6000,
) -> tuple[list[dict[str, str]], list[SearchResult]]:
    """Build Ollama /api/chat messages with grounded system instructions and context."""
    context_text, used_sources = format_context_blocks(
        results, max_context_chars=max_context_chars
    )
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {query.strip()}\n\n"
        "Answer (with inline [1], [2] citations):"
    )
    messages = [
        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return messages, used_sources
