"""From-scratch Okapi BM25 lexical search engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

from rag.models import Chunk, SearchResult

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for",
        "from", "has", "have", "in", "into", "is", "it", "its", "of",
        "on", "or", "that", "the", "their", "this", "to", "was", "were",
        "will", "with",
    }
)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lowercase and extract alphanumeric/underscore tokens (preserving codes like ERR_4092)."""
    tokens = TOKEN_PATTERN.findall(text.lower())
    if remove_stopwords:
        return [tok for tok in tokens if tok not in ENGLISH_STOPWORDS]
    return tokens


class BM25Index:
    """In-memory Okapi BM25 index implemented from scratch.

    Parameters:
        k1: Controls term-frequency saturation (typical default: 1.5).
        b:  Controls document-length normalization (typical default: 0.75).
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = False,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be non-negative.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0.")

        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords

        self._chunks: list[Chunk] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Add chunks and update corpus BM25 statistics."""
        chunk_list = list(chunks)
        if not chunk_list:
            return

        for chunk in chunk_list:
            tokens = tokenize(chunk.text, remove_stopwords=self.remove_stopwords)
            tf = Counter(tokens)
            self._chunks.append(chunk)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        self._recompute_avgdl()

    def rebuild(self, chunks: Sequence[Chunk]) -> None:
        """Replace the entire BM25 index with ``chunks``."""
        self._chunks = []
        self._doc_term_freqs = []
        self._doc_lengths = []
        self._doc_freqs = Counter()
        self._avgdl = 0.0
        self.add_chunks(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to ``doc_id`` and rebuild statistics."""
        remaining = [c for c in self._chunks if c.doc_id != doc_id]
        removed = len(self._chunks) - len(remaining)
        if removed > 0:
            self.rebuild(remaining)
        return removed

    def _recompute_avgdl(self) -> None:
        if not self._doc_lengths:
            self._avgdl = 0.0
        else:
            self._avgdl = sum(self._doc_lengths) / len(self._doc_lengths)

    def idf(self, term: str) -> float:
        """Compute non-negative Robertson-Sparck Jones IDF for a term."""
        n = len(self._chunks)
        if n == 0:
            return 0.0
        df = self._doc_freqs.get(term, 0)
        return math.log(((n - df + 0.5) / (df + 0.5)) + 1.0)

    def score_document(self, query_tokens: Sequence[str], doc_idx: int) -> float:
        """Compute Okapi BM25 score for a single indexed chunk."""
        if not query_tokens or self._avgdl == 0.0:
            return 0.0

        tf_map = self._doc_term_freqs[doc_idx]
        dl = self._doc_lengths[doc_idx]
        if dl == 0:
            return 0.0

        score = 0.0
        norm_factor = 1.0 - self.b + self.b * (dl / self._avgdl)
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            term_idf = self.idf(term)
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * norm_factor
            score += term_idf * (numerator / denominator)
        return score

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return up to ``top_k`` chunks with positive BM25 scores, sorted descending."""
        if top_k <= 0 or not self._chunks:
            return []

        query_tokens = tokenize(query, remove_stopwords=self.remove_stopwords)
        if not query_tokens:
            return []

        scored: list[tuple[float, int]] = []
        for idx in range(len(self._chunks)):
            s = self.score_document(query_tokens, idx)
            if s > 0.0:
                scored.append((s, idx))

        # Sort by score descending, break ties deterministically by chunk index
        scored.sort(key=lambda item: (-item[0], item[1]))

        results: list[SearchResult] = []
        for rank, (bm25_score, idx) in enumerate(scored[:top_k], start=1):
            results.append(
                SearchResult(
                    chunk=self._chunks[idx],
                    score=bm25_score,
                    bm25_score=bm25_score,
                    bm25_rank=rank,
                )
            )
        return results
