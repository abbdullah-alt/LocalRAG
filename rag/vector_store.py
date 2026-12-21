"""From-scratch NumPy vector store using L2-normalized cosine similarity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rag.embeddings import l2_normalize
from rag.models import Chunk, SearchResult

VECTORS_FILENAME = "vectors.npz"
METADATA_FILENAME = "chunks.json"


class NumPyVectorStore:
    """In-memory and disk-persisted dense vector index backed by pure NumPy.

    Every stored vector is L2-normalized to unit length so cosine similarity
    across all N chunks reduces to a single matrix-vector dot product:
        scores = self._vectors @ query_vector
    """

    def __init__(self) -> None:
        self._vectors: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def dim(self) -> int:
        if self._vectors is None or self._vectors.size == 0:
            return 0
        return int(self._vectors.shape[1])

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def add_chunks(
        self, chunks: Sequence[Chunk], embeddings: np.ndarray
    ) -> None:
        """Append chunks and their corresponding embeddings to the store."""
        chunk_list = list(chunks)
        if not chunk_list:
            return

        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim == 1 and len(chunk_list) == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings array (N, D), got shape {matrix.shape}."
            )
        if matrix.shape[0] != len(chunk_list):
            raise ValueError(
                f"Mismatch between chunks ({len(chunk_list)}) and embeddings ({matrix.shape[0]})."
            )

        normalized = l2_normalize(matrix)
        if self._vectors is None or self._vectors.size == 0:
            self._vectors = normalized
        else:
            if normalized.shape[1] != self._vectors.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch: store has {self._vectors.shape[1]}, "
                    f"received {normalized.shape[1]}."
                )
            self._vectors = np.vstack([self._vectors, normalized])

        self._chunks.extend(chunk_list)

    def search(
        self, query_vector: np.ndarray, top_k: int = 5
    ) -> list[SearchResult]:
        """Return the top_k most semantically similar chunks by cosine similarity."""
        if top_k <= 0 or self._vectors is None or not self._chunks:
            return []

        q = l2_normalize(np.asarray(query_vector, dtype=np.float32).reshape(-1))
        if q.shape[0] != self._vectors.shape[1]:
            raise ValueError(
                f"Query vector dimension ({q.shape[0]}) does not match store ({self._vectors.shape[1]})."
            )
        if float(np.linalg.norm(q)) == 0.0:
            return []

        # Single matrix-vector dot product for cosine similarity on unit vectors
        scores = self._vectors @ q
        k = min(top_k, len(self._chunks))

        # Sort indices by descending similarity score
        ranked_indices = np.argsort(-scores)[:k]

        results: list[SearchResult] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            sim = float(scores[int(idx)])
            results.append(
                SearchResult(
                    chunk=self._chunks[int(idx)],
                    score=sim,
                    vector_score=sim,
                    vector_rank=rank,
                )
            )
        return results

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks and vectors belonging to ``doc_id``."""
        if not self._chunks:
            return 0

        keep_indices = [
            idx for idx, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id
        ]
        removed = len(self._chunks) - len(keep_indices)
        if removed == 0:
            return 0

        if not keep_indices:
            self._chunks = []
            self._vectors = None
        else:
            self._chunks = [self._chunks[i] for i in keep_indices]
            assert self._vectors is not None
            self._vectors = self._vectors[keep_indices]

        return removed

    def list_documents(self) -> list[dict[str, Any]]:
        """Summarize all currently indexed documents."""
        docs: dict[str, dict[str, Any]] = {}
        for chunk in self._chunks:
            entry = docs.get(chunk.doc_id)
            if entry is None:
                entry = {
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "chunk_count": 0,
                    "pages": set(),
                }
                docs[chunk.doc_id] = entry
            entry["chunk_count"] += 1
            entry["pages"].add(chunk.page_number)

        summary: list[dict[str, Any]] = []
        for entry in docs.values():
            summary.append(
                {
                    "doc_id": entry["doc_id"],
                    "filename": entry["filename"],
                    "chunk_count": entry["chunk_count"],
                    "num_pages": len(entry["pages"]),
                }
            )
        return summary

    def save(self, directory: str | Path) -> None:
        """Persist normalized vectors (.npz) and chunk metadata (.json) to disk."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        vectors_to_save = (
            self._vectors
            if self._vectors is not None
            else np.empty((0, 0), dtype=np.float32)
        )
        np.savez_compressed(dir_path / VECTORS_FILENAME, vectors=vectors_to_save)

        metadata = [chunk.to_dict() for chunk in self._chunks]
        (dir_path / METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> NumPyVectorStore:
        """Load a previously saved vector store from disk."""
        dir_path = Path(directory)
        vec_path = dir_path / VECTORS_FILENAME
        meta_path = dir_path / METADATA_FILENAME

        store = cls()
        if not vec_path.exists() or not meta_path.exists():
            return store

        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(item) for item in raw_meta]

        with np.load(vec_path) as data:
            vectors = np.asarray(data["vectors"], dtype=np.float32)

        if chunks and vectors.size > 0:
            store.add_chunks(chunks, vectors)

        return store
