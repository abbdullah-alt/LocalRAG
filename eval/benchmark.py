"""Phase 6 Evaluation Harness: Recall@5, MRR, and retrieval latency across Vector, BM25, and Hybrid."""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.pipeline import RAGPipeline
from rag.retriever import RetrievalMode

CORPUS_DIR = ROOT / "eval" / "corpus"
DATASET_PATH = ROOT / "eval" / "dataset.json"
RESULTS_PATH = ROOT / "eval" / "results.json"


def is_relevant(chunk_filename: str, chunk_text: str, item: dict[str, Any]) -> bool:
    """Return True if a retrieved chunk matches the ground-truth file and key phrase."""
    if chunk_filename != item["expected_file"]:
        return False
    low_text = chunk_text.lower()
    return any(phrase.lower() in low_text for phrase in item["expected_any"])


def evaluate_mode(
    pipeline: RAGPipeline,
    dataset: list[dict[str, Any]],
    mode: RetrievalMode,
    top_k: int = 5,
) -> dict[str, Any]:
    hits = 0
    reciprocal_ranks: list[float] = []
    latencies_ms: list[float] = []

    for item in dataset:
        t0 = time.perf_counter()
        results, _ = pipeline.search(query=item["query"], mode=mode, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        first_hit_rank: int | None = None
        for rank, res in enumerate(results, start=1):
            if is_relevant(res.chunk.filename, res.chunk.text, item):
                first_hit_rank = rank
                break

        if first_hit_rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / first_hit_rank)
        else:
            reciprocal_ranks.append(0.0)

    total = len(dataset)
    recall_at_k = (hits / total) * 100.0 if total else 0.0
    mrr = statistics.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    avg_latency = statistics.mean(latencies_ms) if latencies_ms else 0.0

    return {
        "mode": mode,
        "queries": total,
        "hits": hits,
        "recall_at_5": round(recall_at_k, 2),
        "mrr": round(mrr, 4),
        "avg_latency_ms": round(avg_latency, 2),
    }


def main() -> None:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    corpus_files = sorted(CORPUS_DIR.glob("*.md"))
    if not corpus_files:
        raise RuntimeError(f"No corpus files found in {CORPUS_DIR}")

    with tempfile.TemporaryDirectory(prefix="localrag_eval_") as tmpdir:
        pipeline = RAGPipeline(
            index_dir=Path(tmpdir) / "index",
            chunk_size=360,
            chunk_overlap=60,
            auto_load=False,
        )
        total_chunks = 0
        for doc_path in corpus_files:
            meta = pipeline.ingest_file(doc_path)
            total_chunks += meta["num_chunks"]

        print(
            f"Indexed {len(corpus_files)} corpus docs ({total_chunks} chunks). "
            f"Evaluating {len(dataset)} golden queries (top_k=5)...\n"
        )

        # Warm up Ollama embedding model once so query latency is consistent
        pipeline.embedder.embed_text("warmup query")

        summary: list[dict[str, Any]] = []
        for mode in ("vector", "bm25", "hybrid"):
            metrics = evaluate_mode(pipeline, dataset, mode=mode, top_k=5)  # type: ignore[arg-type]
            summary.append(metrics)

    RESULTS_PATH.write_text(
        json.dumps(
            {
                "corpus_files": [p.name for p in corpus_files],
                "total_chunks": total_chunks,
                "num_queries": len(dataset),
                "top_k": 5,
                "results": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("| Retrieval Mode | Hits / 18 | Recall@5 | MRR | Avg Retrieval Latency (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for row in summary:
        print(
            f"| `{row['mode']}` | {row['hits']} / {row['queries']} | "
            f"**{row['recall_at_5']:.1f}%** | **{row['mrr']:.4f}** | {row['avg_latency_ms']:.2f} ms |"
        )
    print(f"\nSaved benchmark report to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
