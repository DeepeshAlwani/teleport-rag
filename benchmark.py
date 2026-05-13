
# benchmark.py
# ------------
# Runs Strategy A vs Strategy B for 3 complex queries and outputs:
#   1. A structured JSON comparison (printed to stdout)
#   2. A Markdown table written to retrieval_benchmark.md

# Run with:
#     python benchmark.py

from __future__ import annotations
import json
import textwrap
from datetime import datetime
from pathlib import Path
from pipeline import RAGPipeline


BENCHMARK_QUERIES = [
    "How does the system handle peak load?",
    "What mechanisms ensure data consistency?",
    "How is the system secured against failures?",
]

TOP_K = 3

def _wrap(text: str, width: int = 90) -> str:
    return textwrap.fill(text, width)


def _score_bar(score: float, width: int = 20) -> str:
    filled = round(score * width)
    return "█" * filled + "░" * (width - filled)


def run_benchmark(pipeline: RAGPipeline) -> list[dict]:
    """Run all queries through both strategies; return structured results."""
    results = []
    for query in BENCHMARK_QUERIES:
        a_results = pipeline.query_strategy_a(query, top_k=TOP_K)
        b_results = pipeline.query_strategy_b(query, top_k=TOP_K)
        results.append(
            {
                "query": query,
                "expanded_query": b_results[0].get("expanded_query", "") if b_results else "",
                "strategy_a": [
                    {
                        "rank": r["rank"],
                        "chunk_id": r["chunk_id"],
                        "score": round(r["score"], 4),
                        "text_preview": r["text"][:120] + "...",
                    }
                    for r in a_results
                ],
                "strategy_b": [
                    {
                        "rank": r["rank"],
                        "chunk_id": r["chunk_id"],
                        "score": round(r["score"], 4),
                        "text_preview": r["text"][:120] + "...",
                    }
                    for r in b_results
                ],
            }
        )
    return results

def _build_markdown(results: list[dict]) -> str:
    lines = []
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        "# Retrieval Benchmark: Strategy A vs Strategy B",
        "",
        f"**Generated:** {ts}  ",
        f"**Model:** all-MiniLM-L6-v2 (local) - simulates textembedding-gecko  ",
        f"**Vector store:** FAISS IndexFlatIP (cosine similarity)  ",
        f"**Top-K:** {TOP_K}",
        "",
        "---",
        "",
        "## Similarity Metric: Why Cosine?",
        "",
        "Cosine similarity measures the **angle** between two vectors, not their magnitude.",
        "This makes it ideal for text embeddings because semantically similar passages will",
        "point in the same direction in embedding space regardless of passage length.",
        "Euclidean distance penalises longer passages unfairly; cosine does not.",
        "",
        "---",
        "",
    ]

    for i, result in enumerate(results, 1):
        q = result["query"]
        expanded = result["expanded_query"]

        lines += [
            f"## Query {i}: *{q}*",
            "",
            f"**Expanded query (Strategy B input):**  ",
            f"> {expanded}",
            "",
        ]

        # Table header
        lines += [
            "| Strategy | Rank | Chunk | Score | Score Bar | Preview |",
            "|----------|------|-------|-------|-----------|---------|",
        ]

        for r in result["strategy_a"]:
            bar = _score_bar(r["score"])
            preview = r["text_preview"].replace("|", "\\|")
            lines.append(
                f"| **A** | {r['rank']} | `{r['chunk_id']}` | {r['score']:.4f} | `{bar}` | {preview} |"
            )

        for r in result["strategy_b"]:
            bar = _score_bar(r["score"])
            preview = r["text_preview"].replace("|", "\\|")
            lines.append(
                f"| **B** | {r['rank']} | `{r['chunk_id']}` | {r['score']:.4f} | `{bar}` | {preview} |"
            )

        # Score delta analysis
        top_a = result["strategy_a"][0]["score"] if result["strategy_a"] else 0
        top_b = result["strategy_b"][0]["score"] if result["strategy_b"] else 0
        delta = top_b - top_a
        winner = "B (AI-Enhanced)" if delta > 0 else "A (Raw)" if delta < 0 else "Tie"

        lines += [
            "",
            f"**Top-1 score delta (B - A):** `{delta:+.4f}` → Winner: **{winner}**",
            "",
            "---",
            "",
        ]

    # Vertex AI migration section
    lines += [
        "## Production Migration: Vertex AI Vector Search (Matching Engine)",
        "",
        "| Step | Action |",
        "|------|--------|",
        "| 1 | Replace `sentence-transformers` with `TextEmbeddingModel.from_pretrained('textembedding-gecko@003')` via the Vertex AI SDK |",
        "| 2 | Create a `MatchingEngineIndex` with `dimensions=768` (gecko output dim) and `distanceMeasureType='COSINE_DISTANCE'` |",
        "| 3 | Batch-upsert embeddings using `index.upsert_datapoints()` |",
        "| 4 | Deploy the index to a `MatchingEngineIndexEndpoint` |",
        "| 5 | Replace `VectorStore.search()` calls with `endpoint.find_neighbors(deployed_index_id=..., queries=[vector], num_neighbors=k)` |",
        "| 6 | Store chunk text in Firestore/BigTable keyed by the same IDs returned by `find_neighbors` |",
        "| 7 | Replace `MockGenerativeModel` with a live `GenerativeModel('gemini-1.5-flash')` call for query expansion |",
        "",
    ]

    return "\n".join(lines)

def main() -> None:
    print("=" * 70)
    print("  RAG Benchmark - Strategy A (Raw) vs Strategy B (AI-Enhanced)")
    print("=" * 70)

    # Build and ingest
    pipeline = RAGPipeline()
    pipeline.ingest()

    print(f"\nRunning {len(BENCHMARK_QUERIES)} queries × 2 strategies ...\n")
    results = run_benchmark(pipeline)

    # --- JSON output ---
    json_output = json.dumps(results, indent=2)
    print("─" * 70)
    print("JSON RESULTS")
    print("─" * 70)
    print(json_output)

    # --- Markdown report ---
    md_content = _build_markdown(results)
    md_path = Path(__file__).parent / "retrieval_benchmark.md"
    md_path.write_text(md_content, encoding="utf-8")

    print("\n" + "─" * 70)
    print(f"Markdown report written to: {md_path}")
    print("─" * 70)

    # --- Console summary table ---
    print("\nSUMMARY")
    print(f"{'Query':<48} {'Top-A':>7} {'Top-B':>7} {'Delta':>7} {'Winner'}")
    print("-" * 80)
    for r in results:
        top_a = r["strategy_a"][0]["score"] if r["strategy_a"] else 0
        top_b = r["strategy_b"][0]["score"] if r["strategy_b"] else 0
        delta = top_b - top_a
        winner = "B" if delta > 0 else "A" if delta < 0 else "-"
        q_short = r["query"][:46] + ".." if len(r["query"]) > 48 else r["query"]
        print(f"{q_short:<48} {top_a:>7.4f} {top_b:>7.4f} {delta:>+7.4f}  {winner}")


if __name__ == "__main__":
    main()