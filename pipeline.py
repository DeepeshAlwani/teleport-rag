"""
pipeline.py
-----------
RAGPipeline - the single orchestration class that wires together:
  - Dataset ingestion
  - Embedding generation
  - Vector store population
  - Strategy A / B retrieval
"""

from __future__ import annotations

import numpy as np

from dataset import CHUNKS
from embeddings import embed_batch, EMBEDDING_DIM, embed_text
from storage import VectorStore
from retrieval import strategy_a, strategy_b


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Usage
    -----
    >>> pipeline = RAGPipeline()
    >>> pipeline.ingest()
    >>> results = pipeline.query("How does the system handle peak load?")
    """

    def __init__(self, chunks: list[tuple[str, str]] | None = None) -> None:
        self.chunks = chunks or CHUNKS
        self.store = VectorStore(dim=EMBEDDING_DIM)
        self._ingested = False

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self) -> None:
        """
        Embed every chunk in the dataset and load them into the vector store.
        Call this once before any queries.
        """
        texts = [text for _, text in self.chunks]
        embeddings: np.ndarray = embed_batch(texts)
        self.store.add_chunks(self.chunks, embeddings)
        self._ingested = True
        print(f"[RAGPipeline] Ingested {len(self.store)} chunks into vector store.")

    # ------------------------------------------------------------------
    # Query interface
    # ------------------------------------------------------------------

    def _check_ingested(self) -> None:
        if not self._ingested:
            raise RuntimeError("Call pipeline.ingest() before querying.")

    def query_strategy_a(self, query: str, top_k: int = 3) -> list[dict]:
        """Raw vector search - Strategy A."""
        self._check_ingested()
        return strategy_a(query, self.store, top_k=top_k)

    def query_strategy_b(self, query: str, top_k: int = 3) -> list[dict]:
        """AI-enhanced retrieval - Strategy B."""
        self._check_ingested()
        return strategy_b(query, self.store, top_k=top_k)

    def query(self, query: str, top_k: int = 3) -> dict:
        """Run both strategies and return a combined result dict."""
        return {
            "query": query,
            "strategy_a": self.query_strategy_a(query, top_k),
            "strategy_b": self.query_strategy_b(query, top_k),
        }

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "ready" if self._ingested else "not ingested"
        return f"RAGPipeline(chunks={len(self.chunks)}, store={status})"