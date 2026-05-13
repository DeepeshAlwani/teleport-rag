"""
tests/test_pipeline.py
----------------------
Pytest suite covering:
  - Embedding generation (real + mocked Vertex AI)
  - VectorStore ingestion and search
  - Strategy A retrieval
  - Strategy B retrieval + query expansion
  - MockGenerativeModel behaviour
  - Full pipeline integration
"""

from __future__ import annotations

import sys
import os

# Ensure project root is on path when running from the tests/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from embeddings import embed_text, embed_batch, MockTextEmbeddingModel, EMBEDDING_DIM
from storage import VectorStore
from retrieval import expand_query, strategy_a, strategy_b, MockGenerativeModel
from pipeline import RAGPipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def small_chunks() -> list[tuple[str, str]]:
    return [
        ("c1", "Autoscaling handles peak load by adding nodes when CPU exceeds 70%."),
        ("c2", "MVCC and Write-Ahead Log ensure data consistency across replicas."),
        ("c3", "Circuit breakers prevent cascading failures in the service mesh."),
        ("c4", "Redis caching reduces database pressure during high traffic."),
        ("c5", "mTLS and OAuth 2.0 secure inter-service and external communication."),
    ]


@pytest.fixture()
def populated_store(small_chunks) -> VectorStore:
    store = VectorStore(dim=EMBEDDING_DIM)
    texts = [t for _, t in small_chunks]
    embeddings = embed_batch(texts)
    store.add_chunks(small_chunks, embeddings)
    return store


@pytest.fixture()
def ingested_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline()
    pipeline.ingest()
    return pipeline


# ---------------------------------------------------------------------------
# Embeddings tests
# ---------------------------------------------------------------------------

class TestEmbeddings:
    def test_embed_text_shape(self):
        vec = embed_text("test sentence")
        assert vec.shape == (EMBEDDING_DIM,), f"Expected ({EMBEDDING_DIM},), got {vec.shape}"

    def test_embed_text_is_normalised(self):
        vec = embed_text("some text to embed")
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 1e-5, f"Vector not unit-normalised; norm={norm}"

    def test_embed_text_dtype(self):
        vec = embed_text("hello world")
        assert vec.dtype == np.float32

    def test_embed_batch_shape(self):
        texts = ["first sentence", "second sentence", "third sentence"]
        matrix = embed_batch(texts)
        assert matrix.shape == (3, EMBEDDING_DIM)

    def test_embed_batch_all_normalised(self):
        # Use corpus-vocabulary words so TF-IDF produces non-zero vectors
        texts = [
            "autoscaling handles peak load traffic",
            "data consistency replication write-ahead log",
            "circuit breaker fault tolerance resilience",
        ]
        matrix = embed_batch(texts)
        norms = np.linalg.norm(matrix, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_different_texts_produce_different_embeddings(self):
        v1 = embed_text("load balancing and autoscaling")
        v2 = embed_text("data encryption and certificates")
        assert not np.allclose(v1, v2), "Semantically different texts should differ"

    # --- Mocked Vertex AI TextEmbeddingModel ---

    def test_mock_text_embedding_model_interface(self):
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        results = model.get_embeddings(["sample text"])
        assert len(results) == 1
        assert hasattr(results[0], "values")

    def test_mock_text_embedding_model_returns_correct_dim(self):
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        results = model.get_embeddings(["sample text"])
        assert results[0].values.shape == (EMBEDDING_DIM,)

    def test_mock_text_embedding_model_batch(self):
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        results = model.get_embeddings(["text one", "text two", "text three"])
        assert len(results) == 3


# ---------------------------------------------------------------------------
# VectorStore tests
# ---------------------------------------------------------------------------

class TestVectorStore:
    def test_empty_store_length(self):
        store = VectorStore(dim=EMBEDDING_DIM)
        assert len(store) == 0

    def test_add_chunks_updates_length(self, small_chunks):
        store = VectorStore(dim=EMBEDDING_DIM)
        texts = [t for _, t in small_chunks]
        embeddings = embed_batch(texts)
        store.add_chunks(small_chunks, embeddings)
        assert len(store) == len(small_chunks)

    def test_search_returns_top_k(self, populated_store):
        query_vec = embed_text("scaling under high load")
        results = populated_store.search(query_vec, top_k=3)
        assert len(results) == 3

    def test_search_result_structure(self, populated_store):
        query_vec = embed_text("encryption")
        results = populated_store.search(query_vec, top_k=1)
        r = results[0]
        assert "rank" in r
        assert "chunk_id" in r
        assert "text" in r
        assert "score" in r

    def test_search_scores_between_0_and_1(self, populated_store):
        query_vec = embed_text("circuit breaker resilience")
        results = populated_store.search(query_vec, top_k=3)
        for r in results:
            assert -0.1 <= r["score"] <= 1.1, f"Unexpected score: {r['score']}"

    def test_search_ranks_are_ordered(self, populated_store):
        query_vec = embed_text("caching Redis database")
        results = populated_store.search(query_vec, top_k=3)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results not sorted by score"

    def test_top_result_is_semantically_relevant(self, populated_store):
        """The top result for a peak-load query should be the autoscaling chunk."""
        query_vec = embed_text("CPU autoscaling peak traffic load")
        results = populated_store.search(query_vec, top_k=1)
        assert results[0]["chunk_id"] == "c1"

    def test_empty_store_raises_on_search(self):
        store = VectorStore(dim=EMBEDDING_DIM)
        with pytest.raises(RuntimeError, match="empty"):
            store.search(embed_text("anything"), top_k=1)

    def test_chunk_ids_preserved(self, small_chunks, populated_store):
        expected_ids = {cid for cid, _ in small_chunks}
        query_vec = embed_text("security authentication")
        results = populated_store.search(query_vec, top_k=5)
        returned_ids = {r["chunk_id"] for r in results}
        assert returned_ids.issubset(expected_ids)


# ---------------------------------------------------------------------------
# Retrieval / Strategy tests
# ---------------------------------------------------------------------------

class TestStrategyA:
    def test_returns_top_k_results(self, populated_store):
        results = strategy_a("peak load autoscaling", populated_store, top_k=3)
        assert len(results) == 3

    def test_top_result_relevant(self, populated_store):
        results = strategy_a("autoscaling CPU peak load", populated_store, top_k=1)
        assert results[0]["chunk_id"] == "c1"

    def test_result_has_no_expanded_query_key(self, populated_store):
        results = strategy_a("data consistency", populated_store, top_k=1)
        assert "expanded_query" not in results[0]


class TestStrategyB:
    def test_returns_top_k_results(self, populated_store):
        results = strategy_b("How does the system handle peak load?", populated_store, top_k=3)
        assert len(results) == 3

    def test_result_contains_expanded_query(self, populated_store):
        results = strategy_b("How does the system handle peak load?", populated_store, top_k=1)
        assert "expanded_query" in results[0]
        assert len(results[0]["expanded_query"]) > 0

    def test_expanded_query_differs_from_raw(self, populated_store):
        raw = "How does the system handle peak load?"
        results = strategy_b(raw, populated_store, top_k=1)
        assert results[0]["expanded_query"] != raw

    def test_strategy_b_top_result_relevant(self, populated_store):
        results = strategy_b("How does the system handle peak load?", populated_store, top_k=1)
        # After expansion, should still surface the autoscaling chunk
        assert results[0]["chunk_id"] == "c1"


# ---------------------------------------------------------------------------
# MockGenerativeModel tests
# ---------------------------------------------------------------------------

class TestMockGenerativeModel:
    def test_from_pretrained_returns_instance(self):
        instance = MockGenerativeModel.from_pretrained("gemini-1.5-flash")
        assert instance is not None

    def test_generate_content_returns_text_attribute(self):
        instance = MockGenerativeModel.from_pretrained("gemini-1.5-flash")
        prompt = "expand: How does the system handle peak load?"
        response = instance.generate_content(prompt)
        assert hasattr(response, "text")

    def test_expand_query_known_query(self):
        expanded = expand_query("How does the system handle peak load?")
        assert "autoscaling" in expanded.lower() or "scaling" in expanded.lower()

    def test_expand_query_unknown_falls_back(self):
        expanded = expand_query("What is the colour of the sky?")
        assert len(expanded) > 0  # should return something even for unknown queries

    @patch("retrieval._generative_instance")
    def test_expand_query_calls_generate_content(self, mock_instance):
        mock_instance.generate_content.return_value = MagicMock(text="mocked expansion")
        result = expand_query("some arbitrary query")
        mock_instance.generate_content.assert_called_once()
        assert result == "mocked expansion"


# ---------------------------------------------------------------------------
# Full pipeline integration tests
# ---------------------------------------------------------------------------

class TestRAGPipeline:
    def test_ingest_populates_store(self, ingested_pipeline):
        assert len(ingested_pipeline.store) == 10  # dataset has 10 chunks

    def test_query_before_ingest_raises(self):
        pipeline = RAGPipeline()
        with pytest.raises(RuntimeError, match="ingest"):
            pipeline.query_strategy_a("anything")

    def test_query_returns_both_strategies(self, ingested_pipeline):
        result = ingested_pipeline.query("How does the system handle peak load?")
        assert "strategy_a" in result
        assert "strategy_b" in result
        assert "query" in result

    def test_strategy_a_results_count(self, ingested_pipeline):
        results = ingested_pipeline.query_strategy_a("peak load", top_k=3)
        assert len(results) == 3

    def test_strategy_b_results_count(self, ingested_pipeline):
        results = ingested_pipeline.query_strategy_b("data consistency", top_k=3)
        assert len(results) == 3

    def test_pipeline_repr(self):
        pipeline = RAGPipeline()
        assert "not ingested" in repr(pipeline)
        pipeline.ingest()
        assert "ready" in repr(pipeline)