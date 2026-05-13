# RAG Assessment - Semantic Retrieval & Vector Search

The project implements a local RAG (Retrieval-Augmented Generation) pipeline that takes in a text dataset, generates embeddings, and runs two different retrieval strategies against each other. The main question it tries to answer is: do we get better results if we rewrite a user's query with an AI model before searching? Spoiler - it does, and the benchmark report shows by exactly how much.

---

## Project Structure

```
rag-assessment/
├── dataset.py              # 10 technical knowledge-base paragraphs
├── embeddings.py           # Embedding generation (local LSA + mocked Vertex AI)
├── storage.py              # FAISS vector store with cosine similarity
├── retrieval.py            # Strategy A (raw) & Strategy B (AI-enhanced)
├── pipeline.py             # RAGPipeline orchestration class
├── benchmark.py            # Runs 3-query benchmark, outputs JSON + Markdown
├── tests/
│   └── test_pipeline.py    # 36 Pytest tests with mocked GCP SDK
└── retrieval_benchmark.md  # Strategy A vs B comparison report
```

---

## Setup

```bash
pip install faiss-cpu scikit-learn numpy pytest
python benchmark.py        # Run the benchmark
pytest tests/ -v           # Run the test suite
```

---

## About the Dataset

The knowledge base in `dataset.py` consists of 10 technical paragraphs covering topics like autoscaling, load balancing, data consistency, caching, security, and fault tolerance. These paragraphs were generated using AI (Claude) and are intentionally written to resemble the kind of internal system documentation you'd find in a real distributed platform - detailed enough to be meaningful, but self-contained enough to work without any external dependencies.

The topics were chosen to make the benchmark queries genuinely interesting: each query has one clearly correct chunk it should surface, plus several plausible-but-wrong chunks that a weaker retrieval strategy might accidentally rank higher. That makes the Strategy A vs B comparison meaningful rather than trivial.

---

## Similarity Metric: Cosine vs Euclidean

The short answer: cosine similarity cares about the *direction* of a vector, not its length. For text, that's almost always what you want.

When you embed two passages that discuss the same topic, their vectors point in roughly the same direction in the embedding space - regardless of how long those passages are. Cosine similarity captures that directly. Euclidean distance, on the other hand, measures the literal gap between the tips of two vectors, which means a longer passage (with a larger-magnitude vector) will appear "further away" from a shorter one even if they're talking about exactly the same thing.

Formally:

```
cosine_similarity(A, B) = (A · B) / (‖A‖ × ‖B‖)
```

| Property | Cosine | Euclidean |
|---|---|---|
| Magnitude invariant | ✅ Yes | ❌ No |
| Range | [-1, 1] | [0, ∞) |
| Best for | Semantic text similarity | Physical / spatial distance |
| Sensitive to document length | No | Yes |

In practice, all vectors in this project are L2-normalised before going into FAISS's `IndexFlatIP`. When vectors are unit-normalised, inner product and cosine similarity are mathematically identical, so the scores you get back sit cleanly in [0, 1] and are directly interpretable.

---

## Retrieval Strategies

### Strategy A - Raw Vector Search

The user's query is embedded as-is and searched against the vector store. No preprocessing, no rewriting - whatever the user typed becomes the query vector. This is the baseline, and it works reasonably well for clear, specific queries.

### Strategy B - AI-Enhanced Retrieval (Query Expansion)

Before embedding anything, the query gets passed to a `GenerativeModel` (mocked here, but a real Gemini call in production) which rewrites it into a dense list of domain-specific keywords, synonyms, and related technical terms. That expanded text is then embedded and searched.

The intuition is that a natural-language question like *"How does the system handle peak load?"* sits in a slightly different part of embedding space than the actual documentation that answers it, which is full of terms like *autoscaling, CPU utilisation, pre-warming, horizontal scaling*. Query expansion bridges that gap.

**All three benchmark queries saw Strategy B produce a higher top-1 similarity score**, with improvements ranging from +0.03 to +0.13. See `retrieval_benchmark.md` for the full breakdown.

---

## Mocking the GCP SDK

Since this runs locally without a GCP project, both Vertex AI models are mocked using `unittest.mock.MagicMock`. The mocks are designed to mirror the real SDK interface exactly, so the swap to production is minimal - just remove the mock and import from `vertexai`.

```python
# TextEmbeddingModel mock - backed by the real local LSA embeddings
MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
    .get_embeddings(["text"]) → [obj with .values = np.ndarray]

# GenerativeModel mock - backed by a deterministic query expansion map
MockGenerativeModel.from_pretrained("gemini-1.5-flash")
    .generate_content(prompt) → obj with .text = str
```

---

## Production Migration: Vertex AI Vector Search (Matching Engine)

When this moves to GCP, the main changes are swapping out the local embedding pipeline and the FAISS store for their managed equivalents. The module boundaries are intentionally kept clean so each piece can be replaced independently.

| Step | Action |
|---|---|
| 1 | Swap the local LSA pipeline in `embeddings.py` for `TextEmbeddingModel.from_pretrained("textembedding-gecko@003")` |
| 2 | Create a Matching Engine index: `aiplatform.MatchingEngineIndex.create_tree_ah_index(dimensions=768, distance_measure_type="COSINE_DISTANCE")` |
| 3 | Batch-upsert embeddings via `index.upsert_datapoints(datapoints=[...])` |
| 4 | Deploy to an endpoint: `index.deploy(index_endpoint=endpoint, deployed_index_id="rag_index")` |
| 5 | Replace `VectorStore.search()` calls with `endpoint.find_neighbors(deployed_index_id="rag_index", queries=[vector], num_neighbors=k)` |
| 6 | Store chunk text in Firestore or BigTable, keyed by the same IDs that `find_neighbors` returns |
| 7 | Replace `MockGenerativeModel` with a live `GenerativeModel("gemini-1.5-flash").generate_content(prompt)` call for query expansion |

---

## Test Coverage

36 tests, all passing. They cover the full pipeline from raw embedding through to both retrieval strategies, including explicit assertions that the mocked GCP SDK behaves the way the real one would.

```
TestEmbeddings           - shape, dtype, normalisation, mock interface
TestVectorStore          - CRUD, search ordering, relevance, edge cases
TestStrategyA            - top-k count, relevance, no expansion leakage
TestStrategyB            - expansion present, differs from raw, relevance
TestMockGenerativeModel  - interface, known/unknown queries, call assertion
TestRAGPipeline          - ingest, pre-ingest guard, both strategies
```