"""
retrieval.py
------------
Implements two retrieval strategies and the mocked Vertex AI GenerativeModel
used for query expansion in Strategy B.

Strategy A - Raw Vector Search
    Embed the user query directly and search the vector store.

Strategy B - AI-Enhanced Retrieval
    Pass the query through a (mocked) GenerativeModel that rewrites/expands it
    into a richer, embedding-friendly form, then embed and search.

In production the GenerativeModel call would be:
    from vertexai.generative_models import GenerativeModel
    model = GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(prompt)
    expanded = response.text
"""

from __future__ import annotations

from unittest.mock import MagicMock

from embeddings import embed_text
from storage import VectorStore


# ---------------------------------------------------------------------------
# Mocked Vertex AI GenerativeModel
# ---------------------------------------------------------------------------

# Query expansion map - simulates what a real LLM would produce.
# Keys are the raw user queries; values are the expanded versions optimised
# for embedding similarity search.
_EXPANSION_MAP: dict[str, str] = {
    "How does the system handle peak load?": (
        "autoscaling horizontal scaling peak traffic high load CPU utilisation "
        "request queue provisioning compute nodes pre-warming cold-start latency surge"
    ),
    "What mechanisms ensure data consistency?": (
        "MVCC write-ahead log WAL replication synchronous consistency read replicas "
        "availability zones replication lag strong consistency eventual consistency"
    ),
    "How is the system secured against failures?": (
        "circuit breaker bulkhead retry policy fault tolerance resilience service mesh "
        "fallback cascading failure isolation thread pool downstream dependency"
    ),
}

_DEFAULT_EXPANSION_SUFFIX = (
    " scalability reliability performance resilience availability fault-tolerance"
)


def _make_mock_generative_model() -> MagicMock:
    """
    Build a MagicMock that mirrors the vertexai GenerativeModel.generate_content API.

    Usage:
        model = MockGenerativeModel.from_pretrained("gemini-1.5-flash")
        response = model.generate_content("expand this query: ...")
        expanded_text = response.text
    """
    mock_model = MagicMock(name="GenerativeModel")

    def _generate_content(prompt: str, **_kwargs):
        # Extract the original query from the prompt (last line after the colon)
        raw_query = prompt.strip().split("\n")[-1].strip()
        expanded = _EXPANSION_MAP.get(raw_query, raw_query + _DEFAULT_EXPANSION_SUFFIX)
        response = MagicMock()
        response.text = expanded
        return response

    mock_instance = MagicMock(name="GenerativeModelInstance")
    mock_instance.generate_content.side_effect = _generate_content
    mock_model.from_pretrained.return_value = mock_instance
    return mock_model


MockGenerativeModel = _make_mock_generative_model()
_generative_instance = MockGenerativeModel.from_pretrained("gemini-1.5-flash")


# ---------------------------------------------------------------------------
# Query expansion helper
# ---------------------------------------------------------------------------

def expand_query(raw_query: str) -> str:
    """
    Use the mocked GenerativeModel to rewrite *raw_query* into a richer,
    embedding-friendly form.

    The prompt instructs the model to return only keywords and phrases - no
    full sentences - so that the resulting embedding captures a broad semantic
    neighbourhood rather than a single point.
    """
    prompt = (
        "You are a search query optimiser. "
        "Rewrite the following query as a dense list of relevant keywords, "
        "synonyms, and technical phrases that will improve semantic search recall. "
        "Return ONLY the expanded terms, no explanation.\n"
        f"{raw_query}"
    )
    response = _generative_instance.generate_content(prompt)
    return response.text


# ---------------------------------------------------------------------------
# Strategy A - Raw Vector Search
# ---------------------------------------------------------------------------

def strategy_a(query: str, store: VectorStore, top_k: int = 3) -> list[dict]:
    """
    Embed *query* directly and return the top-k matching chunks.

    This is the baseline approach: whatever the user types becomes the query
    vector with no preprocessing.
    """
    embedding = embed_text(query)
    results = store.search(embedding, top_k=top_k)
    return results


# ---------------------------------------------------------------------------
# Strategy B - AI-Enhanced Retrieval (Query Expansion)
# ---------------------------------------------------------------------------

def strategy_b(query: str, store: VectorStore, top_k: int = 3) -> list[dict]:
    """
    Expand *query* via the GenerativeModel, then embed the expanded text and
    return the top-k matching chunks.

    The expanded query typically contains more domain-specific terms, pulling
    the query vector closer to relevant chunks in the embedding space and
    improving recall for complex or ambiguous questions.
    """
    expanded = expand_query(query)
    embedding = embed_text(expanded)
    results = store.search(embedding, top_k=top_k)
    # Attach expansion metadata so the benchmark report can show it
    for r in results:
        r["expanded_query"] = expanded
    return results