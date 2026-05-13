"""
embeddings.py
-------------
Handles embedding generation using a local TF-IDF + SVD pipeline that
simulates the behaviour of Vertex AI's textembedding-gecko model.

Why TF-IDF + SVD (LSA)?
  - Runs fully offline with no external downloads.
  - Produces dense, semantically-meaningful vectors via Latent Semantic
    Analysis - the same mathematical foundation used before neural embeddings.
  - In production this module is swapped for:
      from vertexai.language_models import TextEmbeddingModel
      model = TextEmbeddingModel.from_pretrained("textembedding-gecko@003")
"""

from __future__ import annotations

import numpy as np
from unittest.mock import MagicMock
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from dataset import CHUNKS  # used to fit the vocabulary

# ---------------------------------------------------------------------------
# Build and fit the local embedding pipeline on the corpus
# ---------------------------------------------------------------------------

def _build_embedding_pipeline(chunks: list[tuple[str, str]]) -> tuple[Pipeline, int]:
    corpus = [text for _, text in chunks]
    # TruncatedSVD components must be < min(n_samples, n_features).
    # We target 64 components but cap at corpus_size - 1.
    n_components = min(64, len(corpus) - 1)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams
            min_df=1,
            sublinear_tf=True,
        )),
        ("svd",  TruncatedSVD(n_components=n_components, random_state=42)),
        ("norm", Normalizer(norm="l2")),
    ])
    pipe.fit(corpus)
    return pipe, n_components


_EMBEDDING_PIPELINE, EMBEDDING_DIM = _build_embedding_pipeline(CHUNKS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def embed_text(text: str) -> np.ndarray:
    """Return a normalised EMBEDDING_DIM-d vector for *text*."""
    vector = _EMBEDDING_PIPELINE.transform([text])[0]
    return vector.astype("float32")


def embed_batch(texts: list[str]) -> np.ndarray:
    """Return a (N, EMBEDDING_DIM) matrix of normalised embeddings."""
    matrix = _EMBEDDING_PIPELINE.transform(texts)
    return matrix.astype("float32")


# ---------------------------------------------------------------------------
# Mocked Vertex AI TextEmbeddingModel
# ---------------------------------------------------------------------------

def _make_mock_text_embedding_model() -> MagicMock:
    """
    Build a MagicMock that mirrors the vertexai TextEmbeddingModel API.

    Usage (mirrors real Vertex AI SDK):
        model = MockTextEmbeddingModel.from_pretrained("textembedding-gecko@003")
        embeddings = model.get_embeddings(["some text"])
        vector = embeddings[0].values   # np.ndarray
    """
    mock_model = MagicMock(name="TextEmbeddingModel")

    def _get_embeddings(texts: list[str], **_kwargs):
        results = []
        for t in texts:
            embedding_obj = MagicMock()
            embedding_obj.values = embed_text(t)   # backed by local LSA pipeline
            results.append(embedding_obj)
        return results

    mock_instance = MagicMock(name="TextEmbeddingModelInstance")
    mock_instance.get_embeddings.side_effect = _get_embeddings
    mock_model.from_pretrained.return_value = mock_instance
    return mock_model


# Public mock - import this in tests or wherever GCP SDK is needed
MockTextEmbeddingModel = _make_mock_text_embedding_model()