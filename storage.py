"""
storage.py
----------
Lightweight vector store backed by FAISS (IndexFlatIP).

Cosine similarity is used because it measures the *direction* of vectors
rather than their magnitude, which makes it far more robust for semantic
text similarity - two passages about the same topic will point in the same
direction in embedding space regardless of their length.

Euclidean distance (L2) penalises magnitude differences, so a longer but
semantically identical passage could rank lower than a shorter one. For
NLP retrieval tasks cosine is the standard choice.

Production migration note
-------------------------
Replace this class with Vertex AI Matching Engine (Vector Search):
  1. Create an Index via `aiplatform.MatchingEngineIndex.create_tree_ah_index()`
     with dimensions=384 and distanceMeasureType="COSINE_DISTANCE".
  2. Deploy the index to a `MatchingEngineIndexEndpoint`.
  3. Call `endpoint.find_neighbors(deployed_index_id=..., queries=[vector], num_neighbors=k)`
     instead of `self.index.search(...)`.
  4. Keep the same chunk ID → text mapping in Cloud Firestore or BigTable.
"""

from __future__ import annotations

import numpy as np
import faiss


class VectorStore:
    """
    Stores text chunks and their embeddings; supports cosine-similarity search.

    Parameters
    ----------
    dim : int
        Dimensionality of the embeddings (384 for all-MiniLM-L6-v2).
    """

    def __init__(self, dim: int = 384) -> None:
        # IndexFlatIP computes inner-product (= cosine similarity when vectors
        # are L2-normalised, which embed_text / embed_batch already guarantee).
        self.index = faiss.IndexFlatIP(dim)
        self.chunk_ids: list[str] = []
        self.chunk_texts: list[str] = []
        self.dim = dim

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[tuple[str, str]], embeddings: np.ndarray) -> None:
        """
        Add chunks to the store.

        Parameters
        ----------
        chunks : list of (chunk_id, text) tuples
        embeddings : (N, dim) float32 array - must already be L2-normalised
        """
        assert len(chunks) == embeddings.shape[0], "chunks and embeddings must align"
        # Defensive normalisation in case caller skips it
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        for chunk_id, text in chunks:
            self.chunk_ids.append(chunk_id)
            self.chunk_texts.append(text)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self, query_embedding: np.ndarray, top_k: int = 3
    ) -> list[dict]:
        """
        Return the top-k most similar chunks for a query embedding.

        Parameters
        ----------
        query_embedding : 1-D float32 array
        top_k : number of results to return

        Returns
        -------
        list of dicts with keys: chunk_id, text, score (cosine similarity)
        """
        if self.index.ntotal == 0:
            raise RuntimeError("VectorStore is empty - call add_chunks() first.")

        q = query_embedding.astype("float32").reshape(1, -1)
        faiss.normalize_L2(q)

        scores, indices = self.index.search(q, top_k)
        results = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0])):
            if idx == -1:
                continue  # FAISS returns -1 when fewer results than top_k exist
            results.append(
                {
                    "rank": rank + 1,
                    "chunk_id": self.chunk_ids[idx],
                    "text": self.chunk_texts[idx],
                    "score": float(score),
                }
            )
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.index.ntotal

    def __repr__(self) -> str:
        return f"VectorStore(dim={self.dim}, chunks={len(self)})"