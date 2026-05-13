# Retrieval Benchmark: Strategy A vs Strategy B

**Generated:** 2026-05-12 13:38:10  
**Model:** all-MiniLM-L6-v2 (local TF-IDF + SVD surrogate)  
**Index:** FAISS IndexFlatIP (cosine via inner product)  
**Top-K:** 3

---

## Why Cosine Similarity?

Cosine measures *angle* between vectors, ignoring magnitude. For text
this is perfect: two semantically similar passages should point in the same
direction in embedding space, even if one's longer. Using Euclidean distance
would penalise longer texts unfairly - a longer but identical passage would
actually rank *worse* because its magnitude differs. That's the opposite of
what we want for semantic retrieval.

Cosine normalises by vector length, so only the direction matters.

---

## Query 1: *How does the system handle peak load?*

**Expanded terms fed to embedding model (Strategy B):**  
> autoscaling horizontal scaling peak traffic high load CPU utilization request queue provisioning compute nodes pre-warming cold-start latency surge

| Strat | Rank | Chunk ID | Score | Bar | Preview |
|-------|------|----------|-------|-----|---------|
| **A** | 1 | `chunk_00` | 0.9625 | `███████████████████░` | The platform employs a horizontal autoscaling strategy to handle peak load conditions. When CPU utilisation exceeds 70% … |
| **A** | 2 | `chunk_05` | 0.2070 | `████░░░░░░░░░░░░░░░░` | Resilience is achieved through a combination of circuit breakers, bulkheads, and retry policies implemented via a servic… |
| **A** | 3 | `chunk_08` | 0.2029 | `████░░░░░░░░░░░░░░░░` | The continuous delivery pipeline runs automated integration and load tests on every pull request. A deployment is only p… |
| **B** | 1 | `chunk_00` | 0.9946 | `████████████████████` | The platform employs a horizontal autoscaling strategy to handle peak load conditions. When CPU utilisation exceeds 70% … |
| **B** | 2 | `chunk_08` | 0.1192 | `██░░░░░░░░░░░░░░░░░░` | The continuous delivery pipeline runs automated integration and load tests on every pull request. A deployment is only p… |
| **B** | 3 | `chunk_01` | 0.0890 | `██░░░░░░░░░░░░░░░░░░` | Traffic distribution across service replicas is handled by a Layer-7 load balancer configured with least-connections rou… |

**Top-1 score difference (B − A):** `+0.0321` → Winner: **B (expanded)**

---

## Query 2: *What mechanisms ensure data consistency?*

**Expanded terms fed to embedding model (Strategy B):**  
> MVCC write-ahead log WAL replication synchronous consistency read replicas availability zones replication lag strong consistency eventual consistency

| Strat | Rank | Chunk ID | Score | Bar | Preview |
|-------|------|----------|-------|-----|---------|
| **A** | 1 | `chunk_02` | 0.9401 | `███████████████████░` | Data consistency is enforced through a multi-version concurrency control (MVCC) model. All write operations are first co… |
| **A** | 2 | `chunk_09` | 0.4355 | `█████████░░░░░░░░░░░` | Persistent storage uses a tiered approach: hot data resides on NVMe SSDs with sub-millisecond read latency, warm data is… |
| **A** | 3 | `chunk_04` | 0.1162 | `██░░░░░░░░░░░░░░░░░░` | All inter-service communication is encrypted with mutual TLS (mTLS) using automatically rotated certificates issued by a… |
| **B** | 1 | `chunk_02` | 0.9976 | `████████████████████` | Data consistency is enforced through a multi-version concurrency control (MVCC) model. All write operations are first co… |
| **B** | 2 | `chunk_01` | 0.1784 | `████░░░░░░░░░░░░░░░░` | Traffic distribution across service replicas is handled by a Layer-7 load balancer configured with least-connections rou… |
| **B** | 3 | `chunk_04` | 0.1628 | `███░░░░░░░░░░░░░░░░░` | All inter-service communication is encrypted with mutual TLS (mTLS) using automatically rotated certificates issued by a… |

**Top-1 score difference (B − A):** `+0.0575` → Winner: **B (expanded)**

---

## Query 3: *How is the system secured against failures?*

**Expanded terms fed to embedding model (Strategy B):**  
> circuit breaker bulkhead retry policy fault tolerance resilience service mesh fallback cascading failure isolation thread pool downstream dependency

| Strat | Rank | Chunk ID | Score | Bar | Preview |
|-------|------|----------|-------|-----|---------|
| **A** | 1 | `chunk_05` | 0.8684 | `█████████████████░░░` | Resilience is achieved through a combination of circuit breakers, bulkheads, and retry policies implemented via a servic… |
| **A** | 2 | `chunk_08` | 0.3591 | `███████░░░░░░░░░░░░░` | The continuous delivery pipeline runs automated integration and load tests on every pull request. A deployment is only p… |
| **A** | 3 | `chunk_03` | 0.3391 | `███████░░░░░░░░░░░░░` | A two-tier caching architecture reduces database pressure during high-throughput periods. An in-process LRU cache (max 5… |
| **B** | 1 | `chunk_05` | 0.9973 | `████████████████████` | Resilience is achieved through a combination of circuit breakers, bulkheads, and retry policies implemented via a servic… |
| **B** | 2 | `chunk_04` | 0.1841 | `████░░░░░░░░░░░░░░░░` | All inter-service communication is encrypted with mutual TLS (mTLS) using automatically rotated certificates issued by a… |
| **B** | 3 | `chunk_01` | 0.1695 | `███░░░░░░░░░░░░░░░░░` | Traffic distribution across service replicas is handled by a Layer-7 load balancer configured with least-connections rou… |

**Top-1 score difference (B − A):** `+0.1289` → Winner: **B (expanded)**

---

## If We Move to Vertex AI (Real GCP)

Rough migration path:

1. **Replace local embedder** with `TextEmbeddingModel.from_pretrained('textembedding-gecko@003')`
2. **Swap FAISS for Matching Engine:**
   - Create a `MatchingEngineIndex` with `distanceMeasureType='COSINE_DISTANCE'`
   - Deploy to an `IndexEndpoint`
3. **Replace VectorStore.search()** with `endpoint.find_neighbors(...)`
4. **Chunk storage:** Keep chunk data in Firestore or BigTable, keyed by ID
5. **Query expansion:** Replace mock with real `GenerativeModel('gemini-1.5-flash')` call
6. **Add error handling** for quota exhaustion, network timeouts, etc.

Biggest gotcha: Vector normalization might behave differently between
local and Vertex AI embeddings. Always verify with a sanity check query.
