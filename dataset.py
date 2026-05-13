"""
dataset.py
----------
The knowledge base: 10 technical paragraphs covering a distributed cloud platform.
These are the chunks that get ingested, embedded, and searched against.
"""

CHUNKS = [
    # 0 - Peak load / autoscaling
    (
        "chunk_00",
        "The platform employs a horizontal autoscaling strategy to handle peak load conditions. "
        "When CPU utilisation exceeds 70% or request queue depth surpasses 500 items, the "
        "orchestration layer provisions additional compute nodes within 90 seconds. A predictive "
        "model trained on historical traffic patterns pre-warms instances ahead of anticipated "
        "surges, ensuring zero cold-start latency during peak periods such as end-of-month "
        "billing runs or scheduled batch jobs."
    ),
    # 1 - Load balancing
    (
        "chunk_01",
        "Traffic distribution across service replicas is handled by a Layer-7 load balancer "
        "configured with least-connections routing. Health-check probes run every 10 seconds; "
        "any replica failing two consecutive checks is immediately drained and replaced. "
        "Weighted routing rules allow canary deployments to receive 5% of live traffic, "
        "enabling production validation before a full rollout."
    ),
    # 2 - Data consistency
    (
        "chunk_02",
        "Data consistency is enforced through a multi-version concurrency control (MVCC) model. "
        "All write operations are first committed to a Write-Ahead Log (WAL) replicated "
        "synchronously to at least two availability zones before an acknowledgement is returned "
        "to the client. Read replicas consume the WAL stream with a typical replication lag "
        "below 50 ms, guaranteeing strong read-after-write consistency for critical paths "
        "and eventual consistency for analytics workloads."
    ),
    # 3 - Caching
    (
        "chunk_03",
        "A two-tier caching architecture reduces database pressure during high-throughput "
        "periods. An in-process LRU cache (max 512 MB per pod) holds the hottest 10% of "
        "objects, while a distributed Redis cluster serves as the second tier with a default "
        "TTL of 300 seconds. Cache stampede is prevented via probabilistic early expiration: "
        "items are refreshed in the background when their remaining TTL drops below a "
        "jitter-randomised threshold."
    ),
    # 4 - Security
    (
        "chunk_04",
        "All inter-service communication is encrypted with mutual TLS (mTLS) using "
        "automatically rotated certificates issued by an internal Certificate Authority. "
        "External API endpoints are protected by an API gateway that enforces OAuth 2.0 "
        "token validation, rate limiting (1000 req/min per client), and input payload "
        "schema validation to prevent injection attacks. Secrets are stored in a dedicated "
        "vault and injected as ephemeral environment variables at pod startup."
    ),
    # 5 - Fault tolerance / resilience
    (
        "chunk_05",
        "Resilience is achieved through a combination of circuit breakers, bulkheads, and "
        "retry policies implemented via a service mesh sidecar. The circuit breaker opens "
        "after 5 consecutive failures within a 10-second window, redirecting traffic to a "
        "fallback response. Bulkheads isolate thread pools per downstream dependency so that "
        "a slow third-party API cannot exhaust shared worker threads and cascade into a "
        "full-system outage."
    ),
    # 6 - Observability
    (
        "chunk_06",
        "The observability stack consists of structured JSON logs shipped to a centralised "
        "log aggregation service, distributed traces captured with OpenTelemetry, and "
        "Prometheus metrics scraped every 15 seconds. Alerting rules trigger PagerDuty "
        "notifications when p99 latency exceeds 2 seconds for more than 3 consecutive "
        "minutes or when error rate climbs above 1%. Dashboards are auto-generated from "
        "service manifests, giving on-call engineers immediate visibility."
    ),
    # 7 - Database sharding
    (
        "chunk_07",
        "The primary datastore is sharded horizontally across 16 partitions using consistent "
        "hashing on the tenant identifier. This ensures an even key distribution and allows "
        "individual shards to be rebalanced without downtime. Cross-shard queries are "
        "executed by a scatter-gather coordinator that fans out requests in parallel and "
        "merges results. Shard metadata is stored in a strongly consistent etcd cluster "
        "consulted on every routing decision."
    ),
    # 8 - CI/CD and deployments
    (
        "chunk_08",
        "The continuous delivery pipeline runs automated integration and load tests on every "
        "pull request. A deployment is only promoted to production after passing a 15-minute "
        "soak test in a staging environment that mirrors production traffic at 20% scale. "
        "Blue-green deployment slots allow instant rollback: the previous revision remains "
        "live until the new revision has served traffic successfully for 10 minutes, after "
        "which the old slot is torn down."
    ),
    # 9 - Storage & backup
    (
        "chunk_09",
        "Persistent storage uses a tiered approach: hot data resides on NVMe SSDs with "
        "sub-millisecond read latency, warm data is migrated to HDD-backed volumes after "
        "30 days of inactivity, and cold data is archived to object storage with retrieval "
        "times of up to 12 hours. Nightly full snapshots and continuous incremental backups "
        "provide a Recovery Point Objective (RPO) of under 5 minutes and a Recovery Time "
        "Objective (RTO) of under 30 minutes."
    ),
]