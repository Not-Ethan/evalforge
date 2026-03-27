# ADR-004: No Redis Cache Layer

**Status:** Accepted  
**Date:** 2024-01-15

## Context

The retrieval path in EvalForge (encode query → search Milvus → return top-k chunks) runs once per query per experiment run. A Redis cache was considered to avoid re-encoding identical queries and re-searching Milvus when the same query appears across multiple runs.

## Decision

**Do not add a Redis cache layer** in the current implementation.

## Consequences

**Positive:**
- Milvus ANN search latency for a single 384-dim query is typically under 10ms on modern hardware — well within acceptable bounds for an offline evaluation workload
- Eliminating Redis removes a service dependency (one fewer container, no eviction policy tuning, no cache invalidation logic)
- Experiment runs are infrequent (daily schedule) and query sets are small (O(10) queries per run), making cache hit rates negligible
- All retrieval traces are persisted to Postgres; if latency becomes an issue, an in-memory dict cache can be added locally without infrastructure changes

**Negative:**
- If the query set grows to hundreds of queries and runs execute frequently, repeated Milvus searches for identical queries will incur unnecessary compute
- Without a cache, there is no mechanism to serve previously computed embeddings without re-encoding — adding one later will require schema changes to store pre-computed query vectors
