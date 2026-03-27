# ADR-001: Milvus over Elasticsearch for Vector Search

**Status:** Accepted  
**Date:** 2024-01-15

## Context

EvalForge needs a vector store to persist and search dense embeddings produced by `sentence-transformers`. The two main candidates are Milvus (purpose-built vector database) and Elasticsearch (general-purpose search engine with vector support via kNN plugin).

Key requirements:
- Store 384-dimensional float32 vectors from `all-MiniLM-L6-v2`
- Perform approximate nearest-neighbour (ANN) search over millions of chunk embeddings
- Simple Python client API that integrates with `pymilvus`
- Horizontal scalability with acceptable operational overhead for a research/evaluation workload

## Decision

Use **Milvus 2.x** (standalone deployment) as the vector store.

## Consequences

**Positive:**
- Native ANN indexing (HNSW, IVF_FLAT) with significantly lower query latency than ES kNN for pure vector workloads
- `pymilvus` offers a clean, typed Python client with `MilvusClient` supporting collection management and batch inserts
- Standalone mode requires only a single container for development; scales to distributed mode for production
- Dimension parameter is a first-class config value (`dim: 384`), making it straightforward to swap embedding models

**Negative:**
- Elasticsearch could handle both keyword and vector search in a single index; Milvus is vector-only, requiring a separate text search layer if full-text retrieval is ever needed
- Milvus standalone requires etcd and MinIO in production distributed mode, adding operational complexity beyond a single container
- Smaller community and fewer hosted-cloud options compared to Elasticsearch
