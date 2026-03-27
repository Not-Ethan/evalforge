# ADR-002: Airflow Batch DAGs over Kafka Streaming

**Status:** Accepted  
**Date:** 2024-01-15

## Context

EvalForge's pipeline (ingest → embed → experiment → score) must be orchestrated reliably. Two architectural patterns were considered:

1. **Apache Airflow** — task-graph-based batch scheduler with a DAG abstraction, retry logic, and a web UI for monitoring
2. **Apache Kafka** — distributed event-streaming platform enabling continuous, low-latency processing of document events

## Decision

Use **Apache Airflow 2.x** with a daily-scheduled DAG (`evalforge_pipeline`).

## Consequences

**Positive:**
- RAG evaluation is an inherently batch workload: documents are processed in bulk, experiments are run over a fixed query set, and scores are aggregated per run. Airflow's DAG model fits this exactly
- Built-in retry logic (`retries=3`, `retry_delay=5min`) and email alerting on failure with zero additional infrastructure
- The Airflow web UI provides task-level status, logs, and manual re-trigger — critical for debugging evaluation runs
- Lighter operational footprint: Airflow + a Postgres metadata DB vs. a Kafka cluster (ZooKeeper or KRaft, brokers, Schema Registry)

**Negative:**
- Airflow cannot react to new documents in real-time; a daily schedule means up to 24-hour lag between document ingestion and evaluation results
- Kafka would enable event-driven triggering (embed immediately when a document lands in MongoDB), but EvalForge does not require sub-minute latency
- Long-running DAG runs (large document sets) block subsequent scheduled runs without careful concurrency configuration
