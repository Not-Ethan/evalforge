# EvalForge

## Concept

EvalForge is a RAG evaluation and retrieval benchmarking pipeline that ingests raw documents from MongoDB, transforms and chunks them through a Python ETL layer, indexes embeddings into Milvus, and runs systematic retrieval experiments across varying prompt templates, embedding models, and top-k configurations. Experiment results and scoring metrics are persisted to Postgres, enabling reproducible comparisons across runs. The entire system is containerized with Docker and orchestrated via Airflow DAGs, making it easy to trigger new experiment sweeps, inspect historical results, and share findings with stakeholders through structured JSON reports and markdown summaries.

## Why This Fits the Role

This project maps directly to the core responsibilities listed in the JD: Python-based ETL pipelines, data stored in MongoDB and Postgres, vector retrieval experiments using Milvus, model output scoring scripts, and Docker containerization with CI/CD integration. It demonstrates exactly what the team values — a deployed AI system (not a notebook) with a clear data pipeline story, documented architectural tradeoffs, and reproducible evaluation methodology. It shows the candidate can own the full loop from raw data ingestion to scored experiment output, which is precisely what a junior AI engineer on this team would do from day one.

## Key Features

1. **Configurable ETL Ingestion Pipeline** — A Python pipeline that pulls raw document records from MongoDB, applies pluggable transformation steps (chunking strategies, metadata normalization, deduplication), and writes processed chunks with embeddings to both Milvus (vectors) and Postgres (metadata + lineage). Handles partial failures with checkpointing so reruns are safe and idempotent.

2. **Retrieval Experiment Runner** — A script-driven framework that accepts a YAML experiment config specifying embedding model, chunk size, top-k, and a query set. Runs each configuration against the Milvus index, collects retrieved chunks, and logs the full retrieval trace to Postgres. Designed so a new experiment variant is a one-line config change, not a code change.

3. **LLM Output Scorer** — Passes retrieved context + query to an LLM and scores responses across multiple metrics (faithfulness, relevance, answer completeness) using both rule-based heuristics and an LLM-as-judge pattern. Scores are stored per-run in Postgres alongside the config that produced them, enabling cross-run comparison queries.

4. **Airflow DAG Orchestration** — A DAG that chains ingestion → embedding → experiment sweep → scoring into a single schedulable workflow. Supports parameterized runs so different document corpora or experiment configs can be triggered without modifying DAG code. Includes task-level retries and email alerting on failure.

5. **Experiment Summary Reporter** — A CLI command that queries Postgres experiment history and renders a markdown report comparing runs by metric, config dimension, and dataset slice. Output is designed to be pasted directly into a PoC summary or stakeholder update — matching the documentation and communication expectations of the role.

## Keyword Coverage Report

### Tier 1 — Core Architecture
| Keyword | Justification |
|---|---|
| Python | Primary language for all pipeline, scoring, and CLI code |
| MongoDB | Source system for raw document ingestion in the ETL pipeline |
| Postgres | Stores experiment metadata, scoring results, and retrieval traces |
| Milvus | Vector index for all retrieval experiments; central to the RAG evaluation loop |
| ETL / data pipeline | The ingestion-transform-embed flow is the architectural backbone of the project |
| RAG / LLM evaluation | The experiment runner and scorer are the core deliverable demonstrating AI evaluation skills |

### Tier 2 — Surface Integration
| Keyword | File / Artifact |
|---|---|
| Docker | `Dockerfile` + `docker-compose.yml` spinning up Mongo, Postgres, Milvus, Airflow |
| CI/CD (Jenkins) | `Jenkinsfile` running lint, tests, and Docker build on push |
| Airflow | `dags/evalforge_pipeline.py` — the orchestration DAG |
| S3 | `config/storage.yaml` referencing S3 as optional cold-storage sink for raw docs |
| Git | `.gitignore`, branching strategy documented in README |

### Tier 3 — Documentation Only (ADRs)
| Keyword | ADR Topic |
|---|---|
| Elasticsearch | ADR: considered as alternative to Milvus for retrieval; rejected because Milvus is purpose-built for dense vector search and the team already uses it |
| Kafka | ADR: considered for streaming ingestion; rejected in favor of batch Airflow DAGs given experiment cadence doesn't require real-time throughput |
| GraphQL / GraphiQL | ADR: considered for exposing experiment results via API; deferred — CLI reporter is sufficient for internal use and avoids premature productization |
| Redis | ADR: considered for caching embedding lookups; not implemented — Milvus query latency is acceptable at experiment scale |
| Serverless (Lambda) | ADR: considered for running scoring jobs; rejected because Airflow provides better retry semantics, observability, and local reproducibility |

### Not Covered
| Keyword | Reason |
|---|---|
| HTML/CSS/JS | Frontend contributions are described as lightweight and occasional in the JD; no UI is built here — the reporter CLI is the interface, which is more appropriate for a data/AI pipeline project |
| Apps Script | Scripting utility mentioned once in JD; not relevant to a standalone portfolio project |
| Slack integration | Mentioned in JD as async communication practice, not a technical skill to demonstrate in a project |
