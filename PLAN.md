# EvalForge — Implementation Plan

## Task 1: Environment Setup + Project Skeleton
**Depends on:** None
**Description:** Create the Python virtual environment, install all dependencies from requirements.txt, and scaffold the full directory structure (evalforge/, dags/, config/, tests/, docs/decisions/). Initialize `evalforge/__init__.py` and stub entry points so imports resolve.
**Deliverables:**
- `requirements.txt` (pinned deps)
- `evalforge/__init__.py`
- `config/experiment.yaml`, `config/storage.yaml` (template defaults)
- `.gitignore`
- Empty placeholder files for all source modules

---

## Task 2: Database Connection Helpers
**Depends on:** Task 1
**Description:** Implement `evalforge/db.py` with connection factory functions for all three data stores: PostgreSQL (via psycopg2), MongoDB (via pymongo), and Milvus (via pymilvus). Include schema-init helpers that create the Postgres tables (`runs`, `retrieval_traces`, `scores`) and the Milvus collection on first use. Load connection params from `config/storage.yaml`.
**Deliverables:**
- `evalforge/db.py` (get_postgres_conn, get_mongo_client, get_milvus_client, init_schema)
- `config/storage.yaml` (with host/port/db fields for each store)

---

## Task 3: ETL Ingestion + Embedding Pipeline
**Depends on:** Task 2
**Description:** Implement `evalforge/ingestion.py` to pull raw documents from MongoDB, apply configurable text chunking and metadata normalization, deduplicate via a checkpoint table in Postgres, and dispatch chunks to the embedding stage. Implement `evalforge/embeddings.py` as a pluggable wrapper around `sentence-transformers` that writes dense vectors to Milvus and records metadata in Postgres. Both modules must be runnable as CLI entry points using Click.
**Deliverables:**
- `evalforge/ingestion.py` (MongoDB pull, chunking, dedup, checkpoint, Click CLI)
- `evalforge/embeddings.py` (SentenceTransformer wrapper, Milvus write, Postgres metadata insert)

---

## Task 4: Experiment Runner + LLM Scorer
**Depends on:** Task 3
**Description:** Implement `evalforge/experiment.py` to read a YAML experiment config (embedding model, chunk_size, top_k, query set), enumerate parameter variants, query Milvus for each, and persist full retrieval traces to Postgres. Implement `evalforge/scorer.py` to retrieve traces for a given run_id, score each result on faithfulness/relevance/completeness using heuristic rules and the OpenAI LLM-as-judge pattern, and write scores back to Postgres. Both expose Click CLI entry points.
**Deliverables:**
- `evalforge/experiment.py` (YAML config parsing, Milvus sweep, trace logging)
- `evalforge/scorer.py` (heuristic + LLM-as-judge scoring, Postgres persistence)
- `config/experiment.yaml` (populated with real defaults)

---

## Task 5: Reporter, Airflow DAG, Tests + Docker
**Depends on:** Task 4
**Description:** Implement `evalforge/reporter.py` as a Click CLI command that queries Postgres run/score tables and renders a markdown comparison report. Author `dags/evalforge_pipeline.py` as a parameterized Airflow DAG chaining ingestion → embedding → experiment sweep → scoring with task-level retries and failure alerts. Write pytest unit tests covering ingestion chunking logic, experiment config parsing, and scorer heuristics. Add `Dockerfile`, `docker-compose.yml` (MongoDB, Postgres, Milvus, Airflow), and `Jenkinsfile` (lint → test → docker build).
**Deliverables:**
- `evalforge/reporter.py`
- `dags/evalforge_pipeline.py`
- `tests/test_ingestion.py`, `tests/test_experiment.py`, `tests/test_scorer.py`
- `Dockerfile`, `docker-compose.yml`, `Jenkinsfile`
- `docs/decisions/adr-001` through `adr-005`
- `README.md`
