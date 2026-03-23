# EvalForge — Technical Specification

## Tech Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| ETL / Orchestration | Apache Airflow 2.x |
| Vector Store | Milvus 2.x |
| Document Source | MongoDB 6 |
| Metadata / Results DB | PostgreSQL 15 |
| Embedding Models | sentence-transformers (pluggable via config) |
| LLM Scoring | OpenAI API (LLM-as-judge) |
| CLI | Click |
| Config | PyYAML |
| Testing | pytest |
| Linting | ruff, black |

---

## Features

1. **ETL Ingestion Pipeline** — Pulls raw documents from MongoDB, applies chunking and metadata normalization, embeds chunks, and writes vectors to Milvus and metadata to Postgres. Checkpointing ensures idempotent reruns.

2. **Retrieval Experiment Runner** — Accepts a YAML experiment config (embedding model, chunk size, top-k, query set). Runs each variant against Milvus and logs full retrieval traces to Postgres.

3. **LLM Output Scorer** — Sends retrieved context + query to an LLM and scores responses on faithfulness, relevance, and completeness using rule-based heuristics and LLM-as-judge. Scores persisted to Postgres per run.

4. **Airflow DAG** — Chains ingestion → embedding → experiment sweep → scoring into a schedulable, parameterized workflow with task-level retries and failure alerting.

5. **Experiment Summary Reporter** — CLI command that queries Postgres and renders a markdown report comparing runs by metric, config dimension, and dataset slice.

---

## File / Folder Structure

```
evalforge/
├── dags/
│   └── evalforge_pipeline.py       # Airflow DAG: ingestion → embed → sweep → score
├── evalforge/
│   ├── ingestion.py                # MongoDB pull, chunking, dedup, checkpoint logic
│   ├── embeddings.py               # Embedding model wrapper; writes to Milvus
│   ├── experiment.py               # Experiment runner; reads YAML config, queries Milvus
│   ├── scorer.py                   # LLM-as-judge + heuristic scoring; writes to Postgres
│   ├── reporter.py                 # CLI reporter; queries Postgres, renders markdown
│   └── db.py                       # Postgres + MongoDB + Milvus connection helpers
├── config/
│   ├── experiment.yaml             # Default experiment config (model, chunk_size, top_k, queries)
│   └── storage.yaml                # Optional S3 cold-storage sink config
├── tests/
│   ├── test_ingestion.py
│   ├── test_experiment.py
│   └── test_scorer.py
├── docs/
│   └── decisions/
│       ├── adr-001-milvus-over-elasticsearch.md
│       ├── adr-002-airflow-over-kafka.md
│       ├── adr-003-cli-reporter-over-graphql.md
│       ├── adr-004-no-redis-cache.md
│       └── adr-005-airflow-over-lambda.md
├── Dockerfile
├── docker-compose.yml              # MongoDB, Postgres, Milvus, Airflow services
├── Jenkinsfile                     # CI: lint → test → docker build
├── .gitignore
├── requirements.txt
└── README.md
```

**Source file count: 6** (within ML/AI limit of 6–10)

---

## Dependencies

```
# requirements.txt
apache-airflow==2.9.1
pymongo==4.7
psycopg2-binary==2.9
pymilvus==2.4
sentence-transformers==3.0
openai==1.30
pyyaml==6.0
click==8.1
pytest==8.2
ruff==0.4
black==24.4
```

---

## How to Run

### 1. Start all services

```bash
docker-compose up -d
```

This starts MongoDB, PostgreSQL, Milvus, and Airflow (webserver + scheduler).

### 2. Run the ETL pipeline manually

```bash
python -m evalforge.ingestion --config config/experiment.yaml
```

### 3. Run an experiment sweep

```bash
python -m evalforge.experiment --config config/experiment.yaml
```

### 4. Score a run

```bash
python -m evalforge.scorer --run-id <run_id>
```

### 5. Generate a summary report

```bash
python -m evalforge.reporter --last 5 --output report.md
```

### 6. Trigger via Airflow

Open `http://localhost:8080`, enable the `evalforge_pipeline` DAG, and trigger a run with optional config overrides.

### 7. Run tests

```bash
pytest tests/
```

---

## ADRs (docs/decisions/)

| File | Decision |
|---|---|
| adr-001 | Milvus chosen over Elasticsearch for dense vector search |
| adr-002 | Airflow batch DAGs chosen over Kafka streaming |
| adr-003 | CLI reporter chosen over GraphQL API |
| adr-004 | No Redis cache — Milvus latency acceptable at experiment scale |
| adr-005 | Airflow chosen over AWS Lambda for scoring jobs |
