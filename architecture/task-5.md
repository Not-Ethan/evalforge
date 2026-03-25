# Task 5: Reporter, Airflow DAG, Tests + Docker

## System Overview

Task 5 completes the EvalForge system by adding the three remaining layers: the CLI reporter that queries Postgres and renders a human-readable markdown comparison of experiment runs; the Airflow DAG that chains all four pipeline stages into a schedulable workflow; and the Docker/CI infrastructure (Dockerfile, docker-compose.yml, Jenkinsfile) that packages the entire system. It also authors the five ADR documents and the README. The reporter is the primary user-facing artifact — it synthesises all prior pipeline work into a shareable summary.

## Files to Implement

### `evalforge/reporter.py`

**Responsibilities:**
- Query Postgres `runs`, `retrieval_traces`, and `scores` tables to produce per-run summaries
- Aggregate scores per run (mean faithfulness, relevance, completeness)
- Render a markdown table comparing the last N runs side-by-side
- Expose a Click CLI entry point with `--last` and `--output` options

**Public Interface:**
```python
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional
import click

@dataclass
class RunSummary:
    run_id: str
    embedding_model: str
    chunk_size: int
    top_k: int
    query_count: int
    avg_faithfulness: float
    avg_relevance: float
    avg_completeness: float
    created_at: datetime

def fetch_run_summaries(pg_conn, last_n: int = 5) -> List[RunSummary]:
    """
    Query Postgres for the last `last_n` runs joined with their mean scores.
    Returns list of RunSummary sorted by created_at descending.
    """
    ...

def render_markdown_report(summaries: List[RunSummary]) -> str:
    """
    Render a markdown string with:
    - A title header
    - A summary table (run_id | model | chunk_size | top_k | faithfulness | relevance | completeness)
    - A best-run callout (highest avg_faithfulness)
    Returns the complete markdown string.
    """
    ...

@click.command()
@click.option("--last", default=5, show_default=True, help="Number of recent runs to include")
@click.option("--output", default=None, help="Output file path (default: print to stdout)")
def cli(last: int, output: Optional[str]) -> None:
    """CLI entry point: generate experiment summary report."""
    ...

if __name__ == "__main__":
    cli()
```

**Dependencies:**
- `psycopg2-binary`
- `click`
- `evalforge.db` (get_postgres_conn)

**Example Usage:**
```python
from evalforge.reporter import render_markdown_report, RunSummary
from datetime import datetime

summaries = [
    RunSummary("run-1", "all-MiniLM-L6-v2", 512, 5, 10, 0.82, 0.78, 0.75, datetime.now()),
]
md = render_markdown_report(summaries)
assert "# EvalForge" in md
assert "run-1" in md
assert "|" in md  # markdown table
```

---

### `dags/evalforge_pipeline.py`

**Responsibilities:**
- Define a parameterized Airflow DAG with id `evalforge_pipeline`
- Chain four tasks: `ingest_documents` → `embed_chunks` → `run_experiment` → `score_results`
- Each task uses `BashOperator` or `PythonOperator` calling the CLI entry points
- Configure task-level retries (3 retries, 5-minute delay) and email alerting on failure
- Accept `config_path` as a DAG-level param with a sensible default

**Public Interface:**
```python
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pendulum

default_args = {
    "owner": "evalforge",
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["alerts@evalforge.local"],
}

with DAG(
    dag_id="evalforge_pipeline",
    default_args=default_args,
    schedule_interval="@daily",
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    catchup=False,
    params={"config_path": "config/experiment.yaml"},
) as dag:
    ingest_documents: BashOperator = ...
    embed_chunks: BashOperator = ...
    run_experiment_task: BashOperator = ...
    score_results: BashOperator = ...

    ingest_documents >> embed_chunks >> run_experiment_task >> score_results
```

**Dependencies:**
- `apache-airflow`
- All four CLI modules must be importable inside the Airflow worker container

---

### `Dockerfile`

**Responsibilities:**
- Build from `python:3.11-slim`
- Copy `requirements.txt` and install dependencies
- Copy the `evalforge/` package and config files
- Set `PYTHONPATH` so `evalforge.*` imports work
- Default CMD: `pytest tests/`

**Key directives:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONPATH=/app
CMD ["pytest", "tests/", "-v"]
```

---

### `docker-compose.yml`

**Responsibilities:**
- Define services: `mongodb`, `postgres`, `milvus` (standalone), `airflow-webserver`, `airflow-scheduler`, `evalforge-app`
- Use cross-platform images (linux/amd64 compatible, no ARM-only images)
- Wire environment variables for all connection parameters
- Mount `config/` and `dags/` into the Airflow containers

---

### `Jenkinsfile`

**Responsibilities:**
- Define three stages: `Lint`, `Test`, `Docker Build`
- Lint stage: run `ruff check evalforge/` and `black --check evalforge/`
- Test stage: run `pytest tests/ -v --tb=short`
- Docker Build stage: run `docker build -t evalforge:latest .`

---

### `tests/test_ingestion.py`, `tests/test_experiment.py`, `tests/test_scorer.py`

**Responsibilities:**
- Implement all unit tests documented in task-3 and task-4 architecture contracts
- Use `pytest` fixtures for mock clients
- All tests must PASS on correct implementations and FAIL on stubs (functions returning `None`/`[]`)

---

### `docs/decisions/adr-001` through `adr-005`

Five markdown ADR files documenting technology choices per SPEC.md:
- `adr-001-milvus-over-elasticsearch.md`
- `adr-002-airflow-over-kafka.md`
- `adr-003-cli-reporter-over-graphql.md`
- `adr-004-no-redis-cache.md`
- `adr-005-airflow-over-lambda.md`

Each ADR follows the format: Status / Context / Decision / Consequences.

---

### `README.md`

**Responsibilities:**
- Document project overview, architecture diagram (ASCII), quick-start steps (docker-compose up → run pipeline)
- Document all CLI commands with example invocations
- Reference ADRs and link to `docs/decisions/`

## Dependency Contracts (Read-Only)

### From task-2: `evalforge/db.py`

```python
def get_postgres_conn(config_path: str = "config/storage.yaml") -> psycopg2.extensions.connection: ...
```

### From task-3: `evalforge/ingestion.py`

```python
@dataclass
class DocumentChunk:
    doc_id: str
    chunk_index: int
    text: str
    metadata: dict

def run_ingestion(config_path: str = "config/experiment.yaml") -> List[DocumentChunk]: ...
```

### From task-3: `evalforge/embeddings.py`

```python
def run_embedding(chunks: List[DocumentChunk], config_path: str, run_id: str | None) -> None: ...
```

### From task-4: `evalforge/experiment.py`

```python
@dataclass
class ExperimentConfig:
    embedding_model: str
    chunk_size: int
    top_k: int
    queries: List[str]
    run_id: str

@dataclass
class RetrievalTrace:
    run_id: str
    query: str
    retrieved_chunks: List[dict]
    similarity_scores: List[float]
    config: ExperimentConfig

def run_experiment(config_path: str = "config/experiment.yaml") -> List[RetrievalTrace]: ...
```

### From task-4: `evalforge/scorer.py`

```python
@dataclass
class Score:
    run_id: str
    query: str
    faithfulness: float
    relevance: float
    completeness: float
    method: str

def score_run(run_id: str, use_llm: bool = True) -> List[Score]: ...
```

## Test Expectations

### Unit Tests — `reporter.py`

- [ ] `test_render_markdown_report_contains_header`: Output of `render_markdown_report([...])` contains `"# EvalForge"` or `"## Experiment"`
- [ ] `test_render_markdown_report_contains_run_id`: Each run_id from the input summaries appears in the output string
- [ ] `test_render_markdown_report_table_format`: Output contains `"|"` characters (markdown table)
- [ ] `test_render_markdown_report_empty_input`: Given `[]`, returns a non-empty string (e.g. "No runs found") without raising
- [ ] `test_render_markdown_report_best_run_callout`: Given 2 runs with different avg_faithfulness, the one with higher score is mentioned as best
- [ ] `test_fetch_run_summaries_returns_summaries`: Given mock cursor returning 2 rows of run data, returns list of 2 `RunSummary` objects
- [ ] `test_fetch_run_summaries_sorted_desc`: Returned summaries are ordered newest first (mock cursor returns rows in desired order)
- [ ] `test_fetch_run_summaries_maps_fields`: `RunSummary.embedding_model` and `RunSummary.top_k` are populated from the mocked Postgres row

### Unit Tests — `dags/evalforge_pipeline.py`

- [ ] `test_dag_loads_without_error`: `from dags.evalforge_pipeline import dag` does not raise an ImportError or AirflowException
- [ ] `test_dag_id`: `dag.dag_id == "evalforge_pipeline"`
- [ ] `test_dag_has_four_tasks`: `len(dag.tasks) == 4`
- [ ] `test_dag_task_order`: Tasks are linked in order: `ingest_documents → embed_chunks → run_experiment_task → score_results` (check `.downstream_task_ids`)
- [ ] `test_dag_retries_configured`: Each task has `retries == 3`

### Test Data Requirements

- `render_markdown_report` tests: construct `RunSummary` objects inline with `datetime.now()`
- `fetch_run_summaries` tests: mock pg_conn cursor returning tuples in the expected column order
- DAG tests: import the DAG module directly; use `pytest` fixture to set required Airflow env vars (`AIRFLOW__CORE__UNIT_TEST_MODE=True`)

### Mocking Requirements

- `psycopg2` cursor for reporter tests: mock `.fetchall()` returning list of tuples matching query column order
- `evalforge.db.get_postgres_conn` → mock at module level for reporter CLI tests
- Airflow DAG tests: set `AIRFLOW__CORE__UNIT_TEST_MODE=True` via `monkeypatch.setenv`; no DB mocking needed for structural tests
