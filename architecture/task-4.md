# Task 4: Experiment Runner + LLM Scorer

## System Overview

Task 4 implements the two analytical layers of EvalForge: `experiment.py` reads a YAML config to enumerate retrieval parameter variants (embedding model, chunk size, top-k, query set), queries the Milvus collection for each (query, config) pair, and persists full retrieval traces to Postgres; `scorer.py` loads traces for a given `run_id`, applies both rule-based heuristic scoring and an OpenAI LLM-as-judge pass, and writes scored results back to Postgres. Together these two modules produce all the data that the reporter (task-5) queries. The `ExperimentConfig`, `RetrievalTrace`, and `Score` dataclasses are defined here and imported by task-5.

## Files to Implement

### `evalforge/experiment.py`

**Responsibilities:**
- Parse `config/experiment.yaml` into a typed `ExperimentConfig`
- Generate a unique `run_id` (UUID4) for each experiment invocation
- Query Milvus with each (query, top_k) combination using the configured collection
- Persist one `runs` row and one `retrieval_traces` row per (run_id, query) to Postgres
- Expose a Click CLI entry point

**Public Interface:**
```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional
import uuid
import click

@dataclass
class ExperimentConfig:
    embedding_model: str
    chunk_size: int
    top_k: int
    queries: List[str]
    collection: str = "evalforge_chunks"
    batch_size: int = 64
    chunk_overlap: int = 50
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))

@dataclass
class RetrievalTrace:
    run_id: str
    query: str
    retrieved_chunks: List[dict]      # list of {"id": str, "text": str, "doc_id": str}
    similarity_scores: List[float]    # parallel list to retrieved_chunks
    config: ExperimentConfig

def load_experiment_config(config_path: str = "config/experiment.yaml") -> ExperimentConfig:
    """Parse experiment.yaml and return a populated ExperimentConfig."""
    ...

def query_milvus(
    milvus_client,
    embedding_model,
    query: str,
    collection: str,
    top_k: int,
) -> tuple[List[dict], List[float]]:
    """
    Encode query, search Milvus, return (retrieved_chunks, similarity_scores).
    retrieved_chunks: list of entity dicts with at least 'id', 'text', 'doc_id'.
    similarity_scores: parallel list of float distances.
    """
    ...

def save_run(pg_conn, config: ExperimentConfig) -> None:
    """INSERT one row into the runs table for this run_id and config (as JSONB)."""
    ...

def save_traces(pg_conn, traces: List[RetrievalTrace]) -> None:
    """INSERT one row per trace into retrieval_traces."""
    ...

def run_experiment(
    config_path: str = "config/experiment.yaml",
) -> List[RetrievalTrace]:
    """
    Full experiment pipeline: load config → init clients → run queries → persist.
    Returns all RetrievalTrace objects produced.
    """
    ...

@click.command()
@click.option("--config", default="config/experiment.yaml", help="Experiment config path")
def cli(config: str) -> None:
    """CLI entry point: run experiment sweep."""
    ...

if __name__ == "__main__":
    cli()
```

**Dependencies:**
- `pymilvus`
- `psycopg2-binary`
- `pyyaml`
- `click`
- `uuid` (stdlib)
- `evalforge.db` (get_postgres_conn, get_milvus_client)
- `evalforge.embeddings` (EmbeddingModel)

**Example Usage:**
```python
from evalforge.experiment import load_experiment_config, ExperimentConfig

config = load_experiment_config("config/experiment.yaml")
assert config.embedding_model == "all-MiniLM-L6-v2"
assert isinstance(config.queries, list)
assert len(config.queries) > 0
```

---

### `evalforge/scorer.py`

**Responsibilities:**
- Retrieve all `retrieval_traces` rows for a given `run_id` from Postgres
- Apply heuristic scoring (keyword overlap, length checks) for faithfulness, relevance, completeness
- Apply LLM-as-judge scoring via OpenAI chat completions API with a structured prompt
- Write one `scores` row per (run_id, query, method) to Postgres
- Expose a Click CLI entry point

**Public Interface:**
```python
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import click

@dataclass
class Score:
    run_id: str
    query: str
    faithfulness: float   # 0.0 – 1.0
    relevance: float      # 0.0 – 1.0
    completeness: float   # 0.0 – 1.0
    method: str           # "heuristic" | "llm_judge"

def fetch_traces(pg_conn, run_id: str) -> List[dict]:
    """
    Return all retrieval_traces rows for run_id.
    Each dict: {query: str, retrieved_chunks: list, similarity_scores: list}.
    """
    ...

def score_heuristic(query: str, retrieved_chunks: List[dict]) -> Score:
    """
    Rule-based scoring:
    - relevance: fraction of query tokens found in any retrieved chunk text
    - faithfulness: mean similarity_score normalised to [0, 1]
    - completeness: 1.0 if len(retrieved_chunks) == expected_k else partial credit
    Returns a Score with method="heuristic".
    """
    ...

def score_llm_judge(
    query: str,
    retrieved_chunks: List[dict],
    run_id: str,
    openai_client,
) -> Score:
    """
    LLM-as-judge: send structured prompt to OpenAI chat completions.
    Prompt asks model to rate faithfulness/relevance/completeness as 0-10 integers.
    Parse response and normalise to [0, 1].
    Returns a Score with method="llm_judge".
    """
    ...

def save_scores(pg_conn, scores: List[Score]) -> None:
    """INSERT rows into the scores table; commit after all inserts."""
    ...

def score_run(
    run_id: str,
    use_llm: bool = True,
) -> List[Score]:
    """
    Full scoring pipeline for a run_id: fetch traces → heuristic + optional LLM scoring → save.
    Returns all Score objects produced.
    """
    ...

@click.command()
@click.option("--run-id", required=True, help="run_id to score")
@click.option("--no-llm", is_flag=True, default=False, help="Skip LLM-as-judge scoring")
def cli(run_id: str, no_llm: bool) -> None:
    """CLI entry point: score a completed experiment run."""
    ...

if __name__ == "__main__":
    cli()
```

**Dependencies:**
- `openai`
- `psycopg2-binary`
- `click`
- `evalforge.db` (get_postgres_conn)

**Example Usage:**
```python
from evalforge.scorer import score_heuristic, Score

chunks = [{"text": "RAG combines retrieval with generation", "doc_id": "d1"}]
score = score_heuristic("What is RAG?", chunks)
assert 0.0 <= score.relevance <= 1.0
assert score.method == "heuristic"
```

## Dependency Contracts (Read-Only)

### From task-1: `config/experiment.yaml`

```yaml
experiment:
  embedding_model: str
  chunk_size: int
  top_k: int
  queries: List[str]
  collection: str
```

### From task-2: `evalforge/db.py`

```python
def get_postgres_conn(config_path: str = "config/storage.yaml") -> psycopg2.extensions.connection: ...
def get_milvus_client(config_path: str = "config/storage.yaml") -> MilvusClient: ...
```

### From task-3: `evalforge/embeddings.py`

```python
class EmbeddingModel:
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray: ...
    @property
    def dim(self) -> int: ...
```

## Test Expectations

### Unit Tests — `experiment.py`

- [ ] `test_load_experiment_config_returns_dataclass`: `load_experiment_config("config/experiment.yaml")` returns an `ExperimentConfig` instance
- [ ] `test_load_experiment_config_embedding_model`: Returned config has `embedding_model == "all-MiniLM-L6-v2"`
- [ ] `test_load_experiment_config_queries_is_list`: `config.queries` is a non-empty list of strings
- [ ] `test_load_experiment_config_top_k_positive`: `config.top_k > 0`
- [ ] `test_experiment_config_run_id_auto_generated`: Two `ExperimentConfig()` instances have different `run_id` values
- [ ] `test_save_run_executes_insert`: Given mock pg_conn and a config, `save_run()` calls `cursor.execute()` with an INSERT statement and `commit()`
- [ ] `test_save_traces_inserts_one_row_per_trace`: Given 3 `RetrievalTrace` objects, `save_traces()` calls `execute()` or `executemany()` resulting in 3 inserted rows
- [ ] `test_query_milvus_calls_search`: Given mocked milvus_client and EmbeddingModel, `query_milvus()` calls `milvus_client.search()` with correct collection name and top_k
- [ ] `test_query_milvus_returns_chunks_and_scores`: Return value is a tuple `(list, list)` where both lists have length `== top_k` (mocked)

### Unit Tests — `scorer.py`

- [ ] `test_score_heuristic_relevance_full_match`: Query `"RAG retrieval"`, chunk text contains both tokens → `relevance == 1.0`
- [ ] `test_score_heuristic_relevance_no_match`: Query `"quantum computing"`, chunk text `"RAG is great"` → `relevance == 0.0`
- [ ] `test_score_heuristic_completeness_full`: 5 chunks returned with expected top_k=5 → `completeness == 1.0`
- [ ] `test_score_heuristic_completeness_partial`: 3 chunks returned with expected top_k=5 → `0.0 < completeness < 1.0`
- [ ] `test_score_heuristic_returns_score_dataclass`: Return type is `Score` with `method == "heuristic"`
- [ ] `test_score_heuristic_bounds`: All float fields are in `[0.0, 1.0]` for any input
- [ ] `test_score_llm_judge_calls_openai`: Given mock openai_client, `score_llm_judge()` calls `openai_client.chat.completions.create()` once
- [ ] `test_score_llm_judge_parses_response`: Mock openai returns `"faithfulness: 8, relevance: 7, completeness: 9"` → Score has `faithfulness ≈ 0.8, relevance ≈ 0.7, completeness ≈ 0.9`
- [ ] `test_score_llm_judge_method_field`: Returned `Score.method == "llm_judge"`
- [ ] `test_save_scores_inserts_all_scores`: 4 Score objects → `execute` or `executemany` called for 4 rows and `commit()` called
- [ ] `test_fetch_traces_returns_list`: Given mock cursor returning 2 rows, `fetch_traces()` returns a list of 2 dicts

### Test Data Requirements

- `score_heuristic` tests: use plain Python strings and lists — no mocks needed
- `score_llm_judge` tests: mock `openai.OpenAI` client at `evalforge.scorer` module level
- OpenAI mock response: `MagicMock(choices=[MagicMock(message=MagicMock(content="faithfulness: 8, relevance: 7, completeness: 9"))])`
- Postgres cursor mock: use `MagicMock` with `.fetchall()` returning list of tuples

### Mocking Requirements

- `openai.OpenAI` → mock with `.chat.completions.create()` returning structured string response
- `psycopg2` cursor → mock `.execute()`, `.executemany()`, `.fetchall()`, `.fetchone()`, and `.commit()`
- `pymilvus.MilvusClient.search` → mock returning list of hit objects with `.entity` dict and `.distance` float
- `evalforge.embeddings.EmbeddingModel.encode` → mock returning `np.zeros((1, 384))`
