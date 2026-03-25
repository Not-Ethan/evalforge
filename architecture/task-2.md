# Task 2: Database Connection Helpers

## System Overview

Task 2 implements `evalforge/db.py`, the single module that all other tasks use to obtain database connections. It provides factory functions for PostgreSQL (psycopg2), MongoDB (pymongo), and Milvus (pymilvus), and a schema-initializer that creates the three Postgres tables (`runs`, `retrieval_traces`, `scores`) and the Milvus vector collection on first use. Connection parameters are read from `config/storage.yaml`. All downstream tasks import their connections exclusively from this module, so the function signatures here are a hard contract.

## Files to Implement

### `evalforge/db.py`

**Responsibilities:**
- Load connection parameters from `config/storage.yaml` via PyYAML
- Return a live psycopg2 connection to PostgreSQL
- Return a live pymongo MongoClient
- Return a live Milvus MilvusClient (or Collection handle)
- Create Postgres tables and Milvus collection when they do not yet exist

**Public Interface:**
```python
import psycopg2
from pymongo import MongoClient
from pymilvus import MilvusClient
from typing import Any

def get_postgres_conn(config_path: str = "config/storage.yaml") -> psycopg2.extensions.connection:
    """Return an open psycopg2 connection using params from storage.yaml."""
    ...

def get_mongo_client(config_path: str = "config/storage.yaml") -> MongoClient:
    """Return a pymongo MongoClient using params from storage.yaml."""
    ...

def get_milvus_client(config_path: str = "config/storage.yaml") -> MilvusClient:
    """Return a connected MilvusClient using params from storage.yaml."""
    ...

def init_schema(
    pg_conn: psycopg2.extensions.connection,
    milvus_client: MilvusClient,
    dim: int = 384,
    collection: str = "evalforge_chunks",
) -> None:
    """
    Create Postgres tables (runs, retrieval_traces, scores, checkpoints)
    and Milvus collection if they do not already exist.
    Idempotent — safe to call on every startup.
    """
    ...

def load_config(config_path: str) -> dict[str, Any]:
    """Load and return the raw YAML config dict."""
    ...
```

**Postgres Schema (created by `init_schema`):**
```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    config      JSONB NOT NULL,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS retrieval_traces (
    id              SERIAL PRIMARY KEY,
    run_id          TEXT REFERENCES runs(run_id),
    query           TEXT NOT NULL,
    retrieved_chunks JSONB NOT NULL,
    similarity_scores JSONB NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS scores (
    id              SERIAL PRIMARY KEY,
    run_id          TEXT REFERENCES runs(run_id),
    query           TEXT NOT NULL,
    faithfulness    FLOAT,
    relevance       FLOAT,
    completeness    FLOAT,
    method          TEXT NOT NULL,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS checkpoints (
    doc_id          TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    processed_at    TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (doc_id, chunk_index)
);
```

**Dependencies:**
- `psycopg2-binary`
- `pymongo`
- `pymilvus`
- `pyyaml`
- `config/storage.yaml` (task-1 contract)

**Example Usage:**
```python
from evalforge.db import get_postgres_conn, get_mongo_client, get_milvus_client, init_schema

pg_conn = get_postgres_conn()
mongo_client = get_mongo_client()
milvus_client = get_milvus_client()
init_schema(pg_conn, milvus_client)
```

## Dependency Contracts (Read-Only)

### From task-1: `config/storage.yaml`

```yaml
postgres:
  host: str
  port: int
  dbname: str
  user: str
  password: str

mongodb:
  uri: str
  database: str
  collection: str

milvus:
  host: str
  port: int
  collection: str
  dim: int
```

## Test Expectations

### Unit Tests

- [ ] `test_load_config_returns_dict`: `load_config("config/storage.yaml")` returns a dict with top-level keys `postgres`, `mongodb`, `milvus`
- [ ] `test_load_config_postgres_has_required_keys`: Loaded config `postgres` section contains `host`, `port`, `dbname`, `user`, `password`
- [ ] `test_get_postgres_conn_returns_connection`: Given a mocked psycopg2.connect, `get_postgres_conn()` returns a connection object and `connect` was called with correct kwargs (`host`, `port`, `dbname`, `user`, `password`)
- [ ] `test_get_mongo_client_returns_client`: Given a mocked MongoClient, `get_mongo_client()` returns a MongoClient and was called with the URI from config
- [ ] `test_get_milvus_client_returns_client`: Given a mocked MilvusClient, `get_milvus_client()` returns a client connected to configured host/port
- [ ] `test_init_schema_executes_create_tables`: Given a mock pg_conn with a mock cursor, `init_schema()` calls `cursor.execute()` at least 4 times (once per table: runs, retrieval_traces, scores, checkpoints)
- [ ] `test_init_schema_creates_milvus_collection`: Given a mocked milvus_client that reports the collection does not exist, `init_schema()` calls `milvus_client.create_collection()`
- [ ] `test_init_schema_idempotent_if_collection_exists`: Given a mocked milvus_client that reports collection already exists, `init_schema()` does NOT call `create_collection()`
- [ ] `test_load_config_missing_file_raises`: `load_config("nonexistent.yaml")` raises `FileNotFoundError`

### Test Data Requirements

- Use `config/storage.yaml` from the repo as the real config fixture for `test_load_config_*` tests
- For connection tests, mock `psycopg2.connect`, `pymongo.MongoClient`, and `pymilvus.MilvusClient` at the module level in `evalforge.db`
- SQL DDL strings are not tested verbatim — only that `execute` is called the correct number of times and that `commit` is called after schema creation

### Mocking Requirements

- `psycopg2.connect` → mock returning a connection with `.cursor()` method
- `pymongo.MongoClient` → mock returning a client
- `pymilvus.MilvusClient` → mock with `.has_collection()` returning `False` or `True` per test
- Do NOT mock `load_config` — it reads real files
