# Task 1: Environment Setup + Project Skeleton

## System Overview

Task 1 establishes the full project scaffold so every subsequent task can import from `evalforge.*` without path errors. It pins all Python dependencies, defines YAML config templates that later tasks read, and creates stub module files that import cleanly. Config templates in `config/storage.yaml` and `config/experiment.yaml` are the shared contract surface read by tasks 2–5 — their key names are frozen here so downstream tasks never need to guess field names.

## Files to Implement

### `requirements.txt`

**Responsibilities:**
- Pin all direct dependencies at exact versions specified in SPEC.md
- Ensure reproducible installs across all developer and CI environments

**Public Interface:**
```text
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

**Dependencies:** None

---

### `evalforge/__init__.py`

**Responsibilities:**
- Mark the `evalforge` directory as a Python package
- Export the package version string

**Public Interface:**
```python
__version__: str = "0.1.0"
```

**Dependencies:** None

---

### `config/experiment.yaml`

**Responsibilities:**
- Provide template defaults for experiment configuration consumed by task-4 (`experiment.py`, `scorer.py`)
- Keys must be stable — downstream tasks reference them by name

**Public Interface:**
```yaml
experiment:
  embedding_model: "all-MiniLM-L6-v2"
  chunk_size: 512
  chunk_overlap: 50
  top_k: 5
  queries:
    - "What is retrieval-augmented generation?"
    - "How does chunking affect retrieval quality?"
  collection: "evalforge_chunks"
  batch_size: 64
```

**Dependencies:** None

---

### `config/storage.yaml`

**Responsibilities:**
- Provide connection parameters for PostgreSQL, MongoDB, and Milvus consumed by task-2 (`db.py`)
- Keys must be stable — `db.py` references them by exact path

**Public Interface:**
```yaml
postgres:
  host: "localhost"
  port: 5432
  dbname: "evalforge"
  user: "evalforge"
  password: "evalforge"

mongodb:
  uri: "mongodb://localhost:27017"
  database: "evalforge_raw"
  collection: "documents"

milvus:
  host: "localhost"
  port: 19530
  collection: "evalforge_chunks"
  dim: 384

s3:
  bucket: ""
  prefix: "evalforge/raw/"
  enabled: false
```

**Dependencies:** None

---

### `.gitignore`

**Responsibilities:**
- Exclude Python cache, virtual environments, secrets, and local IDE files from version control

**Public Interface:**
```text
__pycache__/
*.py[cod]
.venv/
.env
*.egg-info/
dist/
.pytest_cache/
.ruff_cache/
```

**Dependencies:** None

---

### Stub source modules (empty, importable)

The following files must exist with a valid Python module docstring so `import evalforge.X` succeeds without errors. Each will be fully implemented in later tasks.

- `evalforge/db.py`
- `evalforge/ingestion.py`
- `evalforge/embeddings.py`
- `evalforge/experiment.py`
- `evalforge/scorer.py`
- `evalforge/reporter.py`
- `dags/__init__.py`
- `dags/evalforge_pipeline.py`

**Example stub:**
```python
"""evalforge.db — database connection helpers (stub)."""
```

## Dependency Contracts (Read-Only)

None — task-1 has no upstream dependencies.

## Test Expectations

### Unit Tests

- [ ] `test_package_imports`: `import evalforge` succeeds and `evalforge.__version__` is a non-empty string
- [ ] `test_all_modules_importable`: Each of `evalforge.db`, `evalforge.ingestion`, `evalforge.embeddings`, `evalforge.experiment`, `evalforge.scorer`, `evalforge.reporter` can be imported without raising `ImportError`
- [ ] `test_experiment_yaml_keys`: Loading `config/experiment.yaml` with PyYAML returns a dict containing keys `experiment.embedding_model`, `experiment.chunk_size`, `experiment.top_k`, `experiment.queries`
- [ ] `test_storage_yaml_keys`: Loading `config/storage.yaml` returns a dict with top-level keys `postgres`, `mongodb`, `milvus`
- [ ] `test_storage_yaml_postgres_fields`: `storage["postgres"]` contains `host`, `port`, `dbname`, `user`, `password`
- [ ] `test_storage_yaml_milvus_fields`: `storage["milvus"]` contains `host`, `port`, `collection`, `dim`

### Test Data Requirements

- No fixtures needed — tests only import modules and load YAML files from the repo
- YAML files must exist at `config/experiment.yaml` and `config/storage.yaml` relative to project root

### Mocking Requirements

- No mocking required for task-1 tests
