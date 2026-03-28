# EvalForge

A complete RAG evaluation and retrieval benchmarking pipeline for systematically evaluating retrieval-augmented generation systems at scale.

## What Problem Does It Solve?

Building production RAG systems requires rigorous evaluation of retrieval quality, embedding models, and chunking strategies. EvalForge automates the entire evaluation workflow:

- **Document ingestion** from MongoDB with pluggable chunking and deduplication
- **Embedding generation** using sentence-transformers, scaled to millions of vectors
- **Retrieval experiments** across embedding models, chunk sizes, and top-k configurations
- **LLM-as-judge scoring** combining heuristic rules with OpenAI API for faithful grading
- **Reproducible reporting** that compares runs side-by-side with statistical summaries

Instead of ad-hoc notebooks, EvalForge provides a production-grade pipeline with checkpointing, idempotent reruns, and full observability.

## Tech Stack

| Layer | Technology | Why |
|-------|-----------|-----|
| **Language** | Python 3.11 | Fast iteration, rich ML ecosystem |
| **ETL / Orchestration** | Apache Airflow 2.9 | Mature DAG scheduling with retry semantics and observability |
| **Vector Store** | Milvus 2.4 | Purpose-built dense vector search, open-source, high throughput |
| **Document Source** | MongoDB 6 | Flexible schema for raw documents, bulk export support |
| **Metadata / Results DB** | PostgreSQL 15 | ACID guarantees for experiment traces and scoring results |
| **Embeddings** | sentence-transformers 3.0 | Pluggable models, optimized inference, no API dependency |
| **LLM Scoring** | OpenAI API | LLM-as-judge pattern for faithful evaluation |
| **CLI** | Click 8.1 | Simple command-line interfaces for each pipeline stage |
| **Config** | PyYAML | Experiment configurations as readable YAML files |
| **Testing** | pytest 8.2 | 102 unit tests covering all pipeline stages |

## Architecture

```
MongoDB (raw docs)
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│           ETL Ingestion Pipeline                        │
│  • chunk_document()  - Split text by size/overlap       │
│  • normalize_metadata() - Standardize document fields   │
│  • is_duplicate() - Check Postgres checkpoint           │
│  • write_to_milvus() - Insert vectors                   │
│  • record_chunk_metadata() - Log to Postgres            │
└─────────────────────────────────────────────────────────┘
      │
      ▼
┌──────────────────────────────────┐       ┌──────────────┐
│   Experiment Runner              │──────▶│   Milvus     │
│ • query_milvus() - ANN search   │       │ (vectors)    │
│ • save_run() - Log config       │       └──────┬───────┘
│ • save_traces() - Retrieval log │              │
└──────────────────────────────────┘              │
                                                  ▼
                                           ┌─────────────────┐
                                           │  Scorer         │
                                           │ • heuristic()   │
                                           │ • llm_judge()   │
                                           │ • save_scores() │
                                           └────────┬────────┘
                                                    │
Postgres ◀─────────────────────────────────────────┘
(runs,
 traces,
 scores,
 checkpoints)
      │
      ▼
  ┌─────────────────────┐
  │ Reporter            │
  │ • fetch_run_summaries()
  │ • render_markdown_report()
  │ • export JSON       │
  └─────────────────────┘
```

**Airflow DAG** (`dags/evalforge_pipeline.py`): Chains all four stages on a daily schedule with task-level retries and email alerting.

## Setup Instructions

### Prerequisites

- **Docker & Docker Compose** 20.10+
- **Python 3.11** (for local CLI runs)
- **OpenAI API key** (for LLM-as-judge scoring)
- **Git** (for cloning and version control)

### 1. Clone and Install

```bash
git clone https://github.com/yourusername/evalforge.git
cd evalforge
```

### 2. Set Up Environment Variables

Create a `.env` file in the project root:

```bash
# .env
export OPENAI_API_KEY="sk-..."
export PYTHONPATH="/app"
```

Load the environment:

```bash
source .env
```

### 3. Start Services with Docker Compose

```bash
docker-compose up -d
```

This starts:
- **MongoDB** (port 27017) — Document source
- **PostgreSQL** (port 5432) — Metadata and results
- **Milvus** (port 19530) — Vector index
- **Airflow webserver** (port 8080) — DAG UI
- **Airflow scheduler** — Background job runner
- **evalforge-app** — Container for CLI commands

Verify all services are healthy:

```bash
docker-compose ps
```

All should show `Up`.

### 4. Initialize Airflow (One-time)

```bash
docker-compose exec airflow-webserver airflow db migrate

docker-compose exec airflow-webserver airflow users create \
    --username admin \
    --password admin \
    --role Admin \
    --firstname Eval \
    --lastname Forge \
    --email admin@evalforge.local
```

### 5. Initialize Database Schema

```bash
docker-compose exec evalforge-app python -c "
from evalforge.db import init_schema
init_schema()
"
```

This creates all Postgres tables and the Milvus collection.

### 6. Load Sample Data (Optional)

Insert sample documents into MongoDB:

```bash
docker-compose exec mongodb mongosh evalforge << 'EOF'
db.documents.insertMany([
  {
    source: "wikipedia",
    title: "Retrieval-Augmented Generation",
    text: "RAG combines retrieval and generation...",
    metadata: { year: 2023 }
  },
  {
    source: "arxiv",
    title: "Dense Passage Retrieval",
    text: "DPR is a two-tower architecture...",
    metadata: { year: 2020 }
  }
])
EOF
```

## Usage Examples

### Run the Full Pipeline via Airflow UI

1. Navigate to `http://localhost:8080`
2. Login with `admin` / `admin`
3. Find `evalforge_pipeline` in the DAG list
4. Click the **Trigger DAG** button
5. (Optional) Pass config overrides as JSON in the "Conf" field

### Or, Run Each Stage Manually

#### Step 1: Ingest Documents

```bash
python -m evalforge.ingestion --config config/experiment.yaml
```

Reads from MongoDB, chunks text, deduplicates, and writes vectors to Milvus. Output: integer count of new chunks ingested.

#### Step 2: Embed Chunks (if not done by ingestion)

```bash
python -m evalforge.embeddings --config config/experiment.yaml
```

Encodes chunks using the configured embedding model. Output: summary of vectors inserted.

#### Step 3: Run Retrieval Experiments

```bash
python -m evalforge.experiment --config config/experiment.yaml
```

Executes each query against the Milvus collection, logs retrieval traces. Output: run_id (e.g., `exp-20240405-134500`).

#### Step 4: Score a Run

```bash
python -m evalforge.scorer --run-id exp-20240405-134500
```

Scores all traces using heuristics and optionally LLM-as-judge (requires `OPENAI_API_KEY`). Output: scores table in Postgres.

#### Step 5: Generate a Report

```bash
python -m evalforge.reporter --last 5 --output report.md
```

Renders a markdown table comparing the last 5 experiment runs. Opens `report.md`:

```markdown
# EvalForge Experiment Report

## Experiment Summary

| run_id | model | chunk_size | top_k | faithfulness | relevance | completeness |
|--------|-------|------------|-------|--------------|-----------|--------------|
| exp-001 | all-MiniLM-L6-v2 | 512 | 5 | 0.820 | 0.780 | 0.750 |
| exp-002 | all-MiniLM-L6-v2 | 256 | 10 | 0.845 | 0.810 | 0.820 |

**Best run:** `exp-002` with avg faithfulness `0.845`
```

### Run Tests

```bash
pytest tests/ -v
```

Executes 102 unit tests covering ingestion, experiment, scorer, and reporter modules. Expected: all pass in < 3 seconds.

## Configuration

### `config/experiment.yaml`

Controls the experiment parameters:

```yaml
experiment:
  embedding_model: "all-MiniLM-L6-v2"  # HuggingFace model name
  chunk_size: 512                       # Characters per chunk
  chunk_overlap: 50                     # Overlap between chunks
  top_k: 5                              # Retrieve top 5 chunks per query
  queries:
    - "What is RAG?"
    - "How does dense retrieval work?"
  collection: "evalforge_chunks"        # Milvus collection name
  batch_size: 64                        # Embedding batch size
```

### `config/storage.yaml`

Connection details (auto-generated from env, but can be overridden):

```yaml
postgres:
  host: localhost
  port: 5432
  dbname: evalforge
  user: evalforge
  password: evalforge

mongodb:
  uri: mongodb://localhost:27017
  database: evalforge
  collection: documents

milvus:
  host: localhost
  port: 19530
  collection: evalforge_chunks
  dim: 384  # Must match embedding model dimension
```

## Project Structure

```
evalforge/
├── evalforge/                          # Main package
│   ├── __init__.py
│   ├── db.py                           # Postgres, MongoDB, Milvus helpers
│   ├── ingestion.py                    # Document chunking & deduplication
│   ├── embeddings.py                   # Embedding wrapper (sentence-transformers)
│   ├── experiment.py                   # Experiment runner & Milvus queries
│   ├── scorer.py                       # Heuristic & LLM-as-judge scoring
│   └── reporter.py                     # CLI report generation
│
├── dags/                               # Airflow DAGs
│   └── evalforge_pipeline.py           # Main DAG: ingestion → experiment → score
│
├── config/                             # Configuration files
│   ├── experiment.yaml                 # Experiment parameters
│   └── storage.yaml                    # Database credentials
│
├── tests/                              # Unit tests (102 total)
│   ├── test_ingestion.py
│   ├── test_experiment.py
│   ├── test_scorer.py
│   └── unit/                           # Organized by task
│
├── docs/                               # Architecture decisions
│   └── decisions/
│       ├── adr-001-milvus-over-elasticsearch.md
│       ├── adr-002-airflow-over-kafka.md
│       ├── adr-003-cli-reporter-over-graphql.md
│       ├── adr-004-no-redis-cache.md
│       └── adr-005-airflow-over-lambda.md
│
├── Dockerfile                          # Container for CLI and tests
├── docker-compose.yml                  # Full stack orchestration
├── Jenkinsfile                         # CI/CD pipeline
├── requirements.txt                    # Python dependencies
└── README.md                           # This file
```

## Troubleshooting

### Port Conflicts

**Problem:** `docker-compose up` fails with "port is already allocated"

**Solution:** Change the port mapping in `docker-compose.yml`:

```yaml
# Old
postgres:
  ports:
    - "5432:5432"

# New (use 5433)
postgres:
  ports:
    - "5433:5432"
```

Then update `config/storage.yaml`:

```yaml
postgres:
  port: 5433  # Changed from 5432
```

### MongoDB Connection Refused

**Problem:** `pymongo.errors.ServerSelectionTimeoutError: localhost:27017: [Errno 111] Connection refused`

**Solution:** 

1. Check MongoDB is running:
   ```bash
   docker-compose ps mongodb
   ```
   Should show `Up`.

2. If not running, start it:
   ```bash
   docker-compose up mongodb -d
   ```

3. Wait 5 seconds for MongoDB to be ready:
   ```bash
   docker-compose logs mongodb | grep "waiting for connections"
   ```

4. Verify connection with mongosh:
   ```bash
   docker-compose exec mongodb mongosh evalforge --eval "db.adminCommand('ping')"
   ```

### PostgreSQL Connection Timeout

**Problem:** `psycopg2.OperationalError: could not connect to server: No such file or directory`

**Solution:**

1. Check credentials in `config/storage.yaml`:
   ```yaml
   postgres:
     host: localhost        # Not "127.0.0.1" if using docker-compose
     port: 5432
     dbname: evalforge
     user: evalforge
     password: evalforge
   ```

2. If running on Mac, use `host.docker.internal` instead:
   ```yaml
   host: host.docker.internal
   ```

3. Test connection:
   ```bash
   docker-compose exec postgres psql -U evalforge -d evalforge -c "SELECT 1;"
   ```

### Milvus Connection Issues

**Problem:** `Exception: failed to connect to the Milvus instance, error: <_InactiveRpcError of RPC that terminated with: status = StatusCode.UNAVAILABLE status_details = "error reading from server: EOF">`

**Solution:**

1. Check Milvus is running:
   ```bash
   docker-compose logs milvus | head -20
   ```

2. Wait for Milvus to fully initialize (takes ~30 seconds):
   ```bash
   docker-compose logs milvus | grep "start successful"
   ```

3. Check the collection exists:
   ```bash
   python -c "
   from evalforge.db import get_milvus_client
   client = get_milvus_client()
   print(client.list_collections())
   "
   ```

4. If collection missing, initialize schema:
   ```bash
   python -c "from evalforge.db import init_schema; init_schema()"
   ```

### OPENAI_API_KEY Not Set

**Problem:** `openai.error.AuthenticationError: No API key provided`

**Solution:**

1. Create `.env` in project root:
   ```bash
   echo "export OPENAI_API_KEY='sk-...'" > .env
   source .env
   ```

2. Verify it's set:
   ```bash
   echo $OPENAI_API_KEY
   ```

3. If running in Docker, pass it explicitly:
   ```bash
   docker-compose exec -e OPENAI_API_KEY=$OPENAI_API_KEY evalforge-app python -m evalforge.scorer --run-id <run_id>
   ```

### "Collection Not Found" Error in Experiment Runner

**Problem:** `Exception: load collection failed: can't find collection: evalforge_chunks`

**Solution:**

1. Verify schema was initialized:
   ```bash
   python -c "from evalforge.db import init_schema; init_schema()"
   ```

2. Check collection exists in Milvus:
   ```bash
   python -c "
   from evalforge.db import get_milvus_client
   client = get_milvus_client()
   print('Collections:', client.list_collections())
   "
   ```

3. If collection missing, re-initialize:
   ```bash
   docker-compose down -v  # WARNING: deletes all data
   docker-compose up -d
   python -c "from evalforge.db import init_schema; init_schema()"
   ```

### "No Such File or Directory" for YAML Config

**Problem:** `FileNotFoundError: [Errno 2] No such file or directory: 'config/experiment.yaml'`

**Solution:**

1. Check files exist:
   ```bash
   ls -la config/
   ```

2. Run from project root:
   ```bash
   cd /path/to/evalforge
   python -m evalforge.ingestion --config config/experiment.yaml
   ```

3. Or use absolute path:
   ```bash
   python -m evalforge.ingestion --config /app/config/experiment.yaml
   ```

### Memory or Resource Issues

**Problem:** Container crashes or slow performance

**Solution:**

1. Increase Docker memory allocation:
   - **Mac/Windows:** Docker Desktop > Settings > Resources > Memory (set to 4GB+)
   - **Linux:** No change needed; uses host memory

2. Reduce batch size in `config/experiment.yaml`:
   ```yaml
   experiment:
     batch_size: 32  # Down from 64
   ```

3. Check resource usage:
   ```bash
   docker-compose stats
   ```

### Airflow DAG Not Appearing

**Problem:** `evalforge_pipeline` not visible in Airflow UI

**Solution:**

1. Check DAG file syntax:
   ```bash
   python -m py_compile dags/evalforge_pipeline.py
   ```

2. Reload DAGs in Airflow (wait up to 5 minutes, or restart scheduler):
   ```bash
   docker-compose restart airflow-scheduler
   ```

3. Check logs for parse errors:
   ```bash
   docker-compose logs airflow-scheduler | grep -i error
   ```

4. Verify DAG file location:
   ```bash
   ls -la dags/
   ```

### Tests Fail Locally but Pass in Docker

**Problem:** Tests pass in CI/Docker but fail when running `pytest tests/` locally

**Solution:**

1. Check PYTHONPATH is set:
   ```bash
   export PYTHONPATH=/path/to/evalforge
   ```

2. Verify database mocks are in place (tests use mocks, not real services).

3. Run within Docker to match CI environment:
   ```bash
   docker-compose exec evalforge-app pytest tests/ -v
   ```

## Architecture Decisions

- **[ADR-001](docs/decisions/adr-001-milvus-over-elasticsearch.md)** — Milvus chosen over Elasticsearch for purpose-built dense vector search
- **[ADR-002](docs/decisions/adr-002-airflow-over-kafka.md)** — Airflow batch DAGs chosen over Kafka streaming for simpler operations
- **[ADR-003](docs/decisions/adr-003-cli-reporter-over-graphql.md)** — CLI reporter chosen over GraphQL API for lower overhead
- **[ADR-004](docs/decisions/adr-004-no-redis-cache.md)** — No Redis cache — Milvus latency acceptable at experiment scale
- **[ADR-005](docs/decisions/adr-005-airflow-over-lambda.md)** — Airflow chosen over AWS Lambda for scoring jobs (retry semantics, observability)

## License

MIT
