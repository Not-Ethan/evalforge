# EvalForge

A RAG evaluation and retrieval benchmarking pipeline. EvalForge ingests documents from MongoDB, generates dense embeddings with `sentence-transformers`, stores vectors in Milvus, runs configurable retrieval experiments, scores results with both heuristic rules and an OpenAI LLM-as-judge, and renders a markdown comparison report across experiment runs.

## Architecture

```
MongoDB (raw docs)
      │
      ▼
┌─────────────┐     ┌──────────────┐     ┌────────────────┐
│  ingestion  │────▶│  embeddings  │────▶│    Milvus      │
│  (chunking, │     │  (encode,    │     │  (vector store)│
│  dedup)     │     │   insert)    │     └────────┬───────┘
└─────────────┘     └──────────────┘              │
                                                   ▼
Postgres ◀──────────────────────────────── experiment
(runs,                                    (query, retrieve,
 traces,                                   save traces)
 scores,                                          │
 checkpoints)                                     ▼
      │                                       scorer
      │                                  (heuristic +
      ▼                                   LLM-as-judge)
  reporter                                        │
(markdown table) ◀──────────────────────────────-┘
```

**Airflow DAG:** `evalforge_pipeline` chains all four pipeline stages on a `@daily` schedule.

## Quick Start

```bash
# Start all services
docker-compose up -d

# Initialize Airflow DB and create admin user
docker-compose exec airflow-webserver airflow db migrate
docker-compose exec airflow-webserver airflow users create \
    --username admin --password admin --role Admin \
    --firstname Eval --lastname Forge --email admin@evalforge.local

# Trigger the pipeline manually
docker-compose exec airflow-webserver airflow dags trigger evalforge_pipeline

# Or run each stage individually
python -m evalforge.ingestion --config config/experiment.yaml
python -m evalforge.embeddings --config config/experiment.yaml
python -m evalforge.experiment --config config/experiment.yaml
python -m evalforge.scorer --run-id <run_id>
python -m evalforge.reporter --last 5
```

## CLI Commands

### Ingestion

```bash
python -m evalforge.ingestion [--config CONFIG]
```

Pulls documents from MongoDB, chunks text, deduplicates against the Postgres checkpoint table, and returns new `DocumentChunk` objects ready for embedding.

### Embeddings

```bash
python -m evalforge.embeddings [--config CONFIG] [--run-id RUN_ID]
```

Encodes chunks using `sentence-transformers`, writes vectors to Milvus, and records chunk metadata to Postgres.

### Experiment

```bash
python -m evalforge.experiment [--config CONFIG]
```

Runs retrieval queries against the Milvus collection, saves a `runs` row and one `retrieval_traces` row per query to Postgres.

### Scorer

```bash
python -m evalforge.scorer --run-id RUN_ID [--no-llm]
```

Scores all traces for a run using heuristic rules and (optionally) an OpenAI LLM-as-judge. Writes results to the `scores` table.

### Reporter

```bash
python -m evalforge.reporter [--last N] [--output PATH]
```

Queries the last N experiment runs from Postgres and renders a markdown comparison table. Writes to `--output` file or prints to stdout.

**Example output:**

```markdown
# EvalForge Experiment Report

## Experiment Summary

| run_id | model | chunk_size | top_k | faithfulness | relevance | completeness |
|--------|-------|------------|-------|--------------|-----------|--------------|
| abc123 | all-MiniLM-L6-v2 | 512 | 5 | 0.820 | 0.780 | 0.750 |

**Best run:** `abc123` with avg faithfulness `0.820`
```

## Configuration

### `config/experiment.yaml`

```yaml
experiment:
  embedding_model: "all-MiniLM-L6-v2"
  chunk_size: 512
  chunk_overlap: 50
  top_k: 5
  queries:
    - "What is retrieval-augmented generation?"
  collection: "evalforge_chunks"
  batch_size: 64
```

### `config/storage.yaml`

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
  dim: 384
```

## Running Tests

```bash
pytest tests/ -v
```

## Architecture Decisions

| ADR | Decision |
|-----|----------|
| [ADR-001](docs/decisions/adr-001-milvus-over-elasticsearch.md) | Milvus over Elasticsearch for vector search |
| [ADR-002](docs/decisions/adr-002-airflow-over-kafka.md) | Airflow batch DAGs over Kafka streaming |
| [ADR-003](docs/decisions/adr-003-cli-reporter-over-graphql.md) | CLI reporter over GraphQL API |
| [ADR-004](docs/decisions/adr-004-no-redis-cache.md) | No Redis cache layer |
| [ADR-005](docs/decisions/adr-005-airflow-over-lambda.md) | Airflow over AWS Lambda for scoring jobs |
