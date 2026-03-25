# Task 3: ETL Ingestion + Embedding Pipeline

## System Overview

Task 3 implements the two-stage data pipeline: `ingestion.py` pulls raw documents from MongoDB, applies text chunking and metadata normalization, deduplicates using a checkpoint table in Postgres, and yields `DocumentChunk` objects for downstream embedding; `embeddings.py` wraps `sentence-transformers` to encode chunk text into dense vectors, writes vectors to Milvus, and records chunk metadata to Postgres. Both modules expose Click CLI entry points so they can be run manually or invoked by the Airflow DAG (task-5). The `DocumentChunk` dataclass is the primary data-transfer contract between the two files.

## Files to Implement

### `evalforge/ingestion.py`

**Responsibilities:**
- Pull raw documents from MongoDB in configurable batch sizes
- Split document text into overlapping fixed-size chunks
- Normalize metadata fields (strip whitespace, coerce types, add `source` tag)
- Skip already-processed (doc_id, chunk_index) pairs via the Postgres checkpoint table
- Write new (doc_id, chunk_index) pairs to the checkpoint table after successful embedding dispatch
- Expose a Click CLI entry point (`python -m evalforge.ingestion --config ...`)

**Public Interface:**
```python
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterator, List
import click

@dataclass
class DocumentChunk:
    doc_id: str
    chunk_index: int
    text: str
    metadata: dict = field(default_factory=dict)

def pull_documents(
    mongo_client,
    database: str,
    collection: str,
    batch_size: int = 100,
) -> Iterator[dict]:
    """Yield raw document dicts from MongoDB in batches."""
    ...

def chunk_document(
    doc: dict,
    chunk_size: int = 512,
    overlap: int = 50,
    text_field: str = "content",
) -> List[DocumentChunk]:
    """
    Split doc[text_field] into overlapping chunks of `chunk_size` characters.
    Returns list of DocumentChunk with doc_id, chunk_index, text, metadata.
    """
    ...

def normalize_metadata(doc: dict) -> dict:
    """
    Return a cleaned metadata dict: strip whitespace from string values,
    add 'source' key from doc['_id'], remove None values.
    """
    ...

def is_duplicate(pg_conn, doc_id: str, chunk_index: int) -> bool:
    """Return True if (doc_id, chunk_index) exists in the checkpoints table."""
    ...

def checkpoint(pg_conn, doc_id: str, chunk_index: int) -> None:
    """Insert (doc_id, chunk_index) into the checkpoints table and commit."""
    ...

def run_ingestion(config_path: str = "config/experiment.yaml") -> List[DocumentChunk]:
    """
    Full ingestion pipeline: pull → chunk → normalize → dedup → checkpoint.
    Returns all new DocumentChunk objects ready for embedding.
    """
    ...

@click.command()
@click.option("--config", default="config/experiment.yaml", help="Experiment config path")
def cli(config: str) -> None:
    """CLI entry point: run ingestion pipeline."""
    ...

if __name__ == "__main__":
    cli()
```

**Dependencies:**
- `pymongo`
- `psycopg2-binary`
- `pyyaml`
- `click`
- `evalforge.db` (get_postgres_conn, get_mongo_client)

**Example Usage:**
```python
from evalforge.ingestion import chunk_document, DocumentChunk

doc = {"_id": "doc-1", "content": "Long document text...", "title": "My Doc"}
chunks = chunk_document(doc, chunk_size=100, overlap=10)
# chunks = [DocumentChunk(doc_id="doc-1", chunk_index=0, text="Long doc..."), ...]
```

---

### `evalforge/embeddings.py`

**Responsibilities:**
- Load a `sentence-transformers` model by name (from config or explicit argument)
- Encode a list of `DocumentChunk` text values into a numpy array of dense vectors
- Write vectors + chunk IDs to Milvus in configurable batch sizes
- Insert chunk metadata (doc_id, chunk_index, text snippet, run_id) into the Postgres `retrieval_traces`-adjacent metadata store
- Expose a Click CLI entry point

**Public Interface:**
```python
from __future__ import annotations
from typing import List
import numpy as np
import click
from evalforge.ingestion import DocumentChunk

class EmbeddingModel:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Load the sentence-transformers model by name."""
        ...

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode texts into dense vectors.
        Returns array of shape (len(texts), embedding_dim).
        """
        ...

    @property
    def dim(self) -> int:
        """Return the embedding dimension of the loaded model."""
        ...

def write_to_milvus(
    milvus_client,
    chunks: List[DocumentChunk],
    embeddings: np.ndarray,
    collection: str = "evalforge_chunks",
) -> None:
    """
    Insert chunk vectors into Milvus.
    Each entity: {id: chunk_id_str, vector: embedding, doc_id: str, chunk_index: int}.
    """
    ...

def record_chunk_metadata(
    pg_conn,
    chunks: List[DocumentChunk],
    run_id: str,
) -> None:
    """
    Insert one row per chunk into Postgres with doc_id, chunk_index, text[:200], run_id.
    Uses executemany for efficiency.
    """
    ...

def run_embedding(
    chunks: List[DocumentChunk],
    config_path: str = "config/experiment.yaml",
    run_id: str | None = None,
) -> None:
    """
    Full embedding pipeline: encode chunks → write to Milvus → record metadata.
    """
    ...

@click.command()
@click.option("--config", default="config/experiment.yaml", help="Experiment config path")
@click.option("--run-id", default=None, help="Optional run identifier")
def cli(config: str, run_id: str | None) -> None:
    """CLI entry point: run embedding pipeline."""
    ...

if __name__ == "__main__":
    cli()
```

**Dependencies:**
- `sentence-transformers`
- `pymilvus`
- `psycopg2-binary`
- `numpy`
- `click`
- `pyyaml`
- `evalforge.db` (get_postgres_conn, get_milvus_client)
- `evalforge.ingestion` (DocumentChunk)

**Example Usage:**
```python
from evalforge.embeddings import EmbeddingModel, write_to_milvus
from evalforge.ingestion import DocumentChunk

model = EmbeddingModel("all-MiniLM-L6-v2")
chunks = [DocumentChunk("doc-1", 0, "Some text about RAG systems.", {})]
embeddings = model.encode([c.text for c in chunks])
# embeddings.shape == (1, 384)
write_to_milvus(milvus_client, chunks, embeddings)
```

## Dependency Contracts (Read-Only)

### From task-1: `config/experiment.yaml`

```yaml
experiment:
  embedding_model: str        # e.g. "all-MiniLM-L6-v2"
  chunk_size: int             # e.g. 512
  chunk_overlap: int          # e.g. 50
  batch_size: int             # e.g. 64
  collection: str             # Milvus collection name
```

### From task-2: `evalforge/db.py`

```python
def get_postgres_conn(config_path: str = "config/storage.yaml") -> psycopg2.extensions.connection: ...
def get_mongo_client(config_path: str = "config/storage.yaml") -> MongoClient: ...
def get_milvus_client(config_path: str = "config/storage.yaml") -> MilvusClient: ...
```

## Test Expectations

### Unit Tests — `ingestion.py`

- [ ] `test_chunk_document_basic`: Given `doc = {"_id": "d1", "content": "A" * 600}` with `chunk_size=200, overlap=20`, returns a list of 4 `DocumentChunk` objects
- [ ] `test_chunk_document_returns_correct_doc_id`: All returned chunks have `doc_id == "d1"`
- [ ] `test_chunk_document_chunk_index_sequential`: `chunk_index` values are `[0, 1, 2, 3]` in order
- [ ] `test_chunk_document_overlap`: `chunks[1].text[:20] == chunks[0].text[-20:]` — overlap is preserved
- [ ] `test_chunk_document_short_text_returns_single_chunk`: `doc["content"] = "Hello"` with `chunk_size=512` returns exactly 1 chunk
- [ ] `test_chunk_document_empty_text_returns_empty`: `doc["content"] = ""` returns `[]`
- [ ] `test_normalize_metadata_strips_whitespace`: Input `{"title": "  Hello  ", "_id": "x"}` → output `{"title": "Hello", "source": "x"}`
- [ ] `test_normalize_metadata_removes_none_values`: Input `{"a": None, "b": "val"}` → output does not contain key `"a"`
- [ ] `test_normalize_metadata_adds_source`: Output always contains `"source"` key equal to `str(doc["_id"])`
- [ ] `test_is_duplicate_returns_true`: Given a mock cursor that returns one row for the checkpoint query, returns `True`
- [ ] `test_is_duplicate_returns_false`: Given a mock cursor returning no rows, returns `False`
- [ ] `test_checkpoint_inserts_row`: Calling `checkpoint(pg_conn, "doc-1", 0)` executes an INSERT and calls `commit()`

### Unit Tests — `embeddings.py`

- [ ] `test_embedding_model_encode_shape`: `EmbeddingModel("all-MiniLM-L6-v2").encode(["hello", "world"])` returns ndarray of shape `(2, 384)` (mock SentenceTransformer)
- [ ] `test_embedding_model_dim`: `model.dim` returns `384` for `all-MiniLM-L6-v2` (mock)
- [ ] `test_write_to_milvus_calls_insert`: Given mock milvus_client and 2 chunks + embeddings, `write_to_milvus` calls `milvus_client.insert()` with a list of 2 entity dicts
- [ ] `test_write_to_milvus_entity_has_vector`: Each inserted entity dict contains key `"vector"` with a list of floats
- [ ] `test_record_chunk_metadata_executes_insert`: Given mock pg_conn/cursor and 3 chunks, calls `executemany` or `execute` at least 3 times and calls `commit()`

### Test Data Requirements

- `chunk_document` tests use only Python string manipulation — no mocking needed
- `normalize_metadata` tests use plain dicts — no mocking needed
- `is_duplicate` / `checkpoint` tests mock `pg_conn.cursor()` returning a mock cursor
- `EmbeddingModel` tests mock `sentence_transformers.SentenceTransformer` to avoid loading model weights in CI
- `write_to_milvus` / `record_chunk_metadata` tests mock `milvus_client` and `pg_conn`

### Mocking Requirements

- `sentence_transformers.SentenceTransformer` → mock with `.encode()` returning `np.zeros((n, 384))` and `.get_sentence_embedding_dimension()` returning `384`
- `pymilvus.MilvusClient.insert` → mock, assert call args
- `psycopg2` cursor → mock with `.fetchone()` and `.fetchall()` returning test data
