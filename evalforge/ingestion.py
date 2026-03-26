"""evalforge.ingestion — document ingestion pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List

import click
import yaml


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
    db = mongo_client[database]
    col = db[collection]
    cursor = col.find({})
    batch = []
    for doc in cursor:
        batch.append(doc)
        if len(batch) >= batch_size:
            yield from batch
            batch = []
    if batch:
        yield from batch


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
    text = doc.get(text_field, "") or ""
    if not text:
        return []

    doc_id = str(doc.get("_id", ""))
    metadata = normalize_metadata(doc)
    step = chunk_size - overlap
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        chunk_text = text[start : start + chunk_size]
        chunks.append(
            DocumentChunk(
                doc_id=doc_id,
                chunk_index=chunk_index,
                text=chunk_text,
                metadata=metadata,
            )
        )
        chunk_index += 1
        start += step

    return chunks


def normalize_metadata(doc: dict) -> dict:
    """
    Return a cleaned metadata dict: strip whitespace from string values,
    add 'source' key from doc['_id'], remove None values.
    """
    result = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        if v is None:
            continue
        if isinstance(v, str):
            result[k] = v.strip()
        else:
            result[k] = v
    result["source"] = str(doc.get("_id", ""))
    return result


def is_duplicate(pg_conn, doc_id: str, chunk_index: int) -> bool:
    """Return True if (doc_id, chunk_index) exists in the checkpoints table."""
    cursor = pg_conn.cursor()
    cursor.execute(
        "SELECT 1 FROM checkpoints WHERE doc_id = %s AND chunk_index = %s",
        (doc_id, chunk_index),
    )
    return cursor.fetchone() is not None


def checkpoint(pg_conn, doc_id: str, chunk_index: int) -> None:
    """Insert (doc_id, chunk_index) into the checkpoints table and commit."""
    cursor = pg_conn.cursor()
    cursor.execute(
        "INSERT INTO checkpoints (doc_id, chunk_index) VALUES (%s, %s) ON CONFLICT DO NOTHING",
        (doc_id, chunk_index),
    )
    pg_conn.commit()


def run_ingestion(config_path: str = "config/experiment.yaml") -> List[DocumentChunk]:
    """
    Full ingestion pipeline: pull → chunk → normalize → dedup → checkpoint.
    Returns all new DocumentChunk objects ready for embedding.
    """
    from evalforge.db import get_postgres_conn, get_mongo_client

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    exp = config.get("experiment", {})
    chunk_size = exp.get("chunk_size", 512)
    overlap = exp.get("chunk_overlap", 50)
    batch_size = exp.get("batch_size", 100)

    storage_path = "config/storage.yaml"
    pg_conn = get_postgres_conn(storage_path)
    mongo_client = get_mongo_client(storage_path)

    with open(storage_path, "r") as f:
        storage_cfg = yaml.safe_load(f)

    database = storage_cfg["mongodb"]["database"]
    collection = storage_cfg["mongodb"]["collection"]

    new_chunks: List[DocumentChunk] = []
    for doc in pull_documents(mongo_client, database, collection, batch_size):
        for chunk in chunk_document(doc, chunk_size=chunk_size, overlap=overlap):
            if not is_duplicate(pg_conn, chunk.doc_id, chunk.chunk_index):
                checkpoint(pg_conn, chunk.doc_id, chunk.chunk_index)
                new_chunks.append(chunk)

    return new_chunks


@click.command()
@click.option("--config", default="config/experiment.yaml", help="Experiment config path")
def cli(config: str) -> None:
    """CLI entry point: run ingestion pipeline."""
    chunks = run_ingestion(config)
    click.echo(f"Ingested {len(chunks)} new chunks.")


if __name__ == "__main__":
    cli()
