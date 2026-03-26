"""evalforge.embeddings — embedding generation and vector storage."""
from __future__ import annotations

import uuid
from typing import List

import numpy as np
import click
import yaml

from evalforge.ingestion import DocumentChunk


class EmbeddingModel:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Load the sentence-transformers model by name."""
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode texts into dense vectors.
        Returns array of shape (len(texts), embedding_dim).
        """
        return self._model.encode(texts, batch_size=batch_size)

    @property
    def dim(self) -> int:
        """Return the embedding dimension of the loaded model."""
        return self._model.get_sentence_embedding_dimension()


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
    entities = []
    for i, chunk in enumerate(chunks):
        entity = {
            "id": f"{chunk.doc_id}_{chunk.chunk_index}",
            "vector": embeddings[i].tolist(),
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
        }
        entities.append(entity)
    milvus_client.insert(collection_name=collection, data=entities)


def record_chunk_metadata(
    pg_conn,
    chunks: List[DocumentChunk],
    run_id: str,
) -> None:
    """
    Insert one row per chunk into Postgres with doc_id, chunk_index, text[:200], run_id.
    Uses executemany for efficiency.
    """
    cursor = pg_conn.cursor()
    rows = [
        (chunk.doc_id, chunk.chunk_index, chunk.text[:200], run_id)
        for chunk in chunks
    ]
    cursor.executemany(
        """
        INSERT INTO chunk_metadata (doc_id, chunk_index, text_snippet, run_id)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT DO NOTHING
        """,
        rows,
    )
    pg_conn.commit()


def run_embedding(
    chunks: List[DocumentChunk],
    config_path: str = "config/experiment.yaml",
    run_id: str | None = None,
) -> None:
    """
    Full embedding pipeline: encode chunks → write to Milvus → record metadata.
    """
    from evalforge.db import get_postgres_conn, get_milvus_client

    if run_id is None:
        run_id = str(uuid.uuid4())

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    exp = config.get("experiment", {})
    model_name = exp.get("embedding_model", "all-MiniLM-L6-v2")
    batch_size = exp.get("batch_size", 64)
    collection = exp.get("collection", "evalforge_chunks")

    model = EmbeddingModel(model_name)
    texts = [chunk.text for chunk in chunks]
    embeddings = model.encode(texts, batch_size=batch_size)

    storage_path = "config/storage.yaml"
    milvus_client = get_milvus_client(storage_path)
    pg_conn = get_postgres_conn(storage_path)

    write_to_milvus(milvus_client, chunks, embeddings, collection=collection)
    record_chunk_metadata(pg_conn, chunks, run_id=run_id)


@click.command()
@click.option("--config", default="config/experiment.yaml", help="Experiment config path")
@click.option("--run-id", default=None, help="Optional run identifier")
def cli(config: str, run_id: str | None) -> None:
    """CLI entry point: run embedding pipeline."""
    from evalforge.ingestion import run_ingestion
    chunks = run_ingestion(config)
    run_embedding(chunks, config_path=config, run_id=run_id)
    click.echo(f"Embedded {len(chunks)} chunks.")


if __name__ == "__main__":
    cli()
