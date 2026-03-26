"""evalforge.experiment — experiment runner for RAG evaluation."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import List

import yaml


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
    retrieved_chunks: List[dict]     # list of {"id": str, "text": str, "doc_id": str}
    similarity_scores: List[float]   # parallel list to retrieved_chunks
    config: ExperimentConfig


def load_experiment_config(config_path: str = "config/experiment.yaml") -> ExperimentConfig:
    """Parse experiment.yaml and return a populated ExperimentConfig."""
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)

    exp = raw["experiment"]
    return ExperimentConfig(
        embedding_model=exp["embedding_model"],
        chunk_size=exp["chunk_size"],
        top_k=exp["top_k"],
        queries=exp["queries"],
        collection=exp.get("collection", "evalforge_chunks"),
        batch_size=exp.get("batch_size", 64),
        chunk_overlap=exp.get("chunk_overlap", 50),
    )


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
    query_vector = embedding_model.encode([query])
    if hasattr(query_vector, "tolist"):
        query_vector_list = query_vector.tolist()
    else:
        query_vector_list = list(query_vector)

    results = milvus_client.search(
        collection,
        query_vector_list,
        limit=top_k,
        output_fields=["id", "text", "doc_id"],
    )

    retrieved_chunks: List[dict] = []
    similarity_scores: List[float] = []

    if results and len(results) > 0:
        for hit in results[0]:
            entity = hit.entity if hasattr(hit, "entity") else {}
            chunk = {
                "id": entity.get("id", ""),
                "text": entity.get("text", ""),
                "doc_id": entity.get("doc_id", ""),
            }
            retrieved_chunks.append(chunk)
            similarity_scores.append(float(hit.distance) if hasattr(hit, "distance") else 0.0)

    return retrieved_chunks, similarity_scores


def save_run(pg_conn, config: ExperimentConfig) -> None:
    """INSERT one row into the runs table for this run_id and config (as JSONB)."""
    config_dict = {
        "embedding_model": config.embedding_model,
        "chunk_size": config.chunk_size,
        "top_k": config.top_k,
        "queries": config.queries,
        "collection": config.collection,
        "batch_size": config.batch_size,
        "chunk_overlap": config.chunk_overlap,
    }
    sql = "INSERT INTO runs (run_id, config) VALUES (%s, %s)"
    with pg_conn.cursor() as cur:
        cur.execute(sql, (config.run_id, json.dumps(config_dict)))
    pg_conn.commit()


def save_traces(pg_conn, traces: List[RetrievalTrace]) -> None:
    """INSERT one row per trace into retrieval_traces."""
    sql = (
        "INSERT INTO retrieval_traces (run_id, query, retrieved_chunks, similarity_scores) "
        "VALUES (%s, %s, %s, %s)"
    )
    rows = [
        (
            t.run_id,
            t.query,
            json.dumps(t.retrieved_chunks),
            json.dumps(t.similarity_scores),
        )
        for t in traces
    ]
    with pg_conn.cursor() as cur:
        cur.executemany(sql, rows)
    pg_conn.commit()


def run_experiment(config_path: str = "config/experiment.yaml") -> List[RetrievalTrace]:
    """
    Full experiment pipeline: load config -> init clients -> run queries -> persist.
    Returns all RetrievalTrace objects produced.
    """
    # TODO: replace with import from evalforge.db once available
    from evalforge.db import get_postgres_conn, get_milvus_client  # type: ignore
    # TODO: replace with import from evalforge.embeddings once available
    from evalforge.embeddings import EmbeddingModel  # type: ignore

    config = load_experiment_config(config_path)
    pg_conn = get_postgres_conn()
    milvus_client = get_milvus_client()
    embed_model = EmbeddingModel(config.embedding_model)

    save_run(pg_conn, config)

    traces: List[RetrievalTrace] = []
    for query in config.queries:
        chunks, scores = query_milvus(
            milvus_client, embed_model, query, config.collection, config.top_k
        )
        trace = RetrievalTrace(
            run_id=config.run_id,
            query=query,
            retrieved_chunks=chunks,
            similarity_scores=scores,
            config=config,
        )
        traces.append(trace)

    save_traces(pg_conn, traces)
    return traces


try:
    import click

    @click.command()
    @click.option("--config", default="config/experiment.yaml", help="Experiment config path")
    def cli(config: str) -> None:
        """CLI entry point: run experiment sweep."""
        traces = run_experiment(config)
        click.echo(f"Experiment complete. {len(traces)} traces produced.")

except ImportError:
    def cli(*args, **kwargs) -> None:  # type: ignore[misc]
        """CLI entry point (click not available)."""
        raise RuntimeError("click is required to use the CLI")


if __name__ == "__main__":
    cli()
