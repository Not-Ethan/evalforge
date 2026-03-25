import yaml
import os
from typing import Any


def load_config(config_path: str) -> dict[str, Any]:
    """Load and return the raw YAML config dict."""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_postgres_conn(config_path: str = "config/storage.yaml"):
    """Return an open psycopg2 connection using params from storage.yaml."""
    import psycopg2
    cfg = load_config(config_path)
    pg = cfg["postgres"]
    return psycopg2.connect(
        host=pg["host"],
        port=pg["port"],
        dbname=pg["dbname"],
        user=pg["user"],
        password=pg["password"],
    )


def get_mongo_client(config_path: str = "config/storage.yaml"):
    """Return a pymongo MongoClient using params from storage.yaml."""
    from pymongo import MongoClient
    cfg = load_config(config_path)
    uri = cfg["mongodb"]["uri"]
    return MongoClient(uri)


def get_milvus_client(config_path: str = "config/storage.yaml"):
    """Return a connected MilvusClient using params from storage.yaml."""
    from pymilvus import MilvusClient
    cfg = load_config(config_path)
    mv = cfg["milvus"]
    uri = f"http://{mv['host']}:{mv['port']}"
    return MilvusClient(uri=uri)


def init_schema(
    pg_conn,
    milvus_client,
    dim: int = 384,
    collection: str = "evalforge_chunks",
) -> None:
    """
    Create Postgres tables (runs, retrieval_traces, scores, checkpoints)
    and Milvus collection if they do not already exist.
    Idempotent — safe to call on every startup.
    """
    cursor = pg_conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id      TEXT PRIMARY KEY,
            config      JSONB NOT NULL,
            created_at  TIMESTAMPTZ DEFAULT NOW()
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS retrieval_traces (
            id               SERIAL PRIMARY KEY,
            run_id           TEXT REFERENCES runs(run_id),
            query            TEXT NOT NULL,
            retrieved_chunks JSONB NOT NULL,
            similarity_scores JSONB NOT NULL,
            created_at       TIMESTAMPTZ DEFAULT NOW()
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id           SERIAL PRIMARY KEY,
            run_id       TEXT REFERENCES runs(run_id),
            query        TEXT NOT NULL,
            faithfulness FLOAT,
            relevance    FLOAT,
            completeness FLOAT,
            method       TEXT NOT NULL,
            created_at   TIMESTAMPTZ DEFAULT NOW()
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            doc_id       TEXT NOT NULL,
            chunk_index  INTEGER NOT NULL,
            processed_at TIMESTAMPTZ DEFAULT NOW(),
            PRIMARY KEY (doc_id, chunk_index)
        )
    """)

    pg_conn.commit()

    if not milvus_client.has_collection(collection):
        milvus_client.create_collection(
            collection_name=collection,
            dimension=dim,
        )
