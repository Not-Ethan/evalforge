"""Tests for evalforge.experiment."""
from __future__ import annotations

from unittest.mock import MagicMock, call

import numpy as np
import pytest

from evalforge.experiment import (
    ExperimentConfig,
    RetrievalTrace,
    load_experiment_config,
    query_milvus,
    save_run,
    save_traces,
)


# ──────────────────────────────────────────────
# load_experiment_config tests
# ──────────────────────────────────────────────


def test_load_experiment_config_returns_dataclass():
    config = load_experiment_config("config/experiment.yaml")
    assert isinstance(config, ExperimentConfig)


def test_load_experiment_config_embedding_model():
    config = load_experiment_config("config/experiment.yaml")
    assert config.embedding_model == "all-MiniLM-L6-v2"


def test_load_experiment_config_queries_is_list():
    config = load_experiment_config("config/experiment.yaml")
    assert isinstance(config.queries, list)
    assert len(config.queries) > 0
    assert all(isinstance(q, str) for q in config.queries)


def test_load_experiment_config_top_k_positive():
    config = load_experiment_config("config/experiment.yaml")
    assert config.top_k > 0


def test_experiment_config_run_id_auto_generated():
    config1 = ExperimentConfig(
        embedding_model="model",
        chunk_size=512,
        top_k=5,
        queries=["q1"],
    )
    config2 = ExperimentConfig(
        embedding_model="model",
        chunk_size=512,
        top_k=5,
        queries=["q1"],
    )
    assert config1.run_id != config2.run_id


# ──────────────────────────────────────────────
# save_run tests
# ──────────────────────────────────────────────


def test_save_run_executes_insert():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value.__enter__.return_value

    config = ExperimentConfig(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=512,
        top_k=5,
        queries=["What is RAG?"],
    )
    save_run(mock_conn, config)

    mock_cursor.execute.assert_called_once()
    sql = mock_cursor.execute.call_args[0][0].upper()
    assert "INSERT" in sql
    mock_conn.commit.assert_called_once()


# ──────────────────────────────────────────────
# save_traces tests
# ──────────────────────────────────────────────


def test_save_traces_inserts_one_row_per_trace():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value.__enter__.return_value

    config = ExperimentConfig(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=512,
        top_k=5,
        queries=["q1", "q2", "q3"],
    )
    traces = [
        RetrievalTrace(
            run_id="run-1",
            query=f"query {i}",
            retrieved_chunks=[{"id": "c1", "text": "text", "doc_id": "d1"}],
            similarity_scores=[0.9],
            config=config,
        )
        for i in range(3)
    ]
    save_traces(mock_conn, traces)

    # executemany should be called with 3 rows
    mock_cursor.executemany.assert_called_once()
    rows_arg = mock_cursor.executemany.call_args[0][1]
    assert len(rows_arg) == 3
    mock_conn.commit.assert_called_once()


# ──────────────────────────────────────────────
# query_milvus tests
# ──────────────────────────────────────────────


def test_query_milvus_calls_search():
    mock_milvus = MagicMock()
    mock_embedding = MagicMock()
    mock_embedding.encode.return_value = np.zeros((1, 384))

    mock_hit = MagicMock()
    mock_hit.entity = {"id": "doc-1_0", "text": "some text", "doc_id": "doc-1"}
    mock_hit.distance = 0.9
    top_k = 3
    mock_milvus.search.return_value = [[mock_hit] * top_k]

    query_milvus(mock_milvus, mock_embedding, "test query", "evalforge_chunks", top_k)

    mock_milvus.search.assert_called_once()
    call_args = mock_milvus.search.call_args
    # Check collection name was passed
    assert "evalforge_chunks" in call_args[0] or (
        call_args[1] and "evalforge_chunks" in str(call_args)
    )
    # Check limit/top_k
    assert call_args[1].get("limit") == top_k


def test_query_milvus_returns_chunks_and_scores():
    mock_milvus = MagicMock()
    mock_embedding = MagicMock()
    mock_embedding.encode.return_value = np.zeros((1, 384))

    top_k = 5
    mock_hit = MagicMock()
    mock_hit.entity = {"id": "doc-1_0", "text": "chunk text", "doc_id": "doc-1"}
    mock_hit.distance = 0.85
    mock_milvus.search.return_value = [[mock_hit] * top_k]

    chunks, scores = query_milvus(
        mock_milvus, mock_embedding, "test query", "evalforge_chunks", top_k
    )

    assert isinstance(chunks, list)
    assert isinstance(scores, list)
    assert len(chunks) == top_k
    assert len(scores) == top_k
