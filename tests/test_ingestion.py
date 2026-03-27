"""Tests for evalforge.ingestion and evalforge.embeddings."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from evalforge.ingestion import (
    DocumentChunk,
    chunk_document,
    checkpoint,
    is_duplicate,
    normalize_metadata,
)
from evalforge.embeddings import EmbeddingModel, record_chunk_metadata, write_to_milvus


# ──────────────────────────────────────────────
# chunk_document tests
# ──────────────────────────────────────────────


def test_chunk_document_basic():
    doc = {"_id": "d1", "content": "A" * 600}
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    # step = 200-20 = 180; starts: 0, 180, 360, 540 → 4 chunks
    assert len(chunks) == 4


def test_chunk_document_returns_correct_doc_id():
    doc = {"_id": "d1", "content": "A" * 600}
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert all(c.doc_id == "d1" for c in chunks)


def test_chunk_document_chunk_index_sequential():
    doc = {"_id": "d1", "content": "A" * 600}
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]


def test_chunk_document_overlap():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 30  # 780 chars
    doc = {"_id": "d1", "content": text}
    chunks = chunk_document(doc, chunk_size=200, overlap=20)
    assert len(chunks) >= 2
    # The last 20 chars of chunk 0 should equal the first 20 chars of chunk 1
    assert chunks[1].text[:20] == chunks[0].text[-20:]


def test_chunk_document_short_text_returns_single_chunk():
    doc = {"_id": "d1", "content": "Hello"}
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert len(chunks) == 1


def test_chunk_document_empty_text_returns_empty():
    doc = {"_id": "d1", "content": ""}
    chunks = chunk_document(doc, chunk_size=512, overlap=50)
    assert chunks == []


# ──────────────────────────────────────────────
# normalize_metadata tests
# ──────────────────────────────────────────────


def test_normalize_metadata_strips_whitespace():
    doc = {"_id": "x", "title": "  Hello  "}
    result = normalize_metadata(doc)
    assert result["title"] == "Hello"
    assert result["source"] == "x"


def test_normalize_metadata_removes_none_values():
    doc = {"_id": "x", "a": None, "b": "val"}
    result = normalize_metadata(doc)
    assert "a" not in result


def test_normalize_metadata_adds_source():
    doc = {"_id": "doc-42", "title": "Test"}
    result = normalize_metadata(doc)
    assert "source" in result
    assert result["source"] == str(doc["_id"])


# ──────────────────────────────────────────────
# is_duplicate / checkpoint tests
# ──────────────────────────────────────────────


def test_is_duplicate_returns_true():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchone.return_value = ("1",)
    assert is_duplicate(mock_conn, "doc-1", 0) is True


def test_is_duplicate_returns_false():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchone.return_value = None
    assert is_duplicate(mock_conn, "doc-1", 0) is False


def test_checkpoint_inserts_row():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    checkpoint(mock_conn, "doc-1", 0)
    mock_cursor.execute.assert_called_once()
    call_sql = mock_cursor.execute.call_args[0][0].upper()
    assert "INSERT" in call_sql
    mock_conn.commit.assert_called_once()


# ──────────────────────────────────────────────
# EmbeddingModel tests
# ──────────────────────────────────────────────


@patch("sentence_transformers.SentenceTransformer")
def test_embedding_model_encode_shape(mock_st):
    mock_instance = MagicMock()
    mock_instance.encode.return_value = np.zeros((2, 384))
    mock_st.return_value = mock_instance

    model = EmbeddingModel("all-MiniLM-L6-v2")
    result = model.encode(["hello", "world"])
    assert result.shape == (2, 384)


@patch("sentence_transformers.SentenceTransformer")
def test_embedding_model_dim(mock_st):
    mock_instance = MagicMock()
    mock_instance.get_sentence_embedding_dimension.return_value = 384
    mock_st.return_value = mock_instance

    model = EmbeddingModel("all-MiniLM-L6-v2")
    assert model.dim == 384


# ──────────────────────────────────────────────
# write_to_milvus / record_chunk_metadata tests
# ──────────────────────────────────────────────


def test_write_to_milvus_calls_insert():
    mock_milvus = MagicMock()
    chunks = [
        DocumentChunk(doc_id="doc-1", chunk_index=0, text="hello"),
        DocumentChunk(doc_id="doc-1", chunk_index=1, text="world"),
    ]
    embeddings = np.zeros((2, 384))
    write_to_milvus(mock_milvus, chunks, embeddings, collection="evalforge_chunks")
    mock_milvus.insert.assert_called_once()
    call_data = mock_milvus.insert.call_args[1]["data"]
    assert len(call_data) == 2


def test_write_to_milvus_entity_has_vector():
    mock_milvus = MagicMock()
    chunks = [
        DocumentChunk(doc_id="doc-1", chunk_index=0, text="hello"),
        DocumentChunk(doc_id="doc-1", chunk_index=1, text="world"),
    ]
    embeddings = np.ones((2, 384))
    write_to_milvus(mock_milvus, chunks, embeddings, collection="evalforge_chunks")
    call_data = mock_milvus.insert.call_args[1]["data"]
    for entity in call_data:
        assert "vector" in entity
        assert isinstance(entity["vector"], list)


def test_record_chunk_metadata_executes_insert():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    chunks = [
        DocumentChunk(doc_id="doc-1", chunk_index=0, text="chunk 0"),
        DocumentChunk(doc_id="doc-1", chunk_index=1, text="chunk 1"),
        DocumentChunk(doc_id="doc-1", chunk_index=2, text="chunk 2"),
    ]
    record_chunk_metadata(mock_conn, chunks, "run-1")
    # executemany should be called with 3 rows
    mock_cursor.executemany.assert_called_once()
    rows_arg = mock_cursor.executemany.call_args[0][1]
    assert len(rows_arg) == 3
    mock_conn.commit.assert_called_once()
