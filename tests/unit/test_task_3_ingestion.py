"""Unit tests for evalforge.ingestion and evalforge.embeddings."""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Inject lightweight mocks for missing C-extension packages BEFORE importing
# any evalforge modules that import them at module level.
# ---------------------------------------------------------------------------

class _FakeRow:
    """Row from a fake 2-D array; supports .tolist()."""
    def __init__(self, data):
        self._data = list(data)

    def tolist(self):
        return [float(x) for x in self._data]


class _FakeArray:
    """Minimal ndarray replacement for testing."""
    def __init__(self, rows, cols, value=0.0):
        self._data = [[value] * cols for _ in range(rows)]
        self.shape = (rows, cols)

    def __getitem__(self, i):
        return _FakeRow(self._data[i])

    def tolist(self):
        return [list(row) for row in self._data]


# numpy mock
_np = types.ModuleType("numpy")
_np.ndarray = _FakeArray  # type: ignore[attr-defined]
_np.zeros = lambda shape, **kw: _FakeArray(shape[0], shape[1])  # type: ignore[attr-defined]
sys.modules.setdefault("numpy", _np)

# sentence_transformers mock (module + class)
_st_mod = types.ModuleType("sentence_transformers")
_st_mod.SentenceTransformer = MagicMock  # type: ignore[attr-defined]
sys.modules.setdefault("sentence_transformers", _st_mod)

# pymilvus mock
_milvus_mod = types.ModuleType("pymilvus")
_milvus_mod.MilvusClient = MagicMock  # type: ignore[attr-defined]
sys.modules.setdefault("pymilvus", _milvus_mod)

# psycopg2 mock
_psycopg2_mod = types.ModuleType("psycopg2")
sys.modules.setdefault("psycopg2", _psycopg2_mod)

# pymongo mock
_pymongo_mod = types.ModuleType("pymongo")
_pymongo_mod.MongoClient = MagicMock  # type: ignore[attr-defined]
sys.modules.setdefault("pymongo", _pymongo_mod)

# click mock — mirrors the real click API surface used in evalforge modules
_click_mod = types.ModuleType("click")
_click_mod.command = lambda *a, **kw: (lambda f: f)  # type: ignore[attr-defined]
_click_mod.option = lambda *a, **kw: (lambda f: f)   # type: ignore[attr-defined]
_click_mod.echo = print                               # type: ignore[attr-defined]
sys.modules.setdefault("click", _click_mod)

# ---------------------------------------------------------------------------
# Now it is safe to import evalforge modules
# ---------------------------------------------------------------------------
from evalforge.ingestion import (  # noqa: E402
    DocumentChunk,
    chunk_document,
    normalize_metadata,
    is_duplicate,
    checkpoint,
)
from evalforge.embeddings import (  # noqa: E402
    EmbeddingModel,
    write_to_milvus,
    record_chunk_metadata,
)


# ---------------------------------------------------------------------------
# chunk_document tests
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_chunk_document_basic(self):
        doc = {"_id": "d1", "content": "A" * 600}
        chunks = chunk_document(doc, chunk_size=200, overlap=20)
        assert len(chunks) == 4

    def test_chunk_document_returns_correct_doc_id(self):
        doc = {"_id": "d1", "content": "A" * 600}
        chunks = chunk_document(doc, chunk_size=200, overlap=20)
        assert all(c.doc_id == "d1" for c in chunks)

    def test_chunk_document_chunk_index_sequential(self):
        doc = {"_id": "d1", "content": "A" * 600}
        chunks = chunk_document(doc, chunk_size=200, overlap=20)
        assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]

    def test_chunk_document_overlap(self):
        doc = {"_id": "d1", "content": "A" * 600}
        chunks = chunk_document(doc, chunk_size=200, overlap=20)
        assert chunks[1].text[:20] == chunks[0].text[-20:]

    def test_chunk_document_short_text_returns_single_chunk(self):
        doc = {"_id": "d1", "content": "Hello"}
        chunks = chunk_document(doc, chunk_size=512)
        assert len(chunks) == 1

    def test_chunk_document_empty_text_returns_empty(self):
        doc = {"_id": "d1", "content": ""}
        chunks = chunk_document(doc, chunk_size=512)
        assert chunks == []


# ---------------------------------------------------------------------------
# normalize_metadata tests
# ---------------------------------------------------------------------------

class TestNormalizeMetadata:
    def test_normalize_metadata_strips_whitespace(self):
        doc = {"title": "  Hello  ", "_id": "x"}
        result = normalize_metadata(doc)
        assert result["title"] == "Hello"
        assert result["source"] == "x"

    def test_normalize_metadata_removes_none_values(self):
        doc = {"a": None, "b": "val", "_id": "x"}
        result = normalize_metadata(doc)
        assert "a" not in result

    def test_normalize_metadata_adds_source(self):
        doc = {"title": "Test", "_id": "doc-99"}
        result = normalize_metadata(doc)
        assert "source" in result
        assert result["source"] == str(doc["_id"])


# ---------------------------------------------------------------------------
# is_duplicate tests
# ---------------------------------------------------------------------------

class TestIsDuplicate:
    def test_is_duplicate_returns_true(self):
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = (1,)
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        result = is_duplicate(mock_conn, "doc-1", 0)
        assert result is True

    def test_is_duplicate_returns_false(self):
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = None
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        result = is_duplicate(mock_conn, "doc-1", 0)
        assert result is False


# ---------------------------------------------------------------------------
# checkpoint tests
# ---------------------------------------------------------------------------

class TestCheckpoint:
    def test_checkpoint_inserts_row(self):
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        checkpoint(mock_conn, "doc-1", 0)

        mock_cursor.execute.assert_called_once()
        mock_conn.commit.assert_called_once()


# ---------------------------------------------------------------------------
# EmbeddingModel tests
# ---------------------------------------------------------------------------

class TestEmbeddingModel:
    def test_embedding_model_encode_shape(self):
        mock_inner = MagicMock()
        mock_inner.encode.return_value = _FakeArray(2, 384)
        mock_inner.get_sentence_embedding_dimension.return_value = 384

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_inner):
            model = EmbeddingModel("all-MiniLM-L6-v2")
            result = model.encode(["hello", "world"])

        assert result.shape == (2, 384)

    def test_embedding_model_dim(self):
        mock_inner = MagicMock()
        mock_inner.get_sentence_embedding_dimension.return_value = 384

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_inner):
            model = EmbeddingModel("all-MiniLM-L6-v2")
            assert model.dim == 384


# ---------------------------------------------------------------------------
# write_to_milvus tests
# ---------------------------------------------------------------------------

class TestWriteToMilvus:
    def _make_chunks_and_embeddings(self, n: int = 2):
        chunks = [
            DocumentChunk(doc_id=f"doc-{i}", chunk_index=i, text=f"text {i}")
            for i in range(n)
        ]
        embeddings = _FakeArray(n, 384)
        return chunks, embeddings

    def test_write_to_milvus_calls_insert(self):
        mock_client = MagicMock()
        chunks, embeddings = self._make_chunks_and_embeddings(2)

        write_to_milvus(mock_client, chunks, embeddings)

        mock_client.insert.assert_called_once()
        call_kwargs = mock_client.insert.call_args
        # data can be passed as positional or keyword arg
        data = (
            call_kwargs.kwargs.get("data")
            or (call_kwargs.args[1] if len(call_kwargs.args) > 1 else None)
        )
        assert data is not None
        assert len(data) == 2

    def test_write_to_milvus_entity_has_vector(self):
        mock_client = MagicMock()
        chunks, embeddings = self._make_chunks_and_embeddings(2)

        write_to_milvus(mock_client, chunks, embeddings)

        call_kwargs = mock_client.insert.call_args
        data = (
            call_kwargs.kwargs.get("data")
            or (call_kwargs.args[1] if len(call_kwargs.args) > 1 else None)
        )
        for entity in data:
            assert "vector" in entity
            assert isinstance(entity["vector"], list)
            assert all(isinstance(v, float) for v in entity["vector"])


# ---------------------------------------------------------------------------
# record_chunk_metadata tests
# ---------------------------------------------------------------------------

class TestRecordChunkMetadata:
    def test_record_chunk_metadata_executes_insert(self):
        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        chunks = [
            DocumentChunk(doc_id="doc-1", chunk_index=i, text=f"chunk text {i}")
            for i in range(3)
        ]

        record_chunk_metadata(mock_conn, chunks, run_id="run-abc")

        # Either executemany was called once (with 3 rows) OR execute called >= 3 times
        used_executemany = mock_cursor.executemany.call_count >= 1
        used_execute = mock_cursor.execute.call_count >= 3
        assert used_executemany or used_execute

        mock_conn.commit.assert_called_once()
