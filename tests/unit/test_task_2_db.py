import pytest
import sys
from unittest.mock import patch, MagicMock
import os

# Ensure tests run from the project root so relative config paths work
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "storage.yaml")

# Stub out unavailable third-party DB drivers at the module level so that
# lazy imports inside evalforge.db can be patched without ImportError.
_psycopg2_stub = MagicMock()
_pymongo_stub = MagicMock()
_pymilvus_stub = MagicMock()

sys.modules.setdefault("psycopg2", _psycopg2_stub)
sys.modules.setdefault("psycopg2.extensions", _psycopg2_stub.extensions)
sys.modules.setdefault("pymongo", _pymongo_stub)
sys.modules.setdefault("pymilvus", _pymilvus_stub)


def test_load_config_returns_dict():
    from evalforge.db import load_config
    cfg = load_config(CONFIG_PATH)
    assert isinstance(cfg, dict)
    assert "postgres" in cfg
    assert "mongodb" in cfg
    assert "milvus" in cfg


def test_load_config_postgres_has_required_keys():
    from evalforge.db import load_config
    cfg = load_config(CONFIG_PATH)
    pg = cfg["postgres"]
    for key in ("host", "port", "dbname", "user", "password"):
        assert key in pg, f"Missing key '{key}' in postgres config"


def test_get_postgres_conn_returns_connection():
    from evalforge.db import get_postgres_conn
    mock_conn = MagicMock()
    mock_psycopg2 = MagicMock()
    mock_psycopg2.connect.return_value = mock_conn
    with patch.dict(sys.modules, {"psycopg2": mock_psycopg2}):
        conn = get_postgres_conn(CONFIG_PATH)
    assert conn is mock_conn
    mock_psycopg2.connect.assert_called_once()
    _, kwargs = mock_psycopg2.connect.call_args
    assert "host" in kwargs
    assert "port" in kwargs
    assert "dbname" in kwargs
    assert "user" in kwargs
    assert "password" in kwargs


def test_get_mongo_client_returns_client():
    from evalforge.db import get_mongo_client
    mock_client = MagicMock()
    mock_mongo_cls = MagicMock(return_value=mock_client)
    mock_pymongo = MagicMock()
    mock_pymongo.MongoClient = mock_mongo_cls
    with patch.dict(sys.modules, {"pymongo": mock_pymongo}):
        client = get_mongo_client(CONFIG_PATH)
    assert client is mock_client
    mock_mongo_cls.assert_called_once()
    args, _ = mock_mongo_cls.call_args
    assert len(args) == 1
    assert "mongodb://" in args[0]


def test_get_milvus_client_returns_client():
    from evalforge.db import get_milvus_client
    mock_client = MagicMock()
    mock_milvus_cls = MagicMock(return_value=mock_client)
    mock_pymilvus = MagicMock()
    mock_pymilvus.MilvusClient = mock_milvus_cls
    with patch.dict(sys.modules, {"pymilvus": mock_pymilvus}):
        client = get_milvus_client(CONFIG_PATH)
    assert client is mock_client
    mock_milvus_cls.assert_called_once()
    _, kwargs = mock_milvus_cls.call_args
    assert "uri" in kwargs
    assert "localhost" in kwargs["uri"]
    assert "19530" in kwargs["uri"]


def test_init_schema_executes_create_tables():
    from evalforge.db import init_schema
    mock_cursor = MagicMock()
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    mock_milvus = MagicMock()
    mock_milvus.has_collection.return_value = True  # skip collection creation

    init_schema(mock_conn, mock_milvus)

    # Should call execute at least 4 times (one per table)
    assert mock_cursor.execute.call_count >= 4
    # Should commit
    mock_conn.commit.assert_called_once()


def test_init_schema_creates_milvus_collection():
    from evalforge.db import init_schema
    mock_cursor = MagicMock()
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    mock_milvus = MagicMock()
    mock_milvus.has_collection.return_value = False  # collection does not exist

    init_schema(mock_conn, mock_milvus, dim=384, collection="evalforge_chunks")

    mock_milvus.create_collection.assert_called_once()


def test_init_schema_idempotent_if_collection_exists():
    from evalforge.db import init_schema
    mock_cursor = MagicMock()
    mock_conn = MagicMock()
    mock_conn.cursor.return_value = mock_cursor
    mock_milvus = MagicMock()
    mock_milvus.has_collection.return_value = True  # collection already exists

    init_schema(mock_conn, mock_milvus, dim=384, collection="evalforge_chunks")

    mock_milvus.create_collection.assert_not_called()


def test_load_config_missing_file_raises():
    from evalforge.db import load_config
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent.yaml")
