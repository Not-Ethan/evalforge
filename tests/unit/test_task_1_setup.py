"""Tests for task-1: project skeleton setup."""

import importlib
import os
import pytest
import yaml


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_package_imports():
    import evalforge
    assert hasattr(evalforge, "__version__")
    assert isinstance(evalforge.__version__, str)
    assert len(evalforge.__version__) > 0


def test_all_modules_importable():
    modules = [
        "evalforge.db",
        "evalforge.ingestion",
        "evalforge.embeddings",
        "evalforge.experiment",
        "evalforge.scorer",
        "evalforge.reporter",
    ]
    for mod in modules:
        imported = importlib.import_module(mod)
        assert imported is not None


def test_experiment_yaml_keys():
    path = os.path.join(PROJECT_ROOT, "config", "experiment.yaml")
    with open(path) as f:
        config = yaml.safe_load(f)
    exp = config["experiment"]
    assert "embedding_model" in exp
    assert "chunk_size" in exp
    assert "top_k" in exp
    assert "queries" in exp


def test_storage_yaml_keys():
    path = os.path.join(PROJECT_ROOT, "config", "storage.yaml")
    with open(path) as f:
        storage = yaml.safe_load(f)
    assert "postgres" in storage
    assert "mongodb" in storage
    assert "milvus" in storage


def test_storage_yaml_postgres_fields():
    path = os.path.join(PROJECT_ROOT, "config", "storage.yaml")
    with open(path) as f:
        storage = yaml.safe_load(f)
    pg = storage["postgres"]
    assert "host" in pg
    assert "port" in pg
    assert "dbname" in pg
    assert "user" in pg
    assert "password" in pg


def test_storage_yaml_milvus_fields():
    path = os.path.join(PROJECT_ROOT, "config", "storage.yaml")
    with open(path) as f:
        storage = yaml.safe_load(f)
    milvus = storage["milvus"]
    assert "host" in milvus
    assert "port" in milvus
    assert "collection" in milvus
    assert "dim" in milvus
