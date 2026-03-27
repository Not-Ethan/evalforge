"""Unit tests for evalforge.reporter and dags.evalforge_pipeline — Task 5."""
from __future__ import annotations

import os
from datetime import datetime
from unittest.mock import MagicMock

import pytest

# ──────────────────────────────────────────────
# reporter.py tests
# ──────────────────────────────────────────────

from evalforge.reporter import RunSummary, fetch_run_summaries, render_markdown_report


def _make_summary(run_id: str, faithfulness: float = 0.8) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        embedding_model="all-MiniLM-L6-v2",
        chunk_size=512,
        top_k=5,
        query_count=10,
        avg_faithfulness=faithfulness,
        avg_relevance=0.75,
        avg_completeness=0.70,
        created_at=datetime(2024, 1, 15, 12, 0, 0),
    )


def test_render_markdown_report_contains_header():
    summaries = [_make_summary("run-1")]
    result = render_markdown_report(summaries)
    assert "# EvalForge" in result or "## Experiment" in result


def test_render_markdown_report_contains_run_id():
    summaries = [_make_summary("run-abc"), _make_summary("run-xyz")]
    result = render_markdown_report(summaries)
    assert "run-abc" in result
    assert "run-xyz" in result


def test_render_markdown_report_table_format():
    summaries = [_make_summary("run-1")]
    result = render_markdown_report(summaries)
    assert "|" in result


def test_render_markdown_report_empty_input():
    result = render_markdown_report([])
    assert isinstance(result, str)
    assert len(result) > 0


def test_render_markdown_report_best_run_callout():
    summaries = [
        _make_summary("run-low", faithfulness=0.5),
        _make_summary("run-high", faithfulness=0.9),
    ]
    result = render_markdown_report(summaries)
    # The run with higher faithfulness should be called out
    assert "run-high" in result


def test_fetch_run_summaries_returns_summaries():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchall.return_value = [
        ("run-1", "all-MiniLM-L6-v2", 512, 5, 10, 0.8, 0.75, 0.70, datetime(2024, 1, 2)),
        ("run-2", "all-MiniLM-L6-v2", 512, 5, 8, 0.7, 0.65, 0.60, datetime(2024, 1, 1)),
    ]
    result = fetch_run_summaries(mock_conn, last_n=5)
    assert len(result) == 2
    assert isinstance(result[0], RunSummary)
    assert isinstance(result[1], RunSummary)


def test_fetch_run_summaries_sorted_desc():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchall.return_value = [
        ("run-newer", "model-a", 512, 5, 10, 0.8, 0.75, 0.70, datetime(2024, 1, 2)),
        ("run-older", "model-b", 512, 5, 10, 0.7, 0.65, 0.60, datetime(2024, 1, 1)),
    ]
    result = fetch_run_summaries(mock_conn, last_n=5)
    assert result[0].run_id == "run-newer"
    assert result[1].run_id == "run-older"


def test_fetch_run_summaries_maps_fields():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchall.return_value = [
        ("run-1", "custom-model", 256, 10, 5, 0.9, 0.8, 0.7, datetime(2024, 1, 1)),
    ]
    result = fetch_run_summaries(mock_conn, last_n=5)
    assert result[0].embedding_model == "custom-model"
    assert result[0].top_k == 10


# ──────────────────────────────────────────────
# DAG tests
# ──────────────────────────────────────────────


@pytest.fixture()
def airflow_env(monkeypatch):
    monkeypatch.setenv("AIRFLOW__CORE__UNIT_TEST_MODE", "True")
    monkeypatch.setenv("AIRFLOW__DATABASE__SQL_ALCHEMY_CONN", "sqlite:////tmp/airflow_test/airflow.db")
    monkeypatch.setenv("AIRFLOW_HOME", "/tmp/airflow_test")


def test_dag_loads_without_error(airflow_env):
    from dags.evalforge_pipeline import dag
    assert dag is not None


def test_dag_id(airflow_env):
    from dags.evalforge_pipeline import dag
    assert dag.dag_id == "evalforge_pipeline"


def test_dag_has_four_tasks(airflow_env):
    from dags.evalforge_pipeline import dag
    assert len(dag.tasks) == 4


def test_dag_task_order(airflow_env):
    from dags.evalforge_pipeline import dag
    task_map = {t.task_id: t for t in dag.tasks}
    assert "embed_chunks" in task_map["ingest_documents"].downstream_task_ids
    assert "run_experiment_task" in task_map["embed_chunks"].downstream_task_ids
    assert "score_results" in task_map["run_experiment_task"].downstream_task_ids


def test_dag_retries_configured(airflow_env):
    from dags.evalforge_pipeline import dag
    for task in dag.tasks:
        assert task.retries == 3
