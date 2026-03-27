"""Tests for evalforge.scorer."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from evalforge.scorer import (
    Score,
    fetch_traces,
    save_scores,
    score_heuristic,
    score_llm_judge,
)


# ──────────────────────────────────────────────
# score_heuristic tests
# ──────────────────────────────────────────────


def test_score_heuristic_relevance_full_match():
    chunks = [{"text": "RAG retrieval system for question answering", "doc_id": "d1"}]
    score = score_heuristic("RAG retrieval", chunks)
    assert score.relevance == 1.0


def test_score_heuristic_relevance_no_match():
    chunks = [{"text": "RAG is great for knowledge bases", "doc_id": "d1"}]
    score = score_heuristic("quantum computing", chunks)
    assert score.relevance == 0.0


def test_score_heuristic_completeness_full():
    chunks = [{"text": f"chunk {i}", "doc_id": "d1"} for i in range(5)]
    score = score_heuristic("some query", chunks, expected_k=5)
    assert score.completeness == 1.0


def test_score_heuristic_completeness_partial():
    chunks = [{"text": f"chunk {i}", "doc_id": "d1"} for i in range(3)]
    score = score_heuristic("some query", chunks, expected_k=5)
    assert 0.0 < score.completeness < 1.0


def test_score_heuristic_returns_score_dataclass():
    chunks = [{"text": "some text", "doc_id": "d1"}]
    score = score_heuristic("query text", chunks)
    assert isinstance(score, Score)
    assert score.method == "heuristic"


def test_score_heuristic_bounds():
    chunks = [{"text": "arbitrary chunk text with various words", "doc_id": "d1"}]
    score = score_heuristic("random query words", chunks)
    assert 0.0 <= score.faithfulness <= 1.0
    assert 0.0 <= score.relevance <= 1.0
    assert 0.0 <= score.completeness <= 1.0


# ──────────────────────────────────────────────
# score_llm_judge tests
# ──────────────────────────────────────────────


def test_score_llm_judge_calls_openai():
    mock_openai = MagicMock()
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "faithfulness: 8, relevance: 7, completeness: 9"
    mock_openai.chat.completions.create.return_value = mock_response

    chunks = [{"text": "RAG combines retrieval with generation", "doc_id": "d1"}]
    score_llm_judge("What is RAG?", chunks, "run-1", mock_openai)

    mock_openai.chat.completions.create.assert_called_once()


def test_score_llm_judge_parses_response():
    mock_openai = MagicMock()
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "faithfulness: 8, relevance: 7, completeness: 9"
    mock_openai.chat.completions.create.return_value = mock_response

    chunks = [{"text": "RAG combines retrieval with generation", "doc_id": "d1"}]
    score = score_llm_judge("What is RAG?", chunks, "run-1", mock_openai)

    assert abs(score.faithfulness - 0.8) < 1e-9
    assert abs(score.relevance - 0.7) < 1e-9
    assert abs(score.completeness - 0.9) < 1e-9


def test_score_llm_judge_method_field():
    mock_openai = MagicMock()
    mock_response = MagicMock()
    mock_response.choices[0].message.content = "faithfulness: 5, relevance: 5, completeness: 5"
    mock_openai.chat.completions.create.return_value = mock_response

    chunks = [{"text": "some context", "doc_id": "d1"}]
    score = score_llm_judge("some query", chunks, "run-1", mock_openai)

    assert score.method == "llm_judge"


# ──────────────────────────────────────────────
# save_scores tests
# ──────────────────────────────────────────────


def test_save_scores_inserts_all_scores():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value.__enter__.return_value

    scores = [
        Score(run_id="run-1", query=f"q{i}", faithfulness=0.8, relevance=0.7,
              completeness=0.6, method="heuristic")
        for i in range(4)
    ]
    save_scores(mock_conn, scores)

    mock_cursor.executemany.assert_called_once()
    rows_arg = mock_cursor.executemany.call_args[0][1]
    assert len(rows_arg) == 4
    mock_conn.commit.assert_called_once()


# ──────────────────────────────────────────────
# fetch_traces tests
# ──────────────────────────────────────────────


def test_fetch_traces_returns_list():
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value.__enter__.return_value
    mock_cursor.fetchall.return_value = [
        ("What is RAG?", "[]", "[]"),
        ("How does chunking work?", "[]", "[]"),
    ]

    result = fetch_traces(mock_conn, "run-123")

    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["query"] == "What is RAG?"
    assert result[1]["query"] == "How does chunking work?"
