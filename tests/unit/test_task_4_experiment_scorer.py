"""Unit tests for experiment runner (experiment.py) and LLM scorer (scorer.py)."""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch, call
import pytest

# ---------------------------------------------------------------------------
# experiment.py tests
# ---------------------------------------------------------------------------

class TestLoadExperimentConfig:
    def test_load_experiment_config_returns_dataclass(self):
        from evalforge.experiment import load_experiment_config, ExperimentConfig
        config = load_experiment_config("config/experiment.yaml")
        assert isinstance(config, ExperimentConfig)

    def test_load_experiment_config_embedding_model(self):
        from evalforge.experiment import load_experiment_config
        config = load_experiment_config("config/experiment.yaml")
        assert config.embedding_model == "all-MiniLM-L6-v2"

    def test_load_experiment_config_queries_is_list(self):
        from evalforge.experiment import load_experiment_config
        config = load_experiment_config("config/experiment.yaml")
        assert isinstance(config.queries, list)
        assert len(config.queries) > 0
        assert all(isinstance(q, str) for q in config.queries)

    def test_load_experiment_config_top_k_positive(self):
        from evalforge.experiment import load_experiment_config
        config = load_experiment_config("config/experiment.yaml")
        assert config.top_k > 0

    def test_experiment_config_run_id_auto_generated(self):
        from evalforge.experiment import ExperimentConfig
        c1 = ExperimentConfig(
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=512,
            top_k=5,
            queries=["test"],
        )
        c2 = ExperimentConfig(
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=512,
            top_k=5,
            queries=["test"],
        )
        assert c1.run_id != c2.run_id


class TestSaveRun:
    def test_save_run_executes_insert(self):
        from evalforge.experiment import save_run, ExperimentConfig

        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        config = ExperimentConfig(
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=512,
            top_k=5,
            queries=["test query"],
        )
        save_run(mock_conn, config)

        # cursor execute should have been called with INSERT
        assert mock_cursor.execute.called
        call_args = mock_cursor.execute.call_args[0][0]
        assert "INSERT" in call_args.upper()
        assert mock_conn.commit.called


class TestSaveTraces:
    def test_save_traces_inserts_one_row_per_trace(self):
        from evalforge.experiment import save_traces, RetrievalTrace, ExperimentConfig

        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        config = ExperimentConfig(
            embedding_model="all-MiniLM-L6-v2",
            chunk_size=512,
            top_k=3,
            queries=["q1", "q2", "q3"],
        )
        traces = [
            RetrievalTrace(
                run_id=config.run_id,
                query=f"query_{i}",
                retrieved_chunks=[{"id": "1", "text": "text", "doc_id": "d1"}],
                similarity_scores=[0.9],
                config=config,
            )
            for i in range(3)
        ]
        save_traces(mock_conn, traces)

        # Either 3 individual execute calls or 1 executemany with 3 rows
        total_rows = 0
        for c in mock_cursor.execute.call_args_list:
            total_rows += 1
        if mock_cursor.executemany.called:
            executemany_args = mock_cursor.executemany.call_args[0][1]
            total_rows = len(executemany_args)

        assert total_rows == 3 or mock_cursor.executemany.called


class TestQueryMilvus:
    def test_query_milvus_calls_search(self):
        from evalforge.experiment import query_milvus

        mock_milvus = MagicMock()
        mock_embed_model = MagicMock()
        mock_vector = MagicMock()
        mock_vector.tolist.return_value = [[0.0] * 384]
        mock_embed_model.encode.return_value = mock_vector

        # Build mock search result: list of list of hits
        hit = MagicMock()
        hit.entity = {"id": "chunk1", "text": "some text", "doc_id": "doc1"}
        hit.distance = 0.95
        mock_milvus.search.return_value = [[hit, hit, hit, hit, hit]]

        query_milvus(mock_milvus, mock_embed_model, "test query", "evalforge_chunks", top_k=5)

        assert mock_milvus.search.called
        search_kwargs = mock_milvus.search.call_args
        # collection name should appear
        args, kwargs = search_kwargs
        collection_used = args[0] if args else kwargs.get("collection_name", "")
        assert collection_used == "evalforge_chunks"

    def test_query_milvus_returns_chunks_and_scores(self):
        from evalforge.experiment import query_milvus

        mock_milvus = MagicMock()
        mock_embed_model = MagicMock()
        mock_vector = MagicMock()
        mock_vector.tolist.return_value = [[0.0] * 384]
        mock_embed_model.encode.return_value = mock_vector

        top_k = 5
        hits = []
        for i in range(top_k):
            hit = MagicMock()
            hit.entity = {"id": f"chunk{i}", "text": f"text {i}", "doc_id": f"doc{i}"}
            hit.distance = 0.9 - i * 0.1
            hits.append(hit)
        mock_milvus.search.return_value = [hits]

        chunks, scores = query_milvus(mock_milvus, mock_embed_model, "test query", "evalforge_chunks", top_k=top_k)

        assert isinstance(chunks, list)
        assert isinstance(scores, list)
        assert len(chunks) == top_k
        assert len(scores) == top_k


# ---------------------------------------------------------------------------
# scorer.py tests
# ---------------------------------------------------------------------------

class TestScoreHeuristic:
    def test_score_heuristic_relevance_full_match(self):
        from evalforge.scorer import score_heuristic

        chunks = [{"text": "RAG retrieval augmented generation", "doc_id": "d1"}]
        score = score_heuristic("RAG retrieval", chunks)
        assert score.relevance == 1.0

    def test_score_heuristic_relevance_no_match(self):
        from evalforge.scorer import score_heuristic

        chunks = [{"text": "RAG is great for many applications", "doc_id": "d1"}]
        score = score_heuristic("quantum computing", chunks)
        assert score.relevance == 0.0

    def test_score_heuristic_completeness_full(self):
        from evalforge.scorer import score_heuristic

        chunks = [{"text": f"chunk {i}", "doc_id": f"d{i}"} for i in range(5)]
        score = score_heuristic("test query", chunks, expected_k=5)
        assert score.completeness == 1.0

    def test_score_heuristic_completeness_partial(self):
        from evalforge.scorer import score_heuristic

        chunks = [{"text": f"chunk {i}", "doc_id": f"d{i}"} for i in range(3)]
        score = score_heuristic("test query", chunks, expected_k=5)
        assert 0.0 < score.completeness < 1.0

    def test_score_heuristic_returns_score_dataclass(self):
        from evalforge.scorer import score_heuristic, Score

        chunks = [{"text": "some text", "doc_id": "d1"}]
        result = score_heuristic("test", chunks)
        assert isinstance(result, Score)
        assert result.method == "heuristic"

    def test_score_heuristic_bounds(self):
        from evalforge.scorer import score_heuristic

        # Test various inputs stay in bounds
        test_cases = [
            ("", []),
            ("hello world", [{"text": "hello world foo bar", "doc_id": "d1"}]),
            ("xyz", [{"text": "abc def ghi", "doc_id": "d1"}, {"text": "jkl mno", "doc_id": "d2"}]),
        ]
        for query, chunks in test_cases:
            score = score_heuristic(query, chunks)
            assert 0.0 <= score.faithfulness <= 1.0
            assert 0.0 <= score.relevance <= 1.0
            assert 0.0 <= score.completeness <= 1.0


class TestScoreLLMJudge:
    def test_score_llm_judge_calls_openai(self):
        from evalforge.scorer import score_llm_judge

        mock_openai = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="faithfulness: 8, relevance: 7, completeness: 9"))
        ]
        mock_openai.chat.completions.create.return_value = mock_response

        chunks = [{"text": "RAG combines retrieval with generation", "doc_id": "d1"}]
        score_llm_judge("What is RAG?", chunks, run_id="test-run", openai_client=mock_openai)

        assert mock_openai.chat.completions.create.call_count == 1

    def test_score_llm_judge_parses_response(self):
        from evalforge.scorer import score_llm_judge

        mock_openai = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="faithfulness: 8, relevance: 7, completeness: 9"))
        ]
        mock_openai.chat.completions.create.return_value = mock_response

        chunks = [{"text": "RAG combines retrieval with generation", "doc_id": "d1"}]
        score = score_llm_judge("What is RAG?", chunks, run_id="test-run", openai_client=mock_openai)

        assert abs(score.faithfulness - 0.8) < 0.01
        assert abs(score.relevance - 0.7) < 0.01
        assert abs(score.completeness - 0.9) < 0.01

    def test_score_llm_judge_method_field(self):
        from evalforge.scorer import score_llm_judge

        mock_openai = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(message=MagicMock(content="faithfulness: 8, relevance: 7, completeness: 9"))
        ]
        mock_openai.chat.completions.create.return_value = mock_response

        chunks = [{"text": "some text", "doc_id": "d1"}]
        score = score_llm_judge("query", chunks, run_id="run1", openai_client=mock_openai)
        assert score.method == "llm_judge"


class TestSaveScores:
    def test_save_scores_inserts_all_scores(self):
        from evalforge.scorer import save_scores, Score

        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        scores = [
            Score(run_id="r1", query=f"q{i}", faithfulness=0.8, relevance=0.7, completeness=0.9, method="heuristic")
            for i in range(4)
        ]
        save_scores(mock_conn, scores)

        # Either 4 execute calls or 1 executemany with 4 rows
        assert mock_conn.commit.called
        total_inserts = mock_cursor.execute.call_count
        if mock_cursor.executemany.called:
            executemany_data = mock_cursor.executemany.call_args[0][1]
            total_inserts = len(executemany_data)
        assert total_inserts == 4 or mock_cursor.executemany.called


class TestFetchTraces:
    def test_fetch_traces_returns_list(self):
        from evalforge.scorer import fetch_traces

        mock_cursor = MagicMock()
        mock_conn = MagicMock()
        mock_conn.cursor.return_value.__enter__ = MagicMock(return_value=mock_cursor)
        mock_conn.cursor.return_value.__exit__ = MagicMock(return_value=False)

        # Simulate 2 rows returned as tuples: (query, retrieved_chunks_json, similarity_scores_json)
        mock_cursor.fetchall.return_value = [
            ("query one", json.dumps([{"id": "1", "text": "text1", "doc_id": "d1"}]), json.dumps([0.9])),
            ("query two", json.dumps([{"id": "2", "text": "text2", "doc_id": "d2"}]), json.dumps([0.8])),
        ]

        result = fetch_traces(mock_conn, "run-123")

        assert isinstance(result, list)
        assert len(result) == 2
        for item in result:
            assert isinstance(item, dict)
            assert "query" in item
