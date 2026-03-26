"""evalforge.scorer — LLM-based scoring for retrieved chunks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List


@dataclass
class Score:
    run_id: str
    query: str
    faithfulness: float    # 0.0 - 1.0
    relevance: float       # 0.0 - 1.0
    completeness: float    # 0.0 - 1.0
    method: str            # "heuristic" | "llm_judge"


def fetch_traces(pg_conn, run_id: str) -> List[dict]:
    """
    Return all retrieval_traces rows for run_id.
    Each dict: {query: str, retrieved_chunks: list, similarity_scores: list}.
    """
    sql = (
        "SELECT query, retrieved_chunks, similarity_scores "
        "FROM retrieval_traces WHERE run_id = %s"
    )
    with pg_conn.cursor() as cur:
        cur.execute(sql, (run_id,))
        rows = cur.fetchall()

    result = []
    for row in rows:
        query, chunks_raw, scores_raw = row
        chunks = json.loads(chunks_raw) if isinstance(chunks_raw, str) else chunks_raw
        scores = json.loads(scores_raw) if isinstance(scores_raw, str) else scores_raw
        result.append({
            "query": query,
            "retrieved_chunks": chunks,
            "similarity_scores": scores,
        })
    return result


def score_heuristic(
    query: str,
    retrieved_chunks: List[dict],
    expected_k: int = 5,
) -> Score:
    """
    Rule-based scoring:
    - relevance: fraction of query tokens found in any retrieved chunk text
    - faithfulness: normalised chunk retrieval density as proxy
    - completeness: 1.0 if len(retrieved_chunks) == expected_k else partial credit
    Returns a Score with method="heuristic".
    """
    if not query or not retrieved_chunks:
        return Score(
            run_id="",
            query=query,
            faithfulness=0.0,
            relevance=0.0,
            completeness=0.0,
            method="heuristic",
        )

    # Relevance: fraction of query tokens present in any chunk text
    query_tokens = set(query.lower().split())
    all_text = " ".join(c.get("text", "") for c in retrieved_chunks).lower()
    all_text_tokens = set(all_text.split())

    if query_tokens:
        matched = query_tokens & all_text_tokens
        relevance = len(matched) / len(query_tokens)
    else:
        relevance = 0.0

    # Faithfulness: use chunk count relative to expected_k as proxy
    faithfulness = min(1.0, len(retrieved_chunks) / max(expected_k, 1))

    # Completeness: ratio of retrieved chunks to expected_k
    completeness = min(1.0, len(retrieved_chunks) / expected_k)

    return Score(
        run_id="",
        query=query,
        faithfulness=max(0.0, min(1.0, faithfulness)),
        relevance=max(0.0, min(1.0, relevance)),
        completeness=max(0.0, min(1.0, completeness)),
        method="heuristic",
    )


def score_llm_judge(
    query: str,
    retrieved_chunks: List[dict],
    run_id: str,
    openai_client,
) -> Score:
    """
    LLM-as-judge: send structured prompt to OpenAI chat completions.
    Prompt asks model to rate faithfulness/relevance/completeness as 0-10 integers.
    Parse response and normalise to [0, 1].
    Returns a Score with method="llm_judge".
    """
    context = "\n\n".join(c.get("text", "") for c in retrieved_chunks)
    prompt = (
        f"You are an evaluation judge for a RAG system.\n\n"
        f"Query: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Rate the following on a scale of 0-10 (integers only):\n"
        f"- faithfulness: how faithfully the context answers the query\n"
        f"- relevance: how relevant the retrieved chunks are to the query\n"
        f"- completeness: how completely the context covers the query\n\n"
        f"Respond in this exact format:\n"
        f"faithfulness: <0-10>, relevance: <0-10>, completeness: <0-10>"
    )

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    content = response.choices[0].message.content
    faithfulness, relevance, completeness = _parse_llm_scores(content)

    return Score(
        run_id=run_id,
        query=query,
        faithfulness=faithfulness,
        relevance=relevance,
        completeness=completeness,
        method="llm_judge",
    )


def _parse_llm_scores(content: str) -> tuple[float, float, float]:
    """Extract faithfulness, relevance, completeness from LLM response and normalise to [0,1]."""
    faithfulness = 0.0
    relevance = 0.0
    completeness = 0.0

    for match in re.finditer(
        r"(faithfulness|relevance|completeness)\s*[:=]\s*(\d+(?:\.\d+)?)",
        content,
        re.IGNORECASE,
    ):
        key = match.group(1).lower()
        val = float(match.group(2)) / 10.0
        val = max(0.0, min(1.0, val))
        if key == "faithfulness":
            faithfulness = val
        elif key == "relevance":
            relevance = val
        elif key == "completeness":
            completeness = val

    return faithfulness, relevance, completeness


def save_scores(pg_conn, scores: List[Score]) -> None:
    """INSERT rows into the scores table; commit after all inserts."""
    sql = (
        "INSERT INTO scores (run_id, query, faithfulness, relevance, completeness, method) "
        "VALUES (%s, %s, %s, %s, %s, %s)"
    )
    rows = [
        (s.run_id, s.query, s.faithfulness, s.relevance, s.completeness, s.method)
        for s in scores
    ]
    with pg_conn.cursor() as cur:
        cur.executemany(sql, rows)
    pg_conn.commit()


def score_run(run_id: str, use_llm: bool = True) -> List[Score]:
    """
    Full scoring pipeline for a run_id: fetch traces -> heuristic + optional LLM scoring -> save.
    Returns all Score objects produced.
    """
    # TODO: replace with import from evalforge.db once available
    from evalforge.db import get_postgres_conn  # type: ignore

    pg_conn = get_postgres_conn()
    traces = fetch_traces(pg_conn, run_id)

    all_scores: List[Score] = []

    openai_client = None
    if use_llm:
        import openai
        openai_client = openai.OpenAI()

    for trace in traces:
        query = trace["query"]
        chunks = trace["retrieved_chunks"]

        h_score = score_heuristic(query, chunks)
        h_score.run_id = run_id
        all_scores.append(h_score)

        if use_llm and openai_client is not None:
            llm_score = score_llm_judge(query, chunks, run_id, openai_client)
            all_scores.append(llm_score)

    save_scores(pg_conn, all_scores)
    return all_scores


try:
    import click

    @click.command()
    @click.option("--run-id", required=True, help="run_id to score")
    @click.option("--no-llm", is_flag=True, default=False, help="Skip LLM-as-judge scoring")
    def cli(run_id: str, no_llm: bool) -> None:
        """CLI entry point: score a completed experiment run."""
        scores = score_run(run_id, use_llm=not no_llm)
        click.echo(f"Scoring complete. {len(scores)} scores produced.")

except ImportError:
    def cli(*args, **kwargs) -> None:  # type: ignore[misc]
        """CLI entry point (click not available)."""
        raise RuntimeError("click is required to use the CLI")


if __name__ == "__main__":
    cli()
