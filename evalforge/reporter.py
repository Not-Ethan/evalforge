"""evalforge.reporter — report generation and result persistence."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import click


@dataclass
class RunSummary:
    run_id: str
    embedding_model: str
    chunk_size: int
    top_k: int
    query_count: int
    avg_faithfulness: float
    avg_relevance: float
    avg_completeness: float
    created_at: datetime


def fetch_run_summaries(pg_conn, last_n: int = 5) -> List[RunSummary]:
    """
    Query Postgres for the last `last_n` runs joined with their mean scores.
    Returns list of RunSummary sorted by created_at descending.
    """
    sql = """
        SELECT
            r.run_id,
            r.config->>'embedding_model'        AS embedding_model,
            (r.config->>'chunk_size')::int      AS chunk_size,
            (r.config->>'top_k')::int           AS top_k,
            COUNT(DISTINCT rt.query)            AS query_count,
            COALESCE(AVG(s.faithfulness), 0.0)  AS avg_faithfulness,
            COALESCE(AVG(s.relevance), 0.0)     AS avg_relevance,
            COALESCE(AVG(s.completeness), 0.0)  AS avg_completeness,
            r.created_at
        FROM runs r
        LEFT JOIN retrieval_traces rt ON rt.run_id = r.run_id
        LEFT JOIN scores s ON s.run_id = r.run_id
        GROUP BY r.run_id, r.config, r.created_at
        ORDER BY r.created_at DESC
        LIMIT %s
    """
    cursor = pg_conn.cursor()
    cursor.execute(sql, (last_n,))
    rows = cursor.fetchall()

    summaries: List[RunSummary] = []
    for row in rows:
        summaries.append(
            RunSummary(
                run_id=row[0],
                embedding_model=row[1] or "",
                chunk_size=int(row[2] or 0),
                top_k=int(row[3] or 0),
                query_count=int(row[4] or 0),
                avg_faithfulness=float(row[5] or 0.0),
                avg_relevance=float(row[6] or 0.0),
                avg_completeness=float(row[7] or 0.0),
                created_at=row[8],
            )
        )
    return summaries


def render_markdown_report(summaries: List[RunSummary]) -> str:
    """
    Render a markdown string with:
    - A title header
    - A summary table (run_id | model | chunk_size | top_k | faithfulness | relevance | completeness)
    - A best-run callout (highest avg_faithfulness)
    Returns the complete markdown string.
    """
    if not summaries:
        return "# EvalForge Experiment Report\n\nNo runs found.\n"

    lines = [
        "# EvalForge Experiment Report\n",
        "## Experiment Summary\n",
        "| run_id | model | chunk_size | top_k | faithfulness | relevance | completeness |",
        "|--------|-------|------------|-------|--------------|-----------|--------------|",
    ]

    for s in summaries:
        lines.append(
            f"| {s.run_id} | {s.embedding_model} | {s.chunk_size} | {s.top_k}"
            f" | {s.avg_faithfulness:.3f} | {s.avg_relevance:.3f} | {s.avg_completeness:.3f} |"
        )

    best = max(summaries, key=lambda x: x.avg_faithfulness)
    lines.append(
        f"\n**Best run:** `{best.run_id}` with avg faithfulness `{best.avg_faithfulness:.3f}`\n"
    )

    return "\n".join(lines) + "\n"


@click.command()
@click.option("--last", default=5, show_default=True, help="Number of recent runs to include")
@click.option("--output", default=None, help="Output file path (default: print to stdout)")
def cli(last: int, output: Optional[str]) -> None:
    """CLI entry point: generate experiment summary report."""
    from evalforge.db import get_postgres_conn

    pg_conn = get_postgres_conn()
    summaries = fetch_run_summaries(pg_conn, last_n=last)
    report = render_markdown_report(summaries)

    if output:
        with open(output, "w") as fh:
            fh.write(report)
        click.echo(f"Report written to {output}")
    else:
        click.echo(report)


if __name__ == "__main__":
    cli()
