# ADR-003: CLI Reporter over GraphQL API

**Status:** Accepted  
**Date:** 2024-01-15

## Context

Experiment results (run summaries, faithfulness/relevance/completeness scores) need to be surfaced to users. Two delivery mechanisms were evaluated:

1. **CLI reporter** — a Click-based command (`python -m evalforge.reporter --last 5`) that queries Postgres and renders a markdown table to stdout or a file
2. **GraphQL API** — a server exposing queries like `experimentRuns(last: 5)` that clients (dashboards, notebooks) can call

## Decision

Use a **CLI reporter** that renders markdown to stdout or a file.

## Consequences

**Positive:**
- Zero operational overhead: no server process to deploy, monitor, or secure; the reporter is invoked on demand by analysts or the Airflow DAG's final step
- Markdown output integrates naturally with documentation pipelines (GitHub wikis, Confluence, Notion) — paste the output directly into a PR or report
- The Click CLI is consistent with the rest of the EvalForge module interfaces; no new patterns to learn
- Postgres queries are simple aggregations; a GraphQL layer would add resolver boilerplate with no query-complexity benefit for this use case

**Negative:**
- No real-time dashboard or multi-user concurrent access; each invocation re-queries Postgres
- Adding interactive filtering (date ranges, model comparisons) requires additional CLI flags rather than dynamic query variables
- A GraphQL API would enable external dashboards (Grafana, Retool) without re-querying Postgres from scripts, but this use case is out of scope for the current project phase
