# ADR-005: Airflow over AWS Lambda for Scoring Jobs

**Status:** Accepted  
**Date:** 2024-01-15

## Context

The LLM-as-judge scoring step (`evalforge.scorer`) calls the OpenAI API once per (query, run) pair and can run independently of the retrieval step. Two execution environments were considered for this scoring workload:

1. **Airflow BashOperator** — scoring runs as a task within the existing `evalforge_pipeline` DAG, chained after `run_experiment_task`
2. **AWS Lambda** — each scoring invocation is a serverless function triggered by an SNS/SQS event when a new retrieval trace is written to Postgres

## Decision

Use **Airflow** (existing `score_results` task in the DAG) for the scoring step.

## Consequences

**Positive:**
- Keeps the entire pipeline in one place: the Airflow DAG is the single source of truth for pipeline orchestration, making the dependency graph (`ingest → embed → experiment → score`) explicit and auditable in one view
- No additional AWS infrastructure (Lambda, SQS, IAM roles, VPC configuration) required — reduces cost and operational surface area for a project that already runs on a self-hosted Airflow instance
- Retry logic (`retries=3`) and failure alerting are inherited from `default_args` with no extra code
- Lambda has a 15-minute execution limit; a large run with hundreds of queries and slow OpenAI responses could exceed this limit without chunking logic

**Negative:**
- Airflow tasks run sequentially within the DAG; Lambda could parallelize scoring across queries using concurrency, reducing wall-clock time for large query sets
- Serverless scoring would scale to zero between runs, avoiding idle resource consumption; Airflow workers are always-on
- Moving to Lambda later would require refactoring the scorer into a handler function and adding event-source mapping infrastructure
