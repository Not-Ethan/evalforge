"""dags.evalforge_pipeline — Airflow DAG for the EvalForge evaluation pipeline."""
from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "evalforge",
    "retries": 3,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
    "email": ["alerts@evalforge.local"],
}

with DAG(
    dag_id="evalforge_pipeline",
    default_args=default_args,
    schedule_interval="@daily",
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    catchup=False,
    params={"config_path": "config/experiment.yaml"},
) as dag:
    ingest_documents = BashOperator(
        task_id="ingest_documents",
        bash_command="python -m evalforge.ingestion --config {{ params.config_path }}",
        retries=3,
    )

    embed_chunks = BashOperator(
        task_id="embed_chunks",
        bash_command="python -m evalforge.embeddings --config {{ params.config_path }}",
        retries=3,
    )

    run_experiment_task = BashOperator(
        task_id="run_experiment_task",
        bash_command="python -m evalforge.experiment --config {{ params.config_path }}",
        retries=3,
    )

    score_results = BashOperator(
        task_id="score_results",
        bash_command="python -m evalforge.scorer --run-id latest",
        retries=3,
    )

    ingest_documents >> embed_chunks >> run_experiment_task >> score_results
