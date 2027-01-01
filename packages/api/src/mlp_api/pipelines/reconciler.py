import logging
import threading
from datetime import UTC, datetime

from sqlalchemy import Engine, select

from mlp_api.endpoints.history_retention import trim_endpoint_history
from mlp_api.endpoints.lifecycle import reconcile_endpoints
from mlp_api.endpoints.stats_history import sample_endpoint_stats
from mlp_api.harnesses.calls import trim_harness_calls
from mlp_api.harnesses.registry import load_harnesses_into_runner
from mlp_api.judge.lifecycle import reconcile_judge
from mlp_api.pipelines.failure import failure_reason
from mlp_api.pipelines.lifecycle import pipeline, pipeline_secret_name, set_pipeline, unfinished
from mlp_api.pipelines.mlflow_run import log_pipeline_request
from mlp_api.router.lifecycle import reconcile_router
from mlp_core import config

logger = logging.getLogger(__name__)


def reconcile_forever(state, stop: threading.Event) -> None:
    """Reconciles every RECONCILE_INTERVAL until `stop` is set; a failed round is retried."""
    while not stop.wait(config.RECONCILE_INTERVAL.total_seconds()):
        try:
            reconcile_once(state)
        except Exception:
            logger.exception("Reconciling failed")


def reconcile_once(state) -> None:
    """One round: Pipelines, Endpoints and the Runner follow their state."""
    now = datetime.now(UTC)
    reconcile_pipelines(state)
    reconcile_endpoints(state)
    try:
        reconcile_judge(state)
    except Exception:
        # The rest of the round goes on; the next one tries again.
        logger.exception("Keeping the Judge running failed")
    try:
        reconcile_router(state)
    except Exception:
        logger.exception("Keeping the hosted Decision Model running failed")
    sample_endpoint_stats(state, now)
    trim_endpoint_history(state, now)
    trim_harness_calls(state.engine, now)
    try:
        load_harnesses_into_runner(state)
    except Exception:
        logger.exception("Loading Harnesses into the Runner failed")


def reconcile_pipelines(state) -> None:
    """Copies Kubeflow run states into the Pipelines and deletes unneeded Secrets."""
    engine, cluster = state.engine, state.cluster
    # 1. The status of every unfinished Pipeline, from its run.
    for row in unfinished_pipelines(engine):
        if row.kubeflow_run_id is None:
            continue
        # One run Kubeflow can't read must not hold up the others.
        try:
            reconcile_pipeline(state, row)
        except Exception:
            logger.exception("Reconciling Pipeline %s failed", row.id)

    # 2. Secrets of finished or unknown Pipelines, and the backstop for old ones. Listed
    # before the Pipelines, since a Pipeline is stored before its Secret is created.
    secret_ages = cluster.secret_ages()
    needed = {pipeline_secret_name(row.id) for row in unfinished_pipelines(engine)}
    for name, age in secret_ages.items():
        if name not in needed or age > config.SECRET_MAX_AGE:
            cluster.delete_secret(name)


def reconcile_pipeline(state, row) -> None:
    """Copies the Pipeline's Kubeflow run state into its row."""
    engine, cluster = state.engine, state.cluster
    run = cluster.find_run(row.kubeflow_run_id)
    status = "failed" if run is None else config.PIPELINE_STATUSES.get(run.state, "pending")
    finished = status in config.FINISHED_STATUSES
    values = {"status": status}
    # The request goes to the MLflow Run when KFP first reports it, retried while unfinished.
    url = run and run.mlflow_run_url
    first_seen = url and row.mlflow_run_url is None
    if first_seen and (logged_pipeline_request(state, row, url) or finished):
        values["mlflow_run_url"] = url
    # Once, as a Pipeline that failed no longer comes here.
    if status == "failed":
        values["failure"] = (
            config.RUN_DELETED_FAILURE
            if run is None
            else failure_reason(cluster.failed_step_log(row.kubeflow_run_id), "Resume")
        )
    waiting = run is not None and not finished
    if waiting and cluster.is_waiting_for_gpu(row.kubeflow_run_id):
        values["status"] = config.WAITING_FOR_GPU
    set_pipeline(engine, row.id, **values)


def logged_pipeline_request(state, row, mlflow_run_url: str) -> bool:
    try:
        log_pipeline_request(state.model_registry, state.object_store, mlflow_run_url, row.request)
    except Exception:
        logger.exception("Logging Pipeline %s's request to MLflow failed", row.id)
        return False
    return True


def unfinished_pipelines(engine: Engine) -> list:
    query = select(pipeline).where(unfinished)
    with engine.connect() as connection:
        return connection.execute(query).all()
