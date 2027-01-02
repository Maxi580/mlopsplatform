from sqlalchemy import Engine, select

from mlp_api.finetuning.pipelines.kubeflow import Kubeflow
from mlp_api.finetuning.pipelines.lifecycle import cancel_pipeline, pipeline, unfinished
from mlp_api.serving.endpoints.lifecycle import stop_endpoint
from mlp_api.serving.endpoints.model_servers import ModelServers
from mlp_api.storage.database import open_database
from mlp_core import config
from mlp_core.tables import endpoint, not_stopped


def print_running_work() -> None:
    """`running-work`: one line per unfinished Pipeline and running Endpoint, for install.sh."""
    engine = open_database()
    pipelines, endpoints = find_running_work(engine)
    for row in pipelines:
        print(f"Pipeline {row.id} {row.name} ({row.status})")
    for row in endpoints:
        print(f"Endpoint {row.name} ({row.status})")
    engine.dispose()


def stop_running_work() -> None:
    """`stop-running-work`: stops every Endpoint and cancels every unfinished Pipeline."""
    engine, kubeflow, model_servers = open_database(), Kubeflow(), ModelServers()
    pipelines, endpoints = find_running_work(engine)
    # Endpoints first, as paused ones would come back once no Pipeline is left.
    for row in endpoints:
        stop_endpoint(engine, model_servers, row.name)
    for row in pipelines:
        # One still being submitted has no run yet; the restarted API marks it failed.
        if row.kubeflow_run_id is not None or row.status == config.WAITING_FOR_GPU:
            cancel_pipeline(engine, kubeflow, row.id)
    engine.dispose()


def find_running_work(engine: Engine) -> tuple[list, list]:
    """The unfinished Pipelines and the Endpoints that aren't stopped, oldest first."""
    with engine.connect() as connection:
        pipelines = connection.execute(select(pipeline).where(unfinished).order_by(pipeline.c.id))
        endpoints = connection.execute(select(endpoint).where(not_stopped).order_by(endpoint.c.id))
        return pipelines.all(), endpoints.all()
