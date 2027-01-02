import os
import threading
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sqlalchemy import text

from mlp_api.auth import routes as auth
from mlp_api.auth.session import require_login
from mlp_api.finetuning import routes as finetuning
from mlp_api.finetuning.pipelines.kubeflow import Kubeflow
from mlp_api.finetuning.pipelines.lifecycle import fail_unsubmitted_pipelines
from mlp_api.gpu import routes as gpu
from mlp_api.gpu.cluster import Cluster
from mlp_api.reconciler import reconcile_forever
from mlp_api.serving import routes as serving
from mlp_api.serving.endpoints.model_servers import ModelServers
from mlp_api.serving.harnesses.registry import seed_built_in_harnesses
from mlp_api.serving.harnesses.runner import Runner
from mlp_api.serving.judge.judging import judge_forever
from mlp_api.storage.database import open_database
from mlp_api.storage.hugging_face import HuggingFace
from mlp_api.storage.mlflow import MLflow
from mlp_api.storage.object_store import ObjectStore
from mlp_core import api_paths, config
from mlp_core.settings import Settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings()
    app.state.hugging_face = HuggingFace()
    app.state.object_store = ObjectStore()
    app.state.model_registry = MLflow()
    app.state.jwt_secret = os.environ["JWT_SECRET"]
    app.state.internal_token = os.environ[config.INTERNAL_TOKEN_ENV]
    app.state.runner = Runner()
    # In memory per client IP, which works because the API runs as one replica.
    app.state.failed_logins = defaultdict(list)
    # Endpoint name -> its previous `/metrics` reading, its day Run of the Stats History, and the
    # experiment its Request Traces go to.
    app.state.server_readings = {}
    app.state.endpoint_day_runs = {}
    app.state.endpoint_experiments = {}
    # Endpoint name -> the hour and how many of its answers the Judge scored in it.
    app.state.judgments = {}
    app.state.endpoint_history_trimmed_at = None
    app.state.cluster = Cluster()
    app.state.kubeflow = Kubeflow()
    app.state.model_servers = ModelServers()
    app.state.engine = open_database()
    fail_unsubmitted_pipelines(app.state.engine)
    seed_built_in_harnesses(app.state.engine)
    stop = threading.Event()
    for loop in (reconcile_forever, judge_forever):
        threading.Thread(target=loop, args=(app.state, stop), daemon=True).start()
    yield
    stop.set()
    app.state.engine.dispose()


app = FastAPI(title="MLOps Platform", lifespan=lifespan)
app.middleware("http")(require_login)
for part in (finetuning, serving, gpu, auth):
    app.include_router(part.router)


@app.get(api_paths.HEALTH, tags=["health"])
def health(request: Request) -> dict:
    with request.app.state.engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return {"status": "ok"}


# The platform settings, e.g. gpu_count, which the Web UI shows so users know what fits.
@app.get(api_paths.SETTINGS, tags=["settings"])
def platform_settings(request: Request) -> dict:
    return request.app.state.settings.model_dump()
