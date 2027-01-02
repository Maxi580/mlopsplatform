from dataclasses import asdict

from sqlalchemy import Engine

from mlp_api.auth.session import issue_step_token
from mlp_api.finetuning.model_cache.downloads import fetched_references
from mlp_api.finetuning.pipelines.compiler import Resume, compile_pipeline
from mlp_api.finetuning.pipelines.lifecycle import (
    create_pipeline,
    find_pipeline,
    pipeline_secret_name,
    set_pipeline,
)
from mlp_api.gpu.queue import join_gpu_queue
from mlp_core import config
from mlp_core.pipeline_request.schema import PipelineRequest


def submit_pipeline(
    state,
    request: PipelineRequest,
    secrets: dict[str, str],
    resumed_from: int | None = None,
    resume: Resume | None = None,
) -> int:
    """The new Pipeline's ID, once it waits for the GPU or, needing none, its Kubeflow run is
    submitted; RuntimeError if that failed."""
    # 1. The Pipeline, whose ID names its Secret and its step token.
    engine = state.engine
    pipeline_id = create_pipeline(
        engine,
        request.name,
        request.model_dump(mode="json"),
        resumed_from=resumed_from,
        resume=resume and asdict(resume),
    )

    # 2. Its Secret, which the reconciler deletes again if anything fails.
    if request.distill or request.sweep:
        secrets = {**secrets, "step_token": issue_step_token(state.jwt_secret, pipeline_id)}
    try:
        state.kubeflow.create_secret(pipeline_secret_name(pipeline_id), secrets)
    except Exception as error:
        raise fail_start(engine, pipeline_id, error) from None

    # 3. Its place in line, or its run right away.
    if needs_gpu(request):
        join_gpu_queue(engine, pipeline_id, request.name)
        set_pipeline(engine, pipeline_id, status=config.WAITING_FOR_GPU)
    else:
        start_run(state, pipeline_id)
    return pipeline_id


def needs_gpu(request: PipelineRequest) -> bool:
    """Whether any Stage uses the GPU; only a Teacher behind an external API doesn't."""
    stages = [stage for stage in config.STAGES if getattr(request, stage)]
    return stages != ["distill"] or not request.distill.api_url


def start_run(state, pipeline_id: int) -> None:
    """Submits the stored Pipeline's Kubeflow run; RuntimeError and failed if Kubeflow refused."""
    # 1. The run, compiled from the stored request.
    engine, kubeflow = state.engine, state.kubeflow
    row = find_pipeline(engine, pipeline_id)
    request = PipelineRequest.model_validate(row.request)
    resume = Resume(**(row.resume or {}))
    try:
        fetched = fetched_references(state, request)
        spec = compile_pipeline(
            pipeline_id, request, fetched, kubeflow.steps, state.settings, resume
        )
        run_id = kubeflow.submit_run(run_name(row.id, row.name), spec)
    except Exception as error:
        raise fail_start(engine, pipeline_id, error) from None

    # 2. Its ID; the GPU Queue ends the run if the Pipeline was cancelled meanwhile.
    set_pipeline(engine, pipeline_id, status="pending", kubeflow_run_id=run_id)


def fail_start(engine: Engine, pipeline_id: int, error: Exception) -> RuntimeError:
    """Marks the Pipeline failed; the error that says so."""
    failure = f"Kubeflow did not start Pipeline {pipeline_id}: {error}"
    set_pipeline(engine, pipeline_id, status="failed", failure=failure)
    return RuntimeError(failure)


def run_name(pipeline_id: int, pipeline_name: str) -> str:
    return f"{pipeline_name}-{pipeline_id}"
