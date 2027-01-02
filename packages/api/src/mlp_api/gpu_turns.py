from contextlib import suppress
from datetime import UTC, datetime

from mlp_api.finetuning.pipelines.lifecycle import find_pipeline, set_pipeline
from mlp_api.finetuning.pipelines.reconciler import unfinished_pipelines
from mlp_api.finetuning.pipelines.start import run_name, start_run
from mlp_api.gpu.queue import current_turn, endpoints_in, gpu_queue_lock, next_turn, set_turn_state
from mlp_api.serving.endpoints.pausing import (
    pause_endpoints,
    restore_next_endpoint,
    still_answering,
    stop_model_servers,
)
from mlp_core import config


def move_gpu_queue(state, now: datetime) -> None:
    """Moves the GPU Queue on by what the cluster shows, so a restarted API just goes on."""
    engine = state.engine
    with gpu_queue_lock(engine) as locked:
        if not locked:
            return

        # 1. A Pipeline's turn ends once neither its run nor a pod is left.
        turn = current_turn(engine)
        if turn and turn.state == "running" and is_over(state, turn):
            set_turn_state(engine, turn, "restoring_endpoints", now)

        # 2. The next Pipeline goes before the Endpoints.
        turn, waiting = current_turn(engine), next_turn(engine)
        if (
            waiting
            and (turn is None or turn.state == "restoring_endpoints")
            and not other_run_unfinished(engine)
        ):
            if turn:
                set_turn_state(engine, turn, "done", now)
            set_turn_state(engine, waiting, "freeing_gpu", now)
            waiting = None

        # 3. It starts once the Endpoints made room.
        turn = current_turn(engine)
        if turn and turn.state == "freeing_gpu":
            start_when_free(state, turn, now)

        # 4. The Endpoints come back once no Pipeline has the GPU or waits for it.
        turn = current_turn(engine)
        restoring = turn and turn.state == "restoring_endpoints"
        if not waiting and (restoring or (turn is None and endpoints_in(engine, "paused"))):
            remaining = restore_next_endpoint(state, now)
            if restoring and not remaining:
                set_turn_state(engine, turn, "done", now)


def is_over(state, turn) -> bool:
    """Whether the turn's Pipeline finished, and its run and every pod on the GPU with it."""
    # 1. The Pipeline, which may have been deleted since.
    if not is_finished(state, turn):
        return False

    # 2. Its run; one goes on if Kubeflow took it while the Pipeline was cancelled or after the API
    # stopped waiting for the answer.
    kubeflow = state.kubeflow
    run_id = kubeflow.find_run_id(run_name(turn.pipeline_id, turn.pipeline_name))
    run = run_id and kubeflow.find_run(run_id)
    if run and config.PIPELINE_STATUSES.get(run.state) not in config.FINISHED_STATUSES:
        if run.state != "CANCELING":
            kubeflow.terminate_run(run_id)
        return False

    # 3. The pods.
    return not state.cluster.gpu_pods()


def is_finished(state, turn) -> bool:
    try:
        return find_pipeline(state.engine, turn.pipeline_id).status in config.FINISHED_STATUSES
    except LookupError:
        return True


# Kubeflow runs one Pipeline at a time, so behind one without GPU steps, e.g. a `distill` through an
# external API, pausing the Endpoints would only make them wait.
def other_run_unfinished(engine) -> bool:
    return any(row.kubeflow_run_id for row in unfinished_pipelines(engine))


def start_when_free(state, turn, now: datetime) -> None:
    """Pauses the Endpoints and starts the turn's Pipeline once they are gone, over many calls."""
    # 1. Its run may exist already, if the API stopped before it noted that.
    engine = state.engine
    run_id = state.kubeflow.find_run_id(run_name(turn.pipeline_id, turn.pipeline_name))
    if run_id is not None:
        set_pipeline(engine, turn.pipeline_id, status="pending", kubeflow_run_id=run_id)
        set_turn_state(engine, turn, "running", now)
        return

    # 2. No new requests; those let in just before show up at vLLM by the next call.
    if pause_endpoints(state):
        set_turn_state(engine, turn, "freeing_gpu", now)
        return

    # 3. The requests still running, for a while from the pause on.
    # SQLite, which tests use, keeps no time zone.
    waited = now - turn.since.replace(tzinfo=turn.since.tzinfo or UTC)
    if waited < config.ENDPOINT_PAUSE_TIMEOUT and still_answering(state):
        return

    # 4. The GPU empty.
    stop_model_servers(state)
    if state.cluster.gpu_pods():
        return

    # 5. The run, unless the Pipeline was cancelled meanwhile. If Kubeflow refuses it, the Pipeline
    # is failed and its turn ends like any other, as the run may exist even then.
    if not is_finished(state, turn):
        with suppress(RuntimeError):
            start_run(state, turn.pipeline_id)
    set_turn_state(engine, turn, "running", now)
