import logging
import threading
import uuid
from datetime import UTC, datetime

from sqlalchemy import Engine, delete, insert, select, update

from mlp_api.gpu.cluster import failure_reason
from mlp_api.gpu.machines import find_gpu
from mlp_api.gpu.model_memory import find_model_memory
from mlp_api.gpu.queue import current_turn, endpoints_in
from mlp_api.serving.documents.registry import delete_endpoint_documents
from mlp_api.serving.endpoints.endpoint_model import EndpointModel, add_drafter, find_endpoint_model
from mlp_api.serving.endpoints.history_retention import delete_endpoint_history
from mlp_api.serving.endpoints.keys import new_endpoint_key
from mlp_api.serving.endpoints.manifests import endpoint_manifests
from mlp_api.serving.endpoints.model_servers import ModelServers
from mlp_api.serving.endpoints.profile import EndpointProfile, find_parameter_count
from mlp_api.serving.harnesses.endpoint_harnesses import refuse_unrunnable_harnesses
from mlp_core import config
from mlp_core.endpoint_spec import EndpointSpec, HarnessOptions, endpoint_gpu_share
from mlp_core.gpu_share import with_gpu_share
from mlp_core.tables import endpoint, not_stopped

logger = logging.getLogger(__name__)

# Start, stop and reconcile one at a time, so a name is never taken twice and a reconcile never
# sees an Endpoint between its row and its Deployment; the API runs as one replica.
endpoints_lock = threading.Lock()


class EndpointConflict(Exception):
    pass


def start_endpoint(
    state,
    name: str,
    spec: EndpointSpec,
    profile: EndpointProfile | None = None,
) -> dict:
    """The new Endpoint, pending until vLLM is ready, or paused until the GPU is free for it;
    ValueError if its model can't be served."""
    with endpoints_lock:
        # 1. The name is free until the Endpoint with it is deleted.
        if find_endpoint(state.engine, name) is not None:
            raise EndpointConflict(f"Endpoint {name} already exists; restart it or delete it first")

        # 2. What vLLM loads, pinned, on a GPU Share that can fit; the Harnesses it runs exist
        # and fit the model.
        spec, model = pin_endpoint_model(state, spec)
        refuse_unrunnable_harnesses(state.engine, spec, lambda: tool_parser(spec, model))
        spec = with_calculated_gpu_share(state, spec)
        refuse_impossible_gpu_share(state, spec)

        # 3. Its row first, so in-use checks and the reconciler know every Deployment.
        endpoint_uuid = uuid.uuid4().hex
        manifests = kubernetes_objects(state, name, endpoint_uuid, spec, model)
        with state.engine.begin() as connection:
            connection.execute(
                insert(endpoint).values(
                    name=name,
                    uuid=endpoint_uuid,
                    key=new_endpoint_key(),
                    owner=config.OWNER,
                    uses=model.references,
                    created_at=datetime.now(UTC),
                    **start_values(state, spec, model, manifests),
                    **(profile or EndpointProfile()).model_dump(),
                )
            )

        # 4. Its Kubernetes objects.
        return create_endpoint_objects(state, name, manifests)


def restart_endpoint(state, name: str, gpu_share: float | None = None) -> dict:
    """The stopped or failed Endpoint at its URL and key, on a new GPU Share if given; pending, or
    paused until the GPU is free for it."""
    with endpoints_lock:
        # 1. Only one that doesn't run.
        found = find_endpoint(state.engine, name)
        if found is None:
            raise LookupError(f"No Endpoint {name}")
        if found.status not in ("stopped", "failed"):
            raise EndpointConflict(f"Endpoint {name} is {found.status}; stop it first")

        # 2. What vLLM loads from the pinned spec, on the new or stored GPU Share.
        stored = EndpointSpec.model_validate(found.spec)
        if gpu_share is not None:
            stored = stored.model_copy(update={"gpu_memory_utilization": gpu_share})
        refuse_impossible_gpu_share(state, stored)
        spec, model = pin_endpoint_model(state, stored)
        refuse_unrunnable_harnesses(state.engine, spec, lambda: tool_parser(spec, model))

        # 3. Without a failed Endpoint's leftover objects.
        manifests = kubernetes_objects(state, name, found.uuid, spec, model)
        state.model_servers.delete_endpoint(name)
        with state.engine.begin() as connection:
            connection.execute(
                update(endpoint)
                .where(endpoint.c.id == found.id)
                .values(**start_values(state, spec, model, manifests))
            )

        # 4. Its Kubernetes objects under the same UUID.
        return create_endpoint_objects(state, name, manifests)


def pin_endpoint_model(state, spec: EndpointSpec) -> tuple[EndpointSpec, EndpointModel]:
    """The spec with its models pinned, and what vLLM loads: the served model and its drafter."""
    model = find_endpoint_model(
        spec.model, state.hugging_face, state.model_registry, state.object_store
    )
    pinned = {"model": model.references[0]}
    if spec.speculative:
        model, drafter = add_drafter(
            model,
            spec.speculative,
            state.hugging_face,
            state.model_registry,
            state.object_store,
        )
        pinned["speculative"] = spec.speculative.model_copy(update={"model": drafter})
    return spec.model_copy(update=pinned), model


def tool_parser(spec: EndpointSpec, model: EndpointModel) -> str | None:
    """The parser vLLM reads tool calls with: the override, else the model's (#16)."""
    return spec.tool_parser or model.vllm.tool_parser


def set_endpoint_harnesses(state, name: str, options: HarnessOptions) -> dict:
    """The Endpoint with its new system prompt, Harnesses and limits, live from the next request."""
    with endpoints_lock:
        found = find_endpoint(state.engine, name)
        if found is None:
            raise LookupError(f"No Endpoint {name}")
        spec = EndpointSpec.model_validate(found.spec)
        spec = spec.model_copy(update=dict(options))
        # The model's parser is looked up only for tools, as that asks Hugging Face.
        refuse_unrunnable_harnesses(
            state.engine, spec, lambda: tool_parser(spec, pin_endpoint_model(state, spec)[1])
        )
        with state.engine.begin() as connection:
            stored = spec.model_dump(mode="json", exclude_defaults=True)
            connection.execute(
                update(endpoint).where(endpoint.c.id == found.id).values(spec=stored)
            )
    return endpoint_summary(
        find_endpoint(state.engine, name), state.model_servers.environment.domain
    )


def with_calculated_gpu_share(state, spec: EndpointSpec) -> EndpointSpec:
    """The pinned spec with its GPU Share and length; Endpoints have no Hugging Face token."""
    memory = find_model_memory(
        spec.model, None, state.hugging_face, state.model_registry, state.object_store
    )
    return with_gpu_share(spec, memory, find_gpu(state.cluster), state.settings)


def refuse_impossible_gpu_share(state, spec: EndpointSpec) -> None:
    problem = state.settings.gpu_share_problem(endpoint_gpu_share(spec))
    if problem:
        raise ValueError(problem)


def preview_endpoint(state, spec: EndpointSpec) -> EndpointSpec:
    """The spec as a start would pin it, its GPU Share included; ValueError if it can't start."""
    pinned, model = pin_endpoint_model(state, spec)
    refuse_unrunnable_harnesses(state.engine, pinned, lambda: tool_parser(pinned, model))
    spec = with_calculated_gpu_share(state, pinned)
    refuse_impossible_gpu_share(state, spec)
    return spec


def kubernetes_objects(
    state, name: str, endpoint_uuid: str, spec: EndpointSpec, model: EndpointModel
) -> dict[str, dict]:
    # Only the API calls its own Endpoints, so they have no route, and their answers aren't traced.
    platform = name in config.PLATFORM_ENDPOINT_NAMES
    return endpoint_manifests(
        name,
        endpoint_uuid,
        spec,
        model,
        state.settings.gpu_request(endpoint_gpu_share(spec)),
        state.settings.object_store_size,
        state.model_servers.environment,
        None if platform else traces_experiment_id(state, name),
        routed=not platform,
    )


def start_values(state, spec: EndpointSpec, model: EndpointModel, manifests: dict) -> dict:
    """What its row holds from a start on; paused until its vLLM may start, often right away."""
    return {
        "spec": spec.model_dump(mode="json", exclude_defaults=True),
        "manifests": manifests,
        "status": "paused",
        "failure": None,
        # The Endpoint Proxy offers tools only where vLLM reads tool calls; the Router prefers the
        # larger model.
        "tool_parser": tool_parser(spec, model),
        "parameter_count": find_parameter_count(
            spec.model, state.hugging_face, state.model_registry, state.object_store
        ),
    }


def create_endpoint_objects(state, name: str, manifests: dict[str, dict]) -> dict:
    """The Endpoint at its URL, its vLLM started if the GPU is free for it; after a failure
    Kubernetes has none of its objects and it is stopped."""
    model_servers = state.model_servers
    try:
        model_servers.create_endpoint(manifests)
        if current_turn(state.engine) is None and can_load_model(state):
            start_model_server(state, find_endpoint(state.engine, name), datetime.now(UTC))
    except Exception as error:
        # Delete any half-created objects, so nothing serves without its route.
        model_servers.delete_endpoint(name)
        set_status(state.engine, name, "stopped")
        raise RuntimeError(f"Kubernetes did not create Endpoint {name}: {error}") from None
    return endpoint_summary(find_endpoint(state.engine, name), model_servers.environment.domain)


def can_load_model(state) -> bool:
    """Whether no other vLLM is starting or still leaving, as the next one would then misjudge the
    GPU's free memory."""
    if endpoints_in(state.engine, *config.ENDPOINT_STARTING_STATUSES):
        return False
    return len(state.cluster.gpu_pods()) <= len(endpoints_in(state.engine, "running"))


# The status last: if the API stops in between, the Endpoint is still paused and starts again.
def start_model_server(state, row, now: datetime) -> None:
    state.model_servers.create_endpoint(row.manifests)
    state.model_servers.start_model_server(row.manifests["deployment"])
    set_status(state.engine, row.name, "pending", started_at=now)


def traces_experiment_id(state, name: str) -> str | None:
    """The ID of the experiment the Endpoint's Request Traces go to; None if MLflow is down."""
    # Cached until its history is deleted, as the Endpoint Key check asks for each request.
    if name not in state.endpoint_experiments:
        try:
            experiment = config.ENDPOINT_HISTORY_EXPERIMENT.format(name=name)
            state.endpoint_experiments[name] = state.model_registry.experiment_id(experiment)
        except Exception:
            # Serving matters more than its traces.
            logger.warning("MLflow is unreachable, so Endpoint %s has no Request Traces", name)
            return None
    return state.endpoint_experiments[name]


def stop_endpoint(engine: Engine, model_servers: ModelServers, name: str) -> None:
    """Deletes the Endpoint's Kubernetes objects; LookupError if no Endpoint with the name runs."""
    with endpoints_lock:
        found = find_endpoint(engine, name)
        if found is None or found.status == "stopped":
            raise LookupError(f"No Endpoint {name} is running")
        model_servers.delete_endpoint(name)
        set_status(engine, name, "stopped")


def delete_endpoint(state, name: str) -> None:
    """Deletes the stopped Endpoint, its Documents and history; LookupError if there is none,
    ValueError if it runs."""
    engine = state.engine
    # The history goes under the lock, so an Endpoint started meanwhile keeps a fresh experiment.
    with endpoints_lock:
        with engine.begin() as connection:
            named = endpoint.c.name == name
            deleted = connection.execute(delete(endpoint).where(named, ~not_stopped)).rowcount
            if deleted:
                delete_endpoint_documents(connection, name)
        if deleted:
            delete_endpoint_history(state, name, datetime.now(UTC))
            return
    found = find_endpoint(engine, name)
    if found is None:
        raise LookupError(f"No Endpoint {name}")
    raise ValueError(f"Endpoint {name} is {found.status}; stop it first")


def list_endpoints(engine: Engine, domain: str) -> list[dict]:
    """Every Endpoint, stopped ones included, newest first; their URLs are under the domain."""
    with engine.connect() as connection:
        rows = connection.execute(select(endpoint).order_by(endpoint.c.id.desc())).all()
    return [endpoint_summary(row, domain) for row in rows]


def reconcile_endpoints(state) -> None:
    """Each Endpoint's status from its pods: gone is stopped, failed lasts until one is ready,
    paused until its turn."""
    engine, model_servers = state.engine, state.model_servers
    with endpoints_lock:
        with engine.connect() as connection:
            not_paused = endpoint.c.status != "paused"
            rows = connection.execute(select(endpoint).where(not_stopped, not_paused)).all()
        for row in rows:
            status = model_servers.endpoint_state(row.name) or "stopped"
            if status == config.ENDPOINT_CRASHING:
                fail_crashed_endpoint(state, row.name)
            elif status == "running":
                set_status(engine, row.name, status, failure=None)
            # Kubernetes keeps retrying a failed one, and a pause for training ends that.
            elif row.status != "failed":
                set_status(engine, row.name, status)


def fail_crashed_endpoint(state, name: str) -> None:
    """Marks it failed and says why; a log that can't be read is asked for again next round."""
    values = {}
    try:
        values["failure"] = failure_reason(
            state.model_servers.endpoint_logs(name), config.ENDPOINT_MEMORY_ADVICE
        )
    except Exception:
        logger.exception("Reading the log of crashed Endpoint %s failed", name)
    set_status(state.engine, name, "failed", **values)


def endpoint_summary(row, domain: str) -> dict:
    return {
        "name": row.name,
        "owner": row.owner,
        "model": row.spec["model"],
        "spec": row.spec,
        "gpu_share": row.spec["gpu_memory_utilization"],
        "status": row.status,
        "failure": row.failure,
        "url": config.ENDPOINT_URL.format(domain=domain, uuid=row.uuid),
        "key": row.key,
        "created_at": row.created_at.isoformat(),
        "judge": row.name == config.JUDGE_ENDPOINT_NAME,
        "decision_model": row.name == config.DECISION_MODEL_ENDPOINT_NAME,
        "profile": {"tags": row.tags or [], "notes": row.notes or []},
        # Read-only: what the API found out about it at start.
        "derived": {
            "parameter_count": row.parameter_count,
            "tools": row.tool_parser is not None,
            "max_model_len": row.spec.get("max_model_len"),
        },
        "judging": {
            "judged": row.judged,
            "every": row.judge_every,
            "max_per_hour": row.judge_max_per_hour,
        },
    }


def find_endpoint(engine: Engine, name: str):
    with engine.connect() as connection:
        return connection.execute(select(endpoint).where(endpoint.c.name == name)).first()


# A stopped Endpoint stays stopped; only a restart brings it back.
def set_status(engine: Engine, name: str, status: str, **values) -> None:
    with engine.begin() as connection:
        connection.execute(
            update(endpoint)
            .where(endpoint.c.name == name, not_stopped)
            .values(status=status, **values)
        )
