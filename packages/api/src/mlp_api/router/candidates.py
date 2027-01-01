from sqlalchemy import select

from mlp_api.endpoints.environment import endpoint_service_url
from mlp_api.endpoints.lifecycle import find_endpoint, traces_experiment_id
from mlp_api.endpoints.table import endpoint
from mlp_api.harnesses.endpoint_harnesses import proxy_harnesses_header
from mlp_api.router.settings import router_settings
from mlp_core import config


def router_candidates(state) -> dict:
    """What the Endpoint Proxy routes with: the Decision Model's prompt and address, None while
    it doesn't run, and each running Endpoint users started, as its Endpoint Key check names it."""
    engine = state.engine
    namespace = state.cluster.endpoint_environment.namespace
    settings = router_settings(engine)

    # 1. The Decision Model: a running Endpoint, or the hosted one.
    name = settings.decision_model.endpoint or config.DECISION_MODEL_ENDPOINT_NAME
    found = find_endpoint(engine, name)
    decision_model = None
    if found is not None and found.status == "running":
        decision_model = {"url": endpoint_service_url(name, namespace), "model": name}

    # 2. The candidates, without the platform's own Endpoints.
    with engine.connect() as connection:
        rows = connection.execute(
            select(endpoint)
            .where(
                endpoint.c.status == "running",
                endpoint.c.name.not_in(config.PLATFORM_ENDPOINT_NAMES),
            )
            .order_by(endpoint.c.name)
        ).all()
    candidates = [
        {
            "name": row.name,
            "parameter_count": row.parameter_count,
            "tags": row.tags or [],
            "notes": row.notes or [],
            "tools": row.tool_parser is not None,
            "max_model_len": row.spec.get("max_model_len"),
            "upstream": endpoint_service_url(row.name, namespace),
            "experiment": traces_experiment_id(state, row.name) or config.PROXY_UNTRACED,
            "harnesses": proxy_harnesses_header(engine, row),
        }
        for row in rows
    ]
    return {
        "prompt": f"{config.DECISION_PROMPT_FIXED}\n\n{settings.prompt}",
        "decision_model": decision_model,
        "candidates": candidates,
    }
