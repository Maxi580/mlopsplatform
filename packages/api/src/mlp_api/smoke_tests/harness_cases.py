import json
import logging
import time

from sqlalchemy import select

from mlp_api.endpoints.lifecycle import (
    find_endpoint,
    start_endpoint,
    stop_endpoint,
    traces_experiment_id,
)
from mlp_api.endpoints.request_traces import request_content
from mlp_api.harnesses.registry import HarnessCreate, create_harness, find_harness
from mlp_api.harnesses.table import harness_call
from mlp_api.smoke_tests.traces import is_traced_in_full
from mlp_core import config
from mlp_core.endpoint_spec import EndpointSpec

logger = logging.getLogger(__name__)


def harness_case_result(state, smoke_test: str, case: str, model: str) -> str:
    """Starts, waits for or stops the case's Endpoint with its test Harnesses; its result so far."""
    name, planned = f"{smoke_test}-{case}", config.SMOKE_TEST_HARNESS_CASES[case]
    # 1. Its test Harnesses and Endpoint, created once.
    found = find_endpoint(state.engine, name)
    if found is None:
        try:
            harnesses = create_test_harnesses(state, smoke_test, planned["harnesses"])
            spec = EndpointSpec(model=model, harnesses=harnesses)
            start_endpoint(state, name, spec, smoke_test=True)
        except Exception:
            logger.exception("Smoke Test Endpoint %s did not start", name)
            return "failed"
        return "pending"
    if found.status in config.ENDPOINT_STARTING_STATUSES:
        return "pending"

    # 2. Passed once its chat is answered and traced, as the case asks; then it stops.
    passed = found.status == "running" and answers_through_harnesses(
        state, smoke_test, name, planned
    )
    if found.status != "stopped":
        stop_endpoint(state.engine, state.cluster, name)
    return "passed" if passed else "failed"


def create_test_harnesses(state, smoke_test: str, harnesses: dict) -> list[str]:
    """The Smoke Test's own copies of the Harnesses, so a user's edits can't change the case."""
    names = []
    for suffix, (source, check_mode) in harnesses.items():
        name = f"{smoke_test}-{suffix}"
        if find_harness(state.engine, name) is None:
            file = config.HARNESSES_DIRECTORY / source
            code = file.read_text() if source.endswith(".py") else source
            create_harness(state, HarnessCreate(name=name, code=code, check_mode=check_mode))
        names.append(name)
    return names


def answers_through_harnesses(state, smoke_test: str, name: str, planned: dict) -> bool:
    """Whether a chat through the Endpoint Proxy gets an answer, as the case says, in full."""
    # 1. The chat, and its trace with the answer.
    request = planned["request"]
    try:
        experiment_id = traces_experiment_id(state, name)
        trace_id = state.cluster.send_chat_request(name, request, experiment_id)
        if not is_traced_in_full(state.model_registry, trace_id, request):
            return False
        [trace] = state.model_registry.batch_get_traces([trace_id])
        answer = request_content(trace)["answer"]
    except Exception:
        logger.exception("Smoke Test Endpoint %s did not answer through its Harnesses", name)
        return False

    # 2. JSON with every check passed, or a call row of the Harness it runs.
    if "ran" not in planned:
        tags = state.model_registry.trace_info(trace_id).get("tags", {})
        return is_json(answer) and tags.get(config.HARNESS_STATUS_TAG) == "ok"
    suffix, role = planned["ran"]
    return bool(answer) and has_call_row(state, trace_id, f"{smoke_test}-{suffix}", role)


def is_json(text: str | None) -> bool:
    try:
        json.loads(text or "")
    except ValueError:
        return False
    return True


def has_call_row(state, trace_id: str, harness: str, role: str) -> bool:
    """Whether the proxy recorded such a call of the trace, which it posts once it answered."""
    query = select(harness_call.c.id).where(
        harness_call.c.trace_id == trace_id,
        harness_call.c.harness == harness,
        harness_call.c.role == role,
    )
    deadline = time.monotonic() + config.SMOKE_TEST_TRACE_TIMEOUT.total_seconds()
    while True:
        with state.engine.connect() as connection:
            if connection.execute(query).first():
                return True
        if time.monotonic() > deadline:
            logger.error("Smoke Test trace %s has no %s call of %s", trace_id, role, harness)
            return False
        time.sleep(config.SMOKE_TEST_TRACE_POLL_INTERVAL.total_seconds())
