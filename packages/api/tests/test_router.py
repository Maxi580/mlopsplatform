import base64
import json
from datetime import UTC, datetime

import pytest

from mlp_api.serving.endpoints.pausing import pause_endpoints, restore_next_endpoint
from mlp_api.serving.router.lifecycle import reconcile_router
from mlp_core import api_paths, config

from .conftest import INTERNAL_TOKEN
from .test_endpoints import (
    PINNED_QWEN,
    QWEN,
    endpoints,
    make_status,
    pod,
    qwen_on_the_hub,  # noqa: F401
    reconcile,
    start,
)

HOSTED = config.DECISION_MODEL_ENDPOINT_NAME


def save(api, **settings):
    return api.put(api_paths.ROUTER, json=settings)


def router(api) -> dict:
    response = api.get(api_paths.ROUTER)
    assert response.status_code == 200, response.text
    return response.json()


def verify(api, key: str) -> int:
    headers = {"Authorization": f"Bearer {key}"}
    response = api.get(api_paths.VERIFY_ROUTER_KEY, headers=headers)
    return response


def candidates(api) -> dict:
    headers = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}
    response = api.get(api_paths.ROUTER_CANDIDATES, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


def rounds(api):
    reconcile(api)
    reconcile_router(api.app.state)


@pytest.fixture
def decision_model_on_the_hub(hugging_face, qwen_on_the_hub):  # noqa: F811
    hugging_face.models["Qwen/Qwen3-4B-Instruct-2507"] = hugging_face.models[QWEN]


def test_the_router_is_off_with_a_hosted_default_decision_model_and_prompt(logged_in_api):
    found = router(logged_in_api)

    assert found["enabled"] is False
    assert found["decision_model"] == {
        "endpoint": None,
        "host": config.DECISION_MODEL_DEFAULT,
        "gpu_memory_utilization": None,
    }
    assert found["prompt"] == config.DECISION_PROMPT_DEFAULT
    assert found["fixed_prompt"] == config.DECISION_PROMPT_FIXED
    assert found["url"] == "https://platform.test/router/v1"
    assert found["key"] and found["status"] is None


def test_switching_it_on_hosts_the_decision_model_without_route_or_tracing(
    logged_in_api, decision_model_on_the_hub, cluster
):
    response = save(logged_in_api, enabled=True)

    assert response.status_code == 200, response.text
    assert (response.json()["status"], response.json()["model"]) == (
        "pending",
        PINNED_QWEN.replace(QWEN, "Qwen/Qwen3-4B-Instruct-2507"),
    )
    assert "route" not in cluster.endpoints[HOSTED]
    [vllm] = pod(cluster, HOSTED)["containers"]
    assert not any(arg.startswith("--otlp") for arg in vllm["args"])
    [listed] = endpoints(logged_in_api)
    assert listed["decision_model"] is True


def test_a_hosted_decision_model_takes_the_gpu_share_entered(
    logged_in_api, decision_model_on_the_hub, cluster
):
    decision_model = {"host": config.DECISION_MODEL_DEFAULT, "gpu_memory_utilization": 0.25}

    save(logged_in_api, enabled=True, decision_model=decision_model)

    assert "0.25" in pod(cluster, HOSTED)["containers"][0]["args"]


def test_a_new_hosted_model_replaces_it_and_a_new_prompt_alone_keeps_it(
    logged_in_api, decision_model_on_the_hub, cluster
):
    save(logged_in_api, enabled=True)
    save(logged_in_api, enabled=True, prompt="Prefer German models.")
    kept = cluster.deleted_endpoints.copy()

    save(logged_in_api, enabled=True, decision_model={"host": f"hf:{QWEN}"})

    assert kept == []
    assert cluster.deleted_endpoints == [HOSTED]
    assert router(logged_in_api)["model"] == PINNED_QWEN


def test_switching_it_off_or_using_an_endpoint_removes_the_hosted_one(
    logged_in_api, decision_model_on_the_hub, cluster
):
    start(logged_in_api)
    make_status(logged_in_api, cluster, "running")
    save(logged_in_api, enabled=True)
    save(logged_in_api, enabled=True, decision_model={"endpoint": "chat"})

    assert HOSTED not in cluster.endpoints
    save(logged_in_api, enabled=True)
    save(logged_in_api, enabled=False)
    assert HOSTED not in cluster.endpoints
    rounds(logged_in_api)
    assert HOSTED not in cluster.endpoints


def test_a_hosted_decision_model_gone_after_a_crash_or_upgrade_is_started_again(
    logged_in_api, decision_model_on_the_hub, cluster
):
    save(logged_in_api, enabled=True)
    cluster.endpoints.clear()

    rounds(logged_in_api)

    assert HOSTED in cluster.endpoints


@pytest.mark.parametrize(
    "decision_model",
    [
        {"endpoint": "nobody"},
        {"endpoint": "chat"},
        {"endpoint": "judge"},
        {"endpoint": "chat", "host": f"hf:{QWEN}"},
        {},
        {"endpoint": "chat", "gpu_memory_utilization": 0.2},
    ],
)
def test_an_impossible_decision_model_is_refused(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    cluster,
    decision_model,  # noqa: F811
):
    start(logged_in_api)

    assert save(logged_in_api, enabled=True, decision_model=decision_model).status_code == 422
    assert router(logged_in_api)["enabled"] is False


def test_a_hosted_model_that_cant_be_served_leaves_the_router_off(logged_in_api, hugging_face):
    assert save(logged_in_api, enabled=True).status_code == 422
    assert router(logged_in_api)["enabled"] is False


def test_the_hosted_decision_model_cant_be_started_stopped_or_deleted_as_an_endpoint(
    logged_in_api, decision_model_on_the_hub, cluster
):
    assert start(logged_in_api, name=HOSTED).status_code == 409
    save(logged_in_api, enabled=True)

    assert logged_in_api.post(api_paths.STOP_ENDPOINT.format(name=HOSTED)).status_code == 409
    assert logged_in_api.delete(api_paths.ENDPOINT.format(name=HOSTED)).status_code == 409


def test_the_router_key_opens_the_router_only_while_it_is_on(
    logged_in_api, decision_model_on_the_hub, cluster
):
    key = router(logged_in_api)["key"]
    assert verify(logged_in_api, key).status_code == 404

    save(logged_in_api, enabled=True)

    opened = verify(logged_in_api, key)
    assert opened.status_code == 200
    assert opened.headers["x-mlp-upstream"] == config.PROXY_ROUTED
    assert verify(logged_in_api, "wrong").status_code == 401


def test_the_router_answers_503_while_every_endpoint_is_paused_for_training(
    logged_in_api, decision_model_on_the_hub, cluster
):
    start(logged_in_api)
    save(logged_in_api, enabled=True)
    key = router(logged_in_api)["key"]
    pause_endpoints(logged_in_api.app.state)

    response = verify(logged_in_api, key)
    assert response.status_code == 503
    assert response.headers["retry-after"] == "60"

    restore_next_endpoint(logged_in_api.app.state, datetime.now(UTC))
    make_status(logged_in_api, cluster, "running")
    assert verify(logged_in_api, key).status_code == 200


def test_a_refreshed_router_key_replaces_the_old_one(
    logged_in_api, decision_model_on_the_hub, cluster
):
    save(logged_in_api, enabled=True)
    old = router(logged_in_api)["key"]

    response = logged_in_api.post(api_paths.REFRESH_ROUTER_KEY)

    assert response.status_code == 200
    new = response.json()["key"]
    assert new != old and router(logged_in_api)["key"] == new
    assert verify(logged_in_api, old).status_code == 401
    assert verify(logged_in_api, new).status_code == 200


def test_the_candidates_are_the_running_endpoints_with_what_the_proxy_needs(
    logged_in_api, decision_model_on_the_hub, hugging_face, cluster
):
    hugging_face.parameters[QWEN] = 600
    notes = [{"label": "Strengths", "text": "SQL"}]
    start(logged_in_api, tags=["sql"], notes=notes, max_model_len=4096)
    make_status(logged_in_api, cluster, "running")
    save(logged_in_api, enabled=True, prompt="Prefer German models.")
    cluster.endpoint_states[HOSTED] = "running"
    rounds(logged_in_api)
    start(logged_in_api, name="old")

    found = candidates(logged_in_api)

    assert found["prompt"] == f"{config.DECISION_PROMPT_FIXED}\n\nPrefer German models."
    assert found["decision_model"] == {
        "url": f"http://endpoint-{HOSTED}.mlp.svc:8000",
        "model": HOSTED,
    }
    [chat] = found["candidates"]
    harnesses = json.loads(base64.b64decode(chat.pop("harnesses")))
    assert harnesses["endpoint"] == "chat"
    assert chat == {
        "name": "chat",
        "parameter_count": 600,
        "tags": ["sql"],
        "notes": notes,
        "tools": True,
        "max_model_len": 4096,
        "upstream": "http://endpoint-chat.mlp.svc:8000",
        "experiment": "endpoint/chat",
    }


def test_a_running_endpoint_as_decision_model_stays_a_candidate(
    logged_in_api,
    qwen_on_the_hub,  # noqa: F811
    cluster,  # noqa: F811
):
    start(logged_in_api)
    make_status(logged_in_api, cluster, "running")
    save(logged_in_api, enabled=True, decision_model={"endpoint": "chat"})

    found = candidates(logged_in_api)

    assert found["decision_model"]["model"] == "chat"
    assert [c["name"] for c in found["candidates"]] == ["chat"]


def test_a_decision_model_that_doesnt_run_is_none(
    logged_in_api, decision_model_on_the_hub, cluster
):
    save(logged_in_api, enabled=True)

    assert candidates(logged_in_api)["decision_model"] is None


def test_the_candidates_need_the_internal_token(logged_in_api):
    response = logged_in_api.get(
        api_paths.ROUTER_CANDIDATES, headers={"Authorization": "Bearer wrong"}
    )
    assert response.status_code == 401
