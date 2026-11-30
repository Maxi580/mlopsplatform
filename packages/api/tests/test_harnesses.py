import base64
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import pytest

from mlp_api.harnesses.calls import trim_harness_calls
from mlp_api.harnesses.registry import load_harnesses_into_runner, seed_built_in_harnesses
from mlp_api.pipelines.hugging_face import HubModel
from mlp_core import api_paths, config

from .conftest import INTERNAL_TOKEN
from .test_endpoints import COMMIT, PINNED_QWEN, QWEN, start, stop, vllm_args

WEATHER = '''
from harness import Retry, check, tool


@tool
def weather(city: str) -> str:
    """Says the weather.

    Args:
        city: The city.
    """
    return "sunny"


@check
def short(text):
    return text if len(text) < 100 else Retry("Shorter")
'''


def create(api, name="weather", code=WEATHER, **settings):
    return api.post(api_paths.HARNESSES, json={"name": name, "code": code, **settings})


def harness(api, name="weather") -> dict:
    response = api.get(api_paths.HARNESS.format(name=name))
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def qwen_on_the_hub(logged_in_api, hugging_face):
    hugging_face.models[QWEN] = HubModel(commit=COMMIT, needs_remote_code=False, model_type="qwen3")


def test_the_built_in_harnesses_are_seeded_once_and_a_deleted_one_stays_deleted(
    logged_in_api, runner
):
    listed = logged_in_api.get(api_paths.HARNESSES).json()

    assert {found["name"] for found in listed} == set(config.BUILT_IN_HARNESSES)
    assert all(found["built_in"] for found in listed)
    logged_in_api.delete(api_paths.HARNESS.format(name="python"))
    seed_built_in_harnesses(logged_in_api.app.state.engine)
    assert "python" not in {
        found["name"] for found in logged_in_api.get(api_paths.HARNESSES).json()
    }


def test_the_runner_loads_every_harness_and_stops_deleted_ones(logged_in_api, runner):
    runner.harnesses["gone"] = {"code": "", "secrets": {}, "version": "1"}

    load_harnesses_into_runner(logged_in_api.app.state)

    assert set(runner.harnesses) == set(config.BUILT_IN_HARNESSES)
    subagents = harness(logged_in_api, "subagents")["functions"]
    assert [(f["name"], f["role"]) for f in subagents] == [("spawn_subagent", "tool")]
    # A second round finds every version loaded.
    runner.harnesses["subagents"]["code"] = "loaded"
    load_harnesses_into_runner(logged_in_api.app.state)
    assert runner.harnesses["subagents"]["code"] == "loaded"


def test_a_saved_harness_runs_in_the_runner_with_its_secrets_which_stay_write_only(
    logged_in_api, runner, cluster
):
    response = create(logged_in_api, secrets={"API_TOKEN": "s3cret"}, description="Weather.")

    assert response.status_code == 201, response.text
    saved = response.json()
    assert [(f["name"], f["role"]) for f in saved["functions"]] == [
        ("weather", "tool"),
        ("short", "check"),
    ]
    assert saved["functions"][0]["parameters"]["properties"]["city"] == {
        "description": "The city.",
        "type": "string",
    }
    assert saved["secret_names"] == ["API_TOKEN"]
    assert "s3cret" not in json.dumps(saved)
    assert runner.harnesses["weather"]["secrets"] == {"API_TOKEN": "s3cret"}
    assert cluster.harness_secrets("weather") == {"API_TOKEN": "s3cret"}


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("import not_a_module", "ModuleNotFoundError"),
        ("x = 1", "no @prepare, @context, @tool or @check function"),
        (WEATHER.replace("        city: The city.\n", ""), "documents no city"),
    ],
)
def test_code_that_does_not_load_is_refused_with_its_python_error(logged_in_api, code, error):
    response = create(logged_in_api, code=code)

    assert response.status_code == 422
    assert error in response.json()["detail"]
    assert logged_in_api.get(api_paths.HARNESS.format(name="weather")).status_code == 404


def test_a_name_is_taken_once(logged_in_api):
    create(logged_in_api)

    assert create(logged_in_api).status_code == 409


def test_an_edit_reloads_the_harness_and_changes_only_the_secrets_it_names(
    logged_in_api, runner, cluster
):
    create(logged_in_api, secrets={"KEEP": "a", "DROP": "b"})
    version = runner.harnesses["weather"]["version"]

    response = logged_in_api.put(
        api_paths.HARNESS.format(name="weather"),
        json={"check_mode": "stream", "window_size": 50, "secrets": {"DROP": None, "NEW": "c"}},
    )

    assert response.status_code == 200, response.text
    assert (response.json()["check_mode"], response.json()["window_size"]) == ("stream", 50)
    assert response.json()["secret_names"] == ["KEEP", "NEW"]
    assert runner.harnesses["weather"]["version"] != version
    assert cluster.harness_secrets("weather") == {"KEEP": "a", "NEW": "c"}


def test_an_edit_the_runner_refuses_keeps_the_harness_as_it_was(logged_in_api, runner):
    create(logged_in_api)

    response = logged_in_api.put(
        api_paths.HARNESS.format(name="weather"), json={"code": "raise ValueError('no')"}
    )

    assert response.status_code == 422
    assert "ValueError: no" in response.json()["detail"]
    assert harness(logged_in_api)["code"] == WEATHER


def test_a_save_while_the_runner_is_unreachable_fails(logged_in_api, runner):
    runner.reachable = False

    assert create(logged_in_api).status_code == 502


def test_restore_resets_a_built_in_to_its_shipped_code(logged_in_api, runner):
    shipped = harness(logged_in_api, "json-enforcer")["code"]
    logged_in_api.put(
        api_paths.HARNESS.format(name="json-enforcer"), json={"code": WEATHER, "max_retries": 5}
    )

    response = logged_in_api.post(api_paths.RESTORE_HARNESS.format(name="json-enforcer"))

    assert response.status_code == 200, response.text
    assert (response.json()["code"], response.json()["max_retries"]) == (shipped, 2)
    assert logged_in_api.post(api_paths.RESTORE_HARNESS.format(name="nope")).status_code == 404


def test_the_guide_and_the_empty_template_are_served(logged_in_api):
    guide = logged_in_api.get(api_paths.HARNESS_GUIDE)
    template = logged_in_api.get(api_paths.HARNESS_TEMPLATE)

    assert "@prepare" in guide.text and "x-mlp-harness-warning" in guide.text
    assert create(logged_in_api, name="fresh", code=template.text).status_code == 201


def test_an_endpoint_runs_its_harnesses_and_a_harness_in_use_cannot_be_deleted(
    logged_in_api, qwen_on_the_hub, runner, cluster
):
    create(logged_in_api)
    started = start(logged_in_api, harnesses=["weather"], system_prompt="Be brief.")

    assert started.status_code == 201, started.text
    assert started.json()["spec"]["harnesses"] == ["weather"]
    # The Endpoint Proxy runs them; vLLM never hears of them.
    assert not {"--harnesses", "--system-prompt"} & set(vllm_args(cluster))
    assert harness(logged_in_api)["endpoints"] == ["chat"]
    refused = logged_in_api.delete(api_paths.HARNESS.format(name="weather"))
    assert refused.status_code == 409
    assert "Endpoint chat" in refused.json()["detail"]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"harnesses": ["nope"]}, "No Harness nope"),
        ({"harnesses": ["weather", "weather-copy"]}, "both offer a tool weather"),
    ],
)
def test_an_endpoint_with_harnesses_it_cannot_run_is_refused(
    logged_in_api, qwen_on_the_hub, options, error
):
    create(logged_in_api)
    create(logged_in_api, name="weather-copy")

    response = start(logged_in_api, **options)

    assert response.status_code == 422
    assert error in response.json()["detail"]


def test_a_harness_tool_named_like_a_file_tool_is_refused(logged_in_api, qwen_on_the_hub):
    create(logged_in_api, name="files", code=WEATHER.replace("def weather", "def grep_documents"))

    response = start(logged_in_api, harnesses=["files"])

    assert response.status_code == 422
    assert "grep_documents is the name of a file tool for Documents" in response.json()["detail"]


def test_tools_need_a_tool_parser(logged_in_api, hugging_face):
    hugging_face.models[QWEN] = HubModel(commit=COMMIT, needs_remote_code=False, model_type="gpt2")
    create(logged_in_api)

    refused = start(logged_in_api, harnesses=["weather"])
    with_parser = start(logged_in_api, harnesses=["weather"], tool_parser="hermes")

    assert refused.status_code == 422
    assert "set Tool parser" in refused.json()["detail"]
    assert with_parser.status_code == 201, with_parser.text


def test_a_running_endpoints_harnesses_change_and_the_key_check_hands_them_to_the_proxy(
    logged_in_api, qwen_on_the_hub
):
    create(logged_in_api, check_mode="stream", window_size=80)
    chat = start(logged_in_api).json()
    options = {
        "system_prompt": "Be brief.",
        "harnesses": ["weather"],
        "harness_limits": {"tool_calls": 10},
    }

    changed = logged_in_api.put(api_paths.ENDPOINT_HARNESSES.format(name="chat"), json=options)
    path = urlsplit(chat["url"]).path
    headers = {
        "X-Forwarded-Uri": f"{path}/chat/completions",
        "Authorization": f"Bearer {chat['key']}",
    }
    checked = logged_in_api.get(api_paths.VERIFY_ENDPOINT_KEY, headers=headers)

    assert changed.status_code == 200, changed.text
    assert changed.json()["spec"]["harness_limits"] == {"tool_calls": 10}
    handed = json.loads(base64.b64decode(checked.headers["x-mlp-harnesses"]))
    assert handed == {
        "endpoint": "chat",
        "system_prompt": "Be brief.",
        "harnesses": [
            {
                "name": "weather",
                "check_mode": "stream",
                "max_retries": 2,
                "window_size": 80,
                "functions": [
                    {"name": "weather", "role": "tool"},
                    {"name": "short", "role": "check"},
                ],
            }
        ],
        "limits": {**config.HARNESS_LIMITS, "tool_calls": 10},
        # Resolved at start, so the proxy knows the model can call tools.
        "tool_parser": "hermes",
        "documents_version": None,
    }


def test_a_stopped_endpoint_keeps_its_harnesses_in_use_and_restarts_with_them(
    logged_in_api, qwen_on_the_hub
):
    create(logged_in_api)
    start(logged_in_api, harnesses=["weather"])
    stop(logged_in_api)

    refused = logged_in_api.delete(api_paths.HARNESS.format(name="weather"))
    restarted = logged_in_api.post(api_paths.RESTART_ENDPOINT.format(name="chat"))

    assert refused.status_code == 409
    assert restarted.status_code == 200, restarted.text
    assert restarted.json()["spec"]["harnesses"] == ["weather"]


def call(status="ok", time=None, **values) -> dict:
    return {
        "time": (time or datetime.now(UTC)).isoformat(),
        "harness": "weather",
        "endpoint": "chat",
        "trace_id": "tr-1",
        "role": "tool",
        "function": "weather",
        "status": status,
        "duration_ms": 10,
        **values,
    }


def test_the_proxys_harness_calls_make_the_overview_and_the_failed_calls(logged_in_api, api):
    create(logged_in_api)
    calls = [
        call(duration_ms=10),
        call(duration_ms=30),
        call("error", duration_ms=20, error="KeyError: 'x'", output="looking up x\n"),
    ]
    headers = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}
    logged_in_api.cookies.clear()

    posted = api.post(api_paths.HARNESS_CALLS, json=calls, headers=headers)
    refused = api.post(api_paths.HARNESS_CALLS, json=calls, headers={"Authorization": "Bearer x"})

    assert (posted.status_code, refused.status_code) == (204, 401)
    assert (
        api.get(api_paths.HARNESS_OVERVIEW.format(name="weather"), headers=headers).status_code
        == 401
    )
    api.post(api_paths.LOGIN, json={"password": "correct horse battery staple"})
    overview = api.get(api_paths.HARNESS_OVERVIEW.format(name="weather")).json()
    assert overview == {
        "calls": 3,
        "success_share": 2 / 3,
        "failures": 1,
        "median_duration_ms": 20,
    }
    [failed] = api.get(api_paths.HARNESS_FAILED_CALLS.format(name="weather")).json()
    assert (failed["error"], failed["output"]) == ("KeyError: 'x'", "looking up x\n")


def test_harness_calls_are_kept_30_days_and_deleted_with_their_harness(logged_in_api):
    create(logged_in_api)
    old = datetime.now(UTC) - timedelta(days=31)
    headers = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}
    logged_in_api.post(api_paths.HARNESS_CALLS, json=[call(time=old), call()], headers=headers)
    overview = api_paths.HARNESS_OVERVIEW.format(name="weather")

    trim_harness_calls(logged_in_api.app.state.engine, datetime.now(UTC))
    assert logged_in_api.get(overview).json()["calls"] == 1
    logged_in_api.delete(api_paths.HARNESS.format(name="weather"))
    assert logged_in_api.get(overview).json()["calls"] == 0


def test_an_endpoint_without_harnesses_is_handed_none(logged_in_api, qwen_on_the_hub):
    chat = start(logged_in_api, model=PINNED_QWEN).json()
    path = urlsplit(chat["url"]).path
    headers = {"X-Forwarded-Uri": f"{path}/models", "Authorization": f"Bearer {chat['key']}"}

    checked = logged_in_api.get(api_paths.VERIFY_ENDPOINT_KEY, headers=headers)

    handed = json.loads(base64.b64decode(checked.headers["x-mlp-harnesses"]))
    assert (handed["system_prompt"], handed["harnesses"]) == ("", [])
