from typer.testing import CliRunner

from mlp_cli.main import app
from mlp_core import api_paths, config

from .conftest import TOKEN

ROUTER = {
    "enabled": False,
    "decision_model": {
        "endpoint": None,
        "host": config.DECISION_MODEL_DEFAULT,
        "gpu_memory_utilization": None,
    },
    "prompt": "Prefer specialists.",
    "fixed_prompt": config.DECISION_PROMPT_FIXED,
    "url": "https://platform.test/router/v1",
    "key": "router-key",
    "status": None,
    "model": None,
}
SETTINGS = {key: ROUTER[key] for key in ("enabled", "decision_model", "prompt")}


def mlp_router(*args):
    return CliRunner().invoke(app, ["router", *args])


def answering(fake_api, **changes):
    fake_api.answers[api_paths.ROUTER] = (200, {**ROUTER, **changes})


def test_on_switches_the_router_on_keeping_its_other_settings(logged_in, fake_api):
    answering(fake_api)

    result = mlp_router("on")

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (api_paths.ROUTER, {**SETTINGS, "enabled": True})
    assert "https://platform.test/router/v1" in result.output


def test_off_switches_it_off(logged_in, fake_api):
    answering(fake_api, enabled=True)

    assert mlp_router("off").exit_code == 0
    assert fake_api.received[-1] == (api_paths.ROUTER, {**SETTINGS, "enabled": False})


def test_show_prints_the_settings_url_and_decision_model(logged_in, fake_api):
    answering(fake_api, enabled=True, status="running", model="hf:Qwen/Qwen3-4B@abc")

    result = mlp_router("show")

    assert result.exit_code == 0, result.output
    for shown in ("on", ROUTER["url"], "hf:Qwen/Qwen3-4B@abc (running)", "Prefer specialists."):
        assert shown in result.output
    assert "router-key" not in result.output


def test_key_prints_the_router_key_and_refreshes_it(logged_in, fake_api):
    answering(fake_api)
    fake_api.answers[api_paths.REFRESH_ROUTER_KEY] = (200, {**ROUTER, "key": "new-key"})

    shown, refreshed = mlp_router("key"), mlp_router("key", "--refresh")

    assert shown.output == "router-key\n"
    assert refreshed.output == "new-key\n"
    assert fake_api.received[-1][0] == api_paths.REFRESH_ROUTER_KEY


def test_decision_model_uses_a_running_endpoint_or_hosts_a_base_model(logged_in, fake_api):
    answering(fake_api)

    endpoint = mlp_router("decision-model", "--endpoint", "chat")
    sent_endpoint = fake_api.received[-1][1]["decision_model"]
    hosted = mlp_router("decision-model", "--host", "hf:Qwen/Qwen3-1.7B", "--gpu-share", "0.2")
    sent_host = fake_api.received[-1][1]["decision_model"]

    assert endpoint.exit_code == hosted.exit_code == 0, endpoint.output
    assert sent_endpoint == {"endpoint": "chat"}
    assert sent_host == {"host": "hf:Qwen/Qwen3-1.7B", "gpu_memory_utilization": 0.2}


def test_decision_model_needs_exactly_one_choice(logged_in, fake_api):
    answering(fake_api)

    assert mlp_router("decision-model").exit_code != 0
    assert mlp_router("decision-model", "--endpoint", "a", "--host", "hf:x/y").exit_code != 0


def test_prompt_sets_the_editable_part_from_a_file(logged_in, fake_api, tmp_path):
    answering(fake_api)
    file = tmp_path / "prompt.txt"
    file.write_text("Prefer German models.\n", encoding="utf-8")

    result = mlp_router("prompt", str(file))

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (
        api_paths.ROUTER,
        {**SETTINGS, "prompt": "Prefer German models."},
    )


def test_router_commands_send_the_login_token(logged_in, fake_api):
    answering(fake_api)

    mlp_router("show")

    assert fake_api.received[-1] == (api_paths.ROUTER, f"Bearer {TOKEN}")
