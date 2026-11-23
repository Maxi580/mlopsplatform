from typer.testing import CliRunner

from mlp_cli.main import app
from mlp_core import api_paths

from .test_endpoints import ENDPOINT

WEATHER = {
    "name": "weather",
    "description": "Says the weather.",
    "check_mode": "whole",
    "max_retries": 2,
    "window_size": 200,
    "code": "from harness import tool\n",
    "functions": [
        {"name": "weather", "role": "tool", "description": "Says the weather."},
        {"name": "short", "role": "check", "description": ""},
    ],
    "secret_names": ["API_TOKEN"],
    "endpoints": ["chat"],
}


def mlp(*args):
    return CliRunner().invoke(app, list(args))


def test_harnesses_lists_each_with_its_roles_tools_and_endpoints(logged_in, fake_api):
    fake_api.answers[api_paths.HARNESSES] = (200, [WEATHER])

    result = mlp("harnesses")

    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [
        "weather  [check, tool]  Says the weather.",
        "  tools: weather",
        "  used by: chat",
    ]


def test_create_sends_the_files_code_its_settings_and_secrets(logged_in, fake_api, tmp_path):
    fake_api.answers[api_paths.HARNESSES] = (201, WEATHER)
    file = tmp_path / "weather.py"
    file.write_text("from harness import tool\n")

    result = mlp(
        "harnesses", "create", "weather", "--file", str(file), "--check-mode", "stream",
        "--secret", "API_TOKEN=s3cret",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (
        api_paths.HARNESSES,
        {
            "name": "weather",
            "code": "from harness import tool\n",
            "check_mode": "stream",
            "secrets": {"API_TOKEN": "s3cret"},
        },
    )


def test_a_harness_the_runner_refuses_prints_the_python_error(logged_in, fake_api, tmp_path):
    fake_api.answers[api_paths.HARNESSES] = (422, {"detail": "ModuleNotFoundError: No module"})
    file = tmp_path / "broken.py"
    file.write_text("import nope\n")

    result = mlp("harnesses", "create", "broken", "--file", str(file))

    assert result.exit_code == 1
    assert "ModuleNotFoundError: No module" in result.output


def test_update_changes_only_what_it_names_and_an_empty_secret_removes_it(logged_in, fake_api):
    path = api_paths.HARNESS.format(name="weather")
    fake_api.answers[path] = (200, WEATHER)

    result = mlp("harnesses", "update", "weather", "--max-retries", "4", "--secret", "OLD=")

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (path, {"max_retries": 4, "secrets": {"OLD": None}})


def test_an_endpoint_starts_with_its_harnesses_and_system_prompt(logged_in, fake_api):
    fake_api.answers[api_paths.ENDPOINTS] = (201, ENDPOINT)

    result = mlp(
        "endpoints", "start", "hf:Qwen/Qwen3-0.6B", "--name", "chat",
        "--harness", "weather", "--harness", "json-enforcer", "--system-prompt", "Be brief.",
    )  # fmt: skip

    assert result.exit_code == 0, result.output
    sent = fake_api.received[-1][1]
    assert (sent["harnesses"], sent["system_prompt"]) == (["weather", "json-enforcer"], "Be brief.")


def test_a_running_endpoints_harnesses_change_and_its_system_prompt_stays(logged_in, fake_api):
    spec = {"model": "hf:Qwen/Qwen3-0.6B", "system_prompt": "Be brief.", "harnesses": ["old"]}
    fake_api.answers[api_paths.ENDPOINTS] = (200, [{**ENDPOINT, "spec": spec}])
    path = api_paths.ENDPOINT_HARNESSES.format(name="chat")
    fake_api.answers[path] = (200, ENDPOINT)

    result = mlp("endpoints", "harnesses", "chat", "weather", "python")

    assert result.exit_code == 0, result.output
    assert fake_api.received[-1] == (
        path,
        {"system_prompt": "Be brief.", "harnesses": ["weather", "python"], "harness_limits": {}},
    )
