import asyncio
import json
import os
import sys
import time

import httpx2
import pytest
from mcp import Client

from mlp_runner import server

CALCULATOR = '''
from harness import Block, Retry, check, prepare, tool


@tool
def add(a: int, b: int = 1) -> int:
    """Adds two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    print("adding", a, b)
    return a + b


@prepare
def with_json(request):
    return {**request, "response_format": {"type": "json_object"}}


@check
def no_secrets(text):
    if "password" in text:
        return Block("It names a password")
    return Retry("Say more") if len(text) < 3 else text.upper()


def helper():
    return "not offered"
'''


@pytest.fixture
def runner(settings_configmap_env, monkeypatch):
    """Runs a scenario against the Runner's routes and MCP server, in one event loop."""
    monkeypatch.setenv("runner_processes_per_harness", "2")
    monkeypatch.setenv("harness_tool_timeout_seconds", "1")
    server.settings.cache_clear()
    # Windows has no prlimit, and Python there needs SYSTEMROOT; on Linux, as in the cluster,
    # processes start as they do there.
    if sys.platform == "win32":
        start = asyncio.create_subprocess_exec

        def start_on_windows(prlimit, *command, env, **options):
            env = {**env, "SYSTEMROOT": os.environ["SYSTEMROOT"]}
            return start(*command[command.index("--") + 1 :], env=env, **options)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", start_on_windows)

    def run(scenario):
        async def with_clients():
            transport = httpx2.ASGITransport(app=server.app)
            async with (
                httpx2.AsyncClient(transport=transport, base_url="http://runner") as routes,
                Client(server.server) as mcp,
            ):
                try:
                    return await scenario(routes, mcp)
                finally:
                    for name in list(server.harnesses):
                        await routes.delete(f"/harnesses/{name}")

        return asyncio.run(with_clients())

    return run


async def load(routes, name, code=CALCULATOR, secrets=None, version="1"):
    body = {"code": code, "secrets": secrets or {}, "version": version}
    return await routes.put(f"/harnesses/{name}", json=body)


async def call(mcp, name, arguments):
    return (await mcp.call_tool(name, arguments)).structured_content


def test_a_loaded_harness_offers_its_decorated_functions_as_mcp_tools(runner):
    async def scenario(routes, mcp):
        loaded = await load(routes, "calc")
        return loaded, (await mcp.list_tools()).tools, (await routes.get("/harnesses")).json()

    loaded, tools, versions = runner(scenario)

    assert loaded.status_code == 200
    roles = {function["name"]: function["role"] for function in loaded.json()["functions"]}
    assert roles == {"add": "tool", "with_json": "prepare", "no_secrets": "check"}
    add = next(tool for tool in tools if tool.name == "calc.add")
    assert add.meta == {"role": "tool"}
    assert add.description == "Adds two numbers."
    assert add.input_schema["properties"]["a"] == {
        "description": "The first number.",
        "type": "integer",
    }
    assert add.input_schema["required"] == ["a"]
    assert {tool.name for tool in tools} == {"calc.add", "calc.with_json", "calc.no_secrets"}
    assert versions == {"calc": "1"}


def test_each_role_answers_with_its_result_what_it_printed_and_how_long_it_took(runner):
    async def scenario(routes, mcp):
        await load(routes, "calc")
        return (
            await call(mcp, "calc.add", {"a": 2}),
            await call(mcp, "calc.with_json", {"request": {"model": "m"}}),
            [
                await call(mcp, "calc.no_secrets", {"text": text})
                for text in ("ok", "fine", "password")
            ],
        )

    added, prepared, checked = runner(scenario)

    assert added["result"] == 3
    assert added["output"] == "adding 2 1\n"
    assert added["duration_ms"] >= 0
    assert prepared["result"] == {"model": "m", "response_format": {"type": "json_object"}}
    assert [found["result"] for found in checked] == [
        {"retry": "Say more"},
        {"text": "FINE"},
        {"block": "It names a password"},
    ]


def test_a_raising_call_answers_its_error_and_the_harness_keeps_serving(runner):
    async def scenario(routes, mcp):
        await load(routes, "calc")
        failed = await call(mcp, "calc.add", {"a": "x", "b": [1]})
        return failed, await call(mcp, "calc.add", {"a": 1})

    failed, after = runner(scenario)

    assert "TypeError" in failed["error"]
    assert after["result"] == 2


CONTEXT = """
from harness import context


@context
def last_two(messages):
    \"\"\"Keeps the newest two messages.\"\"\"
    return messages[-2:]


@context
def broken(messages):
    return "not messages"
"""


def test_a_context_function_gets_the_messages_and_answers_the_ones_the_model_sees(runner):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    longer = [{"role": "user", "content": "x"}, *messages]

    async def scenario(routes, mcp):
        loaded = await load(routes, "trim", CONTEXT)
        return (
            loaded.json()["functions"],
            (await mcp.list_tools()).tools,
            await call(mcp, "trim.last_two", {"messages": longer}),
            await call(mcp, "trim.broken", {"messages": messages}),
        )

    functions, tools, trimmed, broken = runner(scenario)

    roles = [(function["name"], function["role"]) for function in functions]
    assert roles == [("last_two", "context"), ("broken", "context")]
    offered = next(tool for tool in tools if tool.name == "trim.last_two")
    assert offered.meta == {"role": "context"}
    assert offered.input_schema["properties"]["messages"]["type"] == "array"
    assert trimmed["result"] == messages
    assert "@context returned str, not the list of messages" in broken["error"]


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("import not_a_module", "ModuleNotFoundError"),
        ("def nothing(): pass", "no @prepare, @context, @tool or @check function"),
        (CALCULATOR.replace("        b: The second number.\n", ""), "documents no b"),
    ],
)
def test_code_that_does_not_load_is_refused_and_the_old_version_keeps_running(runner, code, error):
    async def scenario(routes, mcp):
        await load(routes, "calc")
        refused = await load(routes, "calc", code, version="2")
        return (
            refused,
            (await routes.get("/harnesses")).json(),
            await call(mcp, "calc.add", {"a": 1}),
        )

    refused, versions, added = runner(scenario)

    assert refused.status_code == 422
    assert error in refused.json()["detail"]
    assert versions == {"calc": "1"}
    assert added["result"] == 2


def test_a_tool_over_its_timeout_fails_and_its_process_is_replaced(runner):
    slow = (
        CALCULATOR
        + '''
@tool
def wait(seconds: float) -> str:
    """Waits.

    Args:
        seconds: How long.
    """
    import time
    time.sleep(seconds)
    return "done"
'''
    )

    async def scenario(routes, mcp):
        await load(routes, "calc", slow)
        timed_out = await call(mcp, "calc.wait", {"seconds": 5})
        # Both processes answer again, the replaced one too.
        again = await asyncio.gather(*(call(mcp, "calc.add", {"a": 1}) for _ in range(4)))
        return timed_out, again

    timed_out, again = runner(scenario)

    assert timed_out["error"] == "timed out after 1 s"
    assert [found["result"] for found in again] == [2, 2, 2, 2]


def test_calls_run_at_once_on_the_harness_processes(runner):
    sleepy = CALCULATOR.replace('print("adding", a, b)', "import time; time.sleep(0.5)")

    async def scenario(routes, mcp):
        await load(routes, "calc", sleepy)
        started = time.monotonic()
        await asyncio.gather(call(mcp, "calc.add", {"a": 1}), call(mcp, "calc.add", {"a": 2}))
        return time.monotonic() - started

    assert runner(scenario) < 0.9


def test_harness_secrets_reach_its_processes_as_environment_variables(runner):
    code = '''
import os
from harness import tool


@tool
def token() -> str:
    """The token."""
    return os.environ["API_TOKEN"]
'''

    async def scenario(routes, mcp):
        await load(routes, "secretive", code, {"API_TOKEN": "s3cret"})
        return await call(mcp, "secretive.token", {})

    assert runner(scenario)["result"] == "s3cret"


def test_a_stopped_harness_is_no_longer_offered(runner):
    async def scenario(routes, mcp):
        await load(routes, "calc")
        stopped = await routes.delete("/harnesses/calc")
        return stopped, (await mcp.list_tools()).tools, await call(mcp, "calc.add", {"a": 1})

    stopped, tools, called = runner(scenario)

    assert stopped.status_code == 204
    assert tools == []
    assert called["error"] == "No Harness calc is loaded"
    assert json.dumps(called)
