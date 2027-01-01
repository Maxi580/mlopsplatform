import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mlp_core import config

from .test_runner import call, load, runner  # noqa: F401


def built_in(name: str) -> str:
    return (config.HARNESSES_DIRECTORY / f"{name}.py").read_text()


@contextmanager
def fake_service(answer):
    """A local HTTP server answering each POST with `answer(body)` as JSON."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = json.dumps(answer(body)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


@pytest.fixture
def snippets(monkeypatch):
    """What a fake Sandbox, whose URL the Runner passes to Harness code, was sent."""
    sent = []

    def sandbox(body):
        sent.append(body)
        return [{"status": "ok", "stdout": "4\n", "stderr": ""}]

    with fake_service(sandbox) as sandbox_url:
        monkeypatch.setenv("SANDBOX_URL", sandbox_url)
        yield sent


def test_python_runs_the_code_as_a_sandbox_snippet(runner, snippets):  # noqa: F811
    async def scenario(routes, mcp):
        await load(routes, "python", built_in("python"))
        return await call(mcp, "python.run_python", {"code": "print(2 + 2)"})

    assert runner(scenario)["result"] == {"status": "ok", "stdout": "4\n", "stderr": ""}
    assert snippets == [[{"code": "print(2 + 2)"}]]


def test_the_json_enforcer_asks_for_json_without_tools_and_retries_what_isnt(runner):  # noqa: F811
    request = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    tools = [{"type": "function", "function": {"name": "weather"}}]

    async def scenario(routes, mcp):
        await load(routes, "json-enforcer", built_in("json_enforcer"))
        return (
            await call(mcp, "json-enforcer.ask_for_json", {"request": request}),
            await call(mcp, "json-enforcer.ask_for_json", {"request": {**request, "tools": tools}}),
            await call(mcp, "json-enforcer.matches_schema", {"text": '{"answer": "yes"}'}),
            await call(mcp, "json-enforcer.matches_schema", {"text": "yes"}),
            await call(mcp, "json-enforcer.matches_schema", {"text": '{"other": 1}'}),
        )

    without_tools, with_tools, valid, not_json, wrong = runner(scenario)

    assert without_tools["result"]["response_format"]["type"] == "json_schema"
    assert "response_format" not in with_tools["result"]
    assert valid["result"] == {"text": '{"answer": "yes"}'}
    assert "answer with JSON matching this schema" in not_json["result"]["retry"]
    assert "'answer' is a required property" in wrong["result"]["retry"]


def test_the_empty_template_loads(runner):  # noqa: F811
    async def scenario(routes, mcp):
        return await load(routes, "template", built_in("template"))

    roles = [function["role"] for function in runner(scenario).json()["functions"]]
    assert roles == ["prepare", "tool", "check"]
