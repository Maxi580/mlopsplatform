import json
import runpy
import socket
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
    """A local HTTP server answering each request with `answer(path, body)` as JSON."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.reply(answer(self.path, None))

        def do_POST(self):
            self.reply(
                answer(self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )

        def reply(self, found):
            content = json.dumps(found).encode()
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
def platform_urls(monkeypatch):
    """Fake SearXNG and Sandbox, whose URLs the Runner passes to Harness code."""
    searches, snippets = [], []

    def search(path, body):
        searches.append(path)
        results = [
            {"title": f"Result {i}", "url": f"https://example.com/{i}", "content": "..."}
            for i in range(30)
        ]
        return {"results": results}

    def sandbox(path, body):
        snippets.append(body)
        return [{"status": "ok", "stdout": "4\n", "stderr": ""}]

    with fake_service(search) as searxng, fake_service(sandbox) as sandbox_url:
        monkeypatch.setenv("SEARXNG_URL", searxng)
        monkeypatch.setenv("SANDBOX_URL", sandbox_url)
        yield searches, snippets


def test_subagents_hands_out_the_roles_prompt_and_refuses_unknown_roles(runner):  # noqa: F811
    async def scenario(routes, mcp):
        loaded = await load(routes, "subagents", built_in("subagents"))
        spawned = await call(
            mcp, "subagents.spawn_subagent", {"task": "Find X.", "role": "researcher"}
        )
        unknown = await call(mcp, "subagents.spawn_subagent", {"task": "t", "role": "poet"})
        return loaded.json()["functions"], spawned, unknown

    [function], spawned, unknown = runner(scenario)

    assert function["name"] == config.SUBAGENT_TOOL
    for role in ("researcher", "engineer", "reviewer", "planner", "writer"):
        assert role in function["description"]
    assert spawned["result"]["task"] == "Find X."
    assert spawned["result"]["system_prompt"].startswith("You are a researcher.")
    assert "role is one of researcher" in unknown["error"]


def test_web_search_asks_the_platforms_searxng_for_json(runner, platform_urls):  # noqa: F811
    searches, _ = platform_urls

    async def scenario(routes, mcp):
        await load(routes, "web-search", built_in("web_search"))
        return await call(mcp, "web-search.web_search", {"query": "gvisor", "max_results": 3})

    found = runner(scenario)

    assert [result["title"] for result in found["result"]] == ["Result 0", "Result 1", "Result 2"]
    assert searches == ["/search?q=gvisor&format=json"]


def test_python_runs_the_code_as_a_sandbox_snippet(runner, platform_urls):  # noqa: F811
    _, snippets = platform_urls

    async def scenario(routes, mcp):
        await load(routes, "python", built_in("python"))
        return await call(mcp, "python.run_python", {"code": "print(2 + 2)"})

    assert runner(scenario)["result"] == {"status": "ok", "stdout": "4\n", "stderr": ""}
    assert snippets == [[{"code": "print(2 + 2)"}]]


@pytest.mark.parametrize(
    ("url", "error"),
    [
        ("http://127.0.0.1:8000/", "is a private or local address"),
        ("http://10.0.0.1/", "is a private or local address"),
        ("file:///etc/passwd", "Only http and https URLs"),
    ],
)
def test_fetch_url_refuses_anything_but_public_web_pages(runner, url, error):  # noqa: F811
    async def scenario(routes, mcp):
        await load(routes, "fetch-url", built_in("fetch_url"))
        return await call(mcp, "fetch-url.fetch_url", {"url": url})

    assert error in runner(scenario)["error"]


def test_fetch_url_returns_a_page_as_markdown_cut_at_its_length(monkeypatch):
    fetch = runpy.run_path(str(config.HARNESSES_DIRECTORY / "fetch_url.py"))
    html = b"<html><body><h1>Title</h1><p>Some <b>bold</b> text.</p></body></html>"

    class Page:
        is_redirect, encoding, headers = False, "utf-8", {"content-type": "text/html"}

        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield html

    @contextmanager
    def stream(method, url, **options):
        yield Page()

    public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.215.14", 443))]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args: public)
    monkeypatch.setattr(fetch["httpx"], "stream", stream)

    text = fetch["fetch_url"]("https://example.com/", max_length=12)

    assert fetch["fetch_url"]("https://example.com/").strip().startswith("# Title")
    assert "Some bold text." in fetch["fetch_url"]("https://example.com/")
    assert len(text) == 12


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
    assert roles == ["prepare", "context", "tool", "check"]


def test_the_context_trimmer_shortens_tool_results_older_than_the_newest_three(runner):  # noqa: F811
    long = "x" * 600
    results = [{"role": "tool", "tool_call_id": str(i), "content": f"{i}{long}"} for i in range(5)]
    messages = [{"role": "user", "content": long}, *results]

    async def scenario(routes, mcp):
        await load(routes, "context-trimmer", built_in("context_trimmer"))
        return await call(mcp, "context-trimmer.shorten_old_tool_results", {"messages": messages})

    trimmed = runner(scenario)["result"]

    assert trimmed[0] == messages[0]
    shortened = [f"{i}{long}"[:500] + "…(shortened)" for i in (0, 1)]
    assert [message["content"] for message in trimmed[1:3]] == shortened
    assert trimmed[3:] == messages[3:]
