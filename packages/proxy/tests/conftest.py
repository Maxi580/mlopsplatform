import asyncio
import json

import httpx
import httpx2
import mcp_types as types
import pytest
from fastapi.testclient import TestClient
from mcp.server import Server

from mlp_proxy import harness_calls, server, tool_loop

from .test_proxy import sse


@pytest.fixture
def vllm(monkeypatch):
    """The upstream vLLM: answers from `answers` by path, and records each request it got."""
    calls, answers = [], {}

    def answer(request: httpx2.Request) -> httpx2.Response:
        calls.append(request)
        status, body, content_type = answers[request.url.path]
        headers = {"content-type": content_type}
        return httpx2.Response(status, stream=httpx2.ByteStream(body), headers=headers)

    transport = httpx2.MockTransport(answer)
    monkeypatch.setattr(server, "client", httpx2.AsyncClient(transport=transport))
    return calls, answers


class FakeRunner:
    """The Runner as an MCP server: `functions` maps `<harness>.<function>` to what it does."""

    def __init__(self):
        self.functions = {}
        self.schemas = {}
        self.calls = []
        self.server = Server("runner", on_list_tools=self.list_tools, on_call_tool=self.call_tool)

    def add(self, name, function, parameters=None):
        self.functions[name] = function
        self.schemas[name] = parameters or {"type": "object", "properties": {}}

    async def list_tools(self, context, params):
        tools = [
            types.Tool(name=name, description=f"Does {name}.", input_schema=schema)
            for name, schema in self.schemas.items()
        ]
        return types.ListToolsResult(tools=tools)

    async def call_tool(self, context, params):
        self.calls.append((params.name, params.arguments))
        answer = self.functions[params.name](**params.arguments)
        if asyncio.iscoroutine(answer):
            answer = await answer
        answer = {"output": "", "duration_ms": 1, **answer}
        text = types.TextContent(type="text", text=json.dumps(answer))
        return types.CallToolResult(content=[text], structured_content=answer)


class FakeModel:
    """The Endpoint's vLLM in the tool loop: answers each chat from `replies`, streamed."""

    def __init__(self):
        self.replies = []
        self.requests = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        reply = self.replies.pop(0)
        if isinstance(reply, int):
            error = {"error": {"message": "max_tokens is too large", "code": reply}}
            return httpx.Response(reply, json=error)
        calls = [
            {
                "index": index,
                "id": f"call-{len(self.requests)}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index, (name, arguments) in enumerate(reply.get("tool_calls", []))
        ]
        delta = {"role": "assistant", "content": reply.get("content", "")}
        if calls:
            delta["tool_calls"] = calls
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "chat"}
        chunks = [
            {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**chunk, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        ]
        return httpx.Response(
            200, content=sse(*chunks), headers={"content-type": "text/event-stream"}
        )


@pytest.fixture
def runner(monkeypatch):
    fake = FakeRunner()
    monkeypatch.setattr(harness_calls, "runner", lambda: fake.server)
    return fake


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    client = httpx.AsyncClient(transport=httpx.MockTransport(fake.answer))
    monkeypatch.setattr(tool_loop, "model_client", client)
    return fake


@pytest.fixture
def rows(monkeypatch):
    """The harness call rows the proxy posts to the API, once posted."""
    posted = []

    async def post(found):
        posted.extend(found)

    monkeypatch.setattr(harness_calls, "post_harness_calls", post)
    return posted


@pytest.fixture
def proxy(spans):
    with TestClient(server.app) as client:
        yield client


@pytest.fixture
def spans(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(server, "tracer", lambda found: provider.get_tracer("test"))
    return exporter
