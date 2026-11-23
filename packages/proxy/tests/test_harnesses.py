import asyncio
import base64
import json
import time

import httpx
import httpx2
import mcp_types as types
import pytest
from fastapi.testclient import TestClient
from mcp.server import Server

from mlp_core import config
from mlp_proxy import harness_calls, harnessed_answer, server, tool_loop

from .test_proxy import ANSWER, CHAT, ROUTED, sse

LIMITS = dict(config.HARNESS_LIMITS)


def harness(name, functions, check_mode="whole", max_retries=2, window_size=10) -> dict:
    """A Harness as the Endpoint Key check hands it over: function name -> role."""
    return {
        "name": name,
        "check_mode": check_mode,
        "max_retries": max_retries,
        "window_size": window_size,
        "functions": [{"name": f, "role": role} for f, role in functions.items()],
    }


def routed(*harnesses, system_prompt="", limits=None) -> dict:
    payload = {
        "endpoint": "chat",
        "system_prompt": system_prompt,
        "harnesses": list(harnesses),
        "limits": {**LIMITS, **(limits or {})},
    }
    return {**ROUTED, "X-Mlp-Harnesses": base64.b64encode(json.dumps(payload).encode()).decode()}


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


def finished(spans) -> dict:
    [span] = spans.get_finished_spans()
    return span.attributes


def wait_for(found: list, count: int = 1) -> list:
    deadline = time.monotonic() + 5
    while len(found) < count and time.monotonic() < deadline:
        time.sleep(0.01)
    return found


def chat(proxy, headers, **request):
    return proxy.post("/v1/chat/completions", json={**CHAT, **request}, headers=headers)


def events(response) -> list[tuple[str | None, dict | str]]:
    """Each server-sent event's name and data."""
    found = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        data = lines["data"]
        found.append((lines.get("event"), data if data == "[DONE]" else json.loads(data)))
    return found


def content(response) -> str:
    return "".join(
        choice["delta"].get("content", "")
        for name, data in events(response)
        if name is None and data != "[DONE]"
        for choice in data.get("choices", [])
    )


def test_an_endpoint_without_harnesses_passes_requests_through_byte_identical(proxy, vllm):
    calls, answers = vllm
    answers["/v1/chat/completions"] = (200, json.dumps(ANSWER).encode(), "application/json")
    body = b'{"model":"chat",  "messages":[{"role":"user","content":"Say hi."}]}'

    response = proxy.post("/v1/chat/completions", content=body, headers=routed())

    assert response.json() == ANSWER
    assert calls[0].content == body
    assert "x-mlp-harnesses" not in calls[0].headers


def test_a_system_prompt_alone_goes_first_and_the_rest_passes_through(proxy, vllm):
    calls, answers = vllm
    answers["/v1/chat/completions"] = (200, json.dumps(ANSWER).encode(), "application/json")
    request = {**CHAT, "messages": [{"role": "system", "content": "Mine."}, *CHAT["messages"]]}

    proxy.post("/v1/chat/completions", json=request, headers=routed(system_prompt="Be brief."))

    sent = json.loads(calls[0].content)
    assert sent["messages"][0] == {"role": "system", "content": "Be brief.\n\nMine."}
    assert sent["messages"][1:] == CHAT["messages"]


def test_prepares_run_in_order_and_checks_edit_the_answer(proxy, runner, model, rows, spans):
    runner.add("first.add_note", lambda request: {"result": {**request, "temperature": 0.9}})
    runner.add("second.add_note", lambda request: {"result": {**request, "top_p": 0.5}})
    runner.add("first.shout", lambda text: {"result": {"text": text.upper()}})
    runner.add("second.excite", lambda text: {"result": {"text": text + "!"}})
    model.replies = [{"content": "hi"}]
    first = harness("first", {"add_note": "prepare", "shout": "check"})
    second = harness("second", {"add_note": "prepare", "excite": "check"})

    response = chat(proxy, routed(first, second, system_prompt="Be brief."))

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "HI!"
    sent = model.requests[0]
    assert (sent["temperature"], sent["top_p"]) == (0.9, 0.5)
    assert sent["messages"][0] == {"role": "system", "content": "Be brief."}
    assert [name for name, _ in runner.calls] == [
        "first.add_note",
        "second.add_note",
        "first.shout",
        "second.excite",
    ]
    attributes = finished(spans)
    assert attributes["mlflow.traceTag.harness_status"] == "ok"
    assert json.loads(attributes["mlflow.spanOutputs"])["choices"][0]["message"]["content"] == "HI!"
    assert [row["role"] for row in wait_for(rows, 4)] == ["prepare", "prepare", "check", "check"]
    assert {row["endpoint"] for row in rows} == {"chat"}


def test_a_retry_answers_again_until_the_check_passes(proxy, runner, model, spans):
    runner.add(
        "json.valid",
        lambda text: {"result": {"text": text} if text.startswith("{") else {"retry": "not JSON"}},
    )
    model.replies = [{"content": "nope"}, {"content": "{}"}]

    response = chat(proxy, routed(harness("json", {"valid": "check"})))

    assert response.json()["choices"][0]["message"]["content"] == "{}"
    assert model.requests[1]["messages"][-2:] == [
        {"role": "assistant", "content": "nope"},
        {"role": "user", "content": "Your answer was rejected: not JSON. Answer again."},
    ]
    assert finished(spans)["mlflow.traceTag.harness_status"] == "retried"


def test_once_retries_run_out_the_last_answer_stays_with_a_warning(proxy, runner, model, spans):
    runner.add("json.valid", lambda text: {"result": {"retry": "not JSON"}})
    model.replies = [{"content": "one"}, {"content": "two"}]

    response = chat(proxy, routed(harness("json", {"valid": "check"}, max_retries=1)))

    assert response.json()["choices"][0]["message"]["content"] == "two"
    assert (
        response.headers["x-mlp-harness-warning"] == "json: retries ran out; the last answer stays"
    )
    assert finished(spans)["mlflow.traceTag.harness_status"] == "retries_exhausted"


def test_a_failing_harness_is_skipped_with_a_warning(proxy, runner, model, rows, spans):
    runner.add("broken.prepare", lambda request: {"error": "KeyError: 'x'", "output": "trying\n"})
    runner.add("broken.check", lambda text: {"error": "timed out after 2 s"})
    model.replies = [{"content": "hi"}]

    response = chat(proxy, routed(harness("broken", {"prepare": "prepare", "check": "check"})))

    assert response.json()["choices"][0]["message"]["content"] == "hi"
    assert response.headers["x-mlp-harness-warning"] == (
        "broken: prepare failed: KeyError: 'x' | broken: check failed: timed out after 2 s"
    )
    assert finished(spans)["mlflow.traceTag.harness_status"] == "failed"
    assert [(row["status"], row["output"]) for row in wait_for(rows, 2)] == [
        ("error", "trying\n"),
        ("error", ""),
    ]


def test_an_unreachable_runner_skips_every_harness(proxy, model, monkeypatch):
    monkeypatch.setattr(harness_calls, "runner", lambda: "http://runner.invalid:1/mcp")
    model.replies = [{"content": "hi"}]

    response = chat(proxy, routed(harness("guard", {"check": "check"})))

    assert response.json()["choices"][0]["message"]["content"] == "hi"
    assert (
        "guard: check failed: the Runner is unreachable"
        in response.headers["x-mlp-harness-warning"]
    )


def test_a_block_answers_422_naming_the_harness(proxy, runner, model, spans):
    runner.add("guard.check", lambda text: {"result": {"block": "It names a password"}})
    model.replies = [{"content": "the password is x"}]

    response = chat(proxy, routed(harness("guard", {"check": "check"})))

    assert response.status_code == 422
    assert response.json()["error"]["harness"] == "guard"
    assert "It names a password" in response.json()["error"]["message"]
    assert finished(spans)["mlflow.traceTag.harness_status"] == "blocked"


def test_stream_checks_edit_each_window_as_it_streams(proxy, runner, model):
    windows = []

    def mask(text):
        windows.append(text)
        return {"result": {"text": text.replace("secret", "******")}}

    runner.add("mask.check", mask)
    model.replies = [{"content": "the secret word is secret indeed"}]

    response = chat(
        proxy, routed(harness("mask", {"check": "check"}, "stream", window_size=10)), stream=True
    )

    assert content(response) == "the ****** word is ****** indeed"
    assert all(len(window) <= 10 for window in windows)
    assert "".join(windows) == "the secret word is secret indeed"
    assert events(response)[-1] == (None, "[DONE]")


def test_a_stream_check_blocks_mid_stream_with_an_error_event(proxy, runner, model):
    runner.add(
        "guard.check",
        lambda text: {"result": {"block": "rude"} if "rude" in text else {"text": text}},
    )
    model.replies = [{"content": "this starts fine but gets rude at the end"}]

    response = chat(
        proxy, routed(harness("guard", {"check": "check"}, "stream", window_size=10)), stream=True
    )

    assert response.status_code == 200
    assert content(response).startswith("this ")
    *_, (_, error), (_, done) = events(response)
    assert error["error"]["type"] == "harness_block"
    assert done == "[DONE]"


def test_a_completion_is_prepared_and_checked_too(proxy, runner, monkeypatch, spans):
    runner.add("shout.check", lambda text: {"result": {"text": text.upper()}})
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "object": "text_completion",
                "choices": [{"index": 0, "text": "hi", "finish_reason": "stop"}],
            },
        )

    monkeypatch.setattr(
        harnessed_answer, "vllm", httpx2.AsyncClient(transport=httpx2.MockTransport(answer))
    )

    response = proxy.post(
        "/v1/completions",
        json={"model": "chat", "prompt": "Say", "stream": True},
        headers=routed(harness("shout", {"check": "check"})),
    )

    assert sent[0]["stream"] is False
    assert [
        data["choices"][0]["text"] for _, data in events(response)[:-1] if data.get("choices")
    ] == ["HI", ""]


WEATHER = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


def tools_harness(*functions) -> dict:
    return harness("tools", dict.fromkeys(functions, "tool"))


def test_the_tool_loop_runs_harness_tools_until_the_model_answers(
    proxy, runner, model, rows, spans
):
    runner.add("tools.weather", lambda city: {"result": f"sunny in {city}"}, WEATHER)
    model.replies = [{"tool_calls": [("weather", {"city": "Rome"})]}, {"content": "It is sunny."}]

    response = chat(proxy, routed(tools_harness("weather")))

    assert response.json()["choices"][0]["message"] == {
        "role": "assistant",
        "content": "It is sunny.",
    }
    [offered] = model.requests[0]["tools"]
    assert offered["function"]["name"] == "weather"
    assert offered["function"]["parameters"]["properties"] == WEATHER["properties"]
    assert model.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1-0",
        "content": "sunny in Rome",
    }
    assert response.json()["usage"]["total_tokens"] == 30
    # The trace holds the request and the final answer only.
    output = json.loads(finished(spans)["mlflow.spanOutputs"])
    assert output["choices"][0]["message"]["content"] == "It is sunny."
    assert [(row["role"], row["function"]) for row in wait_for(rows)] == [("tool", "weather")]


def test_parallel_tool_calls_run_at_once(proxy, runner, model):
    async def slow(city):
        await asyncio.sleep(0.5)
        return {"result": city}

    runner.add("tools.weather", slow, WEATHER)
    model.replies = [
        {"tool_calls": [("weather", {"city": "Rome"}), ("weather", {"city": "Oslo"})]},
        {"content": "Done."},
    ]
    started = time.monotonic()

    response = chat(proxy, routed(tools_harness("weather")))

    assert response.json()["choices"][0]["message"]["content"] == "Done."
    assert time.monotonic() - started < 0.9
    assert sorted(args["city"] for _, args in runner.calls) == ["Oslo", "Rome"]


def test_a_tool_error_goes_to_the_model_which_carries_on(proxy, runner, model):
    runner.add("tools.weather", lambda city: {"error": "KeyError: 'Atlantis'"}, WEATHER)
    model.replies = [{"tool_calls": [("weather", {"city": "Atlantis"})]}, {"content": "No idea."}]

    response = chat(proxy, routed(tools_harness("weather")))

    assert response.json()["choices"][0]["message"]["content"] == "No idea."
    assert model.requests[1]["messages"][-1]["content"] == "error: KeyError: 'Atlantis'"


def test_a_call_to_a_client_tool_goes_back_to_the_client_and_the_loop_goes_on_after(
    proxy, runner, model
):
    runner.add("tools.weather", lambda city: {"result": "sunny"}, WEATHER)
    client_tool = {
        "type": "function",
        "function": {"name": "book", "parameters": {"type": "object"}},
    }
    model.replies = [{"tool_calls": [("book", {"day": "Monday"})]}, {"content": "Booked."}]

    handed = chat(proxy, routed(tools_harness("weather")), tools=[client_tool])
    message = handed.json()["choices"][0]["message"]
    resumed = chat(
        proxy,
        routed(tools_harness("weather")),
        tools=[client_tool],
        messages=[
            *CHAT["messages"],
            message,
            {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "ok"},
        ],
    )

    assert handed.json()["choices"][0]["finish_reason"] == "tool_calls"
    assert message["tool_calls"][0]["function"] == {
        "name": "book",
        "arguments": '{"day": "Monday"}',
    }
    assert {tool["function"]["name"] for tool in model.requests[0]["tools"]} == {"weather", "book"}
    assert resumed.json()["choices"][0]["message"]["content"] == "Booked."
    assert model.requests[1]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "call-1-0",
        "content": "ok",
    }


def test_a_client_tool_named_like_a_harness_tool_is_refused(proxy, runner, model):
    runner.add("tools.weather", lambda city: {"result": "sunny"}, WEATHER)
    client_tool = {"type": "function", "function": {"name": "weather", "parameters": {}}}

    response = chat(proxy, routed(tools_harness("weather")), tools=[client_tool])

    assert response.status_code == 400


SUBAGENT = {
    "type": "object",
    "properties": {"task": {"type": "string"}, "role": {"type": "string"}},
}


def test_a_subagent_answers_from_a_fresh_conversation_on_the_same_model(proxy, runner, model, rows):
    runner.add(
        "subagents.spawn_subagent",
        lambda task, role: {"result": {"system_prompt": f"You are a {role}.", "task": task}},
        SUBAGENT,
    )
    model.replies = [
        {"tool_calls": [("spawn_subagent", {"task": "Find X.", "role": "researcher"})]},
        {"content": "X is 4."},
        {"content": "The researcher says X is 4."},
    ]

    response = chat(proxy, routed(harness("subagents", {"spawn_subagent": "tool"})), stream=True)

    assert model.requests[1]["messages"] == [
        {"role": "system", "content": "You are a researcher."},
        {"role": "user", "content": "Find X."},
    ]
    assert model.requests[2]["messages"][-1]["content"] == "X is 4."
    assert content(response) == "The researcher says X is 4."
    names = [name for name, _ in events(response) if name]
    assert names == ["tool_call", "subagent_start", "subagent_end", "tool_result"]
    assert {row["role"] for row in wait_for(rows, 2)} == {"tool", "subagent"}


def test_a_subagent_deeper_than_the_limit_answers_422(proxy, runner, model):
    runner.add(
        "subagents.spawn_subagent",
        lambda task, role: {"result": {"system_prompt": "Go.", "task": task}},
        SUBAGENT,
    )
    model.replies = [{"tool_calls": [("spawn_subagent", {"task": "t", "role": "planner"})]}]
    subagents = harness("subagents", {"spawn_subagent": "tool"})

    response = chat(proxy, routed(subagents, limits={"subagent_depth": 0}))

    assert response.status_code == 422
    assert response.json() == {
        "error": {"type": "harness_limit", "limit": "subagent_depth", "max": 0, "used": 1}
    }


def test_a_request_over_its_model_call_limit_answers_422(proxy, runner, model):
    runner.add("tools.weather", lambda city: {"result": "sunny"}, WEATHER)
    model.replies = [{"tool_calls": [("weather", {"city": "Rome"})]}] * 3

    response = chat(proxy, routed(tools_harness("weather"), limits={"model_calls": 2}))

    assert response.status_code == 422
    assert response.json()["error"] == {
        "type": "harness_limit",
        "limit": "model_calls",
        "max": 2,
        "used": 2,
    }


def test_steps_stream_as_events_ordinary_clients_pass_over(proxy, runner, model):
    runner.add("tools.weather", lambda city: {"result": "sunny"}, WEATHER)
    model.replies = [{"tool_calls": [("weather", {"city": "Rome"})]}, {"content": "Sunny."}]

    response = chat(proxy, routed(tools_harness("weather")), stream=True)

    found = events(response)
    (call_name, call), (result_name, result) = found[0], found[1]
    assert (call_name, result_name) == ("tool_call", "tool_result")
    assert (call["choices"], call["mlp_step"]["name"]) == ([], "weather")
    assert json.loads(call["mlp_step"]["arguments"]) == {"city": "Rome"}
    assert result["mlp_step"]["content"] == "sunny"
    assert content(response) == "Sunny."
    assert found[-3][1]["choices"][0]["finish_reason"] == "stop"


def test_a_model_error_goes_to_the_client_with_its_status(proxy, runner, model):
    model.replies = [400]

    response = chat(proxy, routed(tools_harness()))

    assert response.status_code == 400
    assert "max_tokens is too large" in json.dumps(response.json())


def test_a_retry_counts_against_the_same_limits(proxy, runner, model):
    runner.add("json.valid", lambda text: {"result": {"retry": "not JSON"}})
    model.replies = [{"content": "one"}, {"content": "two"}]

    response = chat(proxy, routed(harness("json", {"valid": "check"}), limits={"model_calls": 1}))

    assert response.status_code == 422
    assert response.json()["error"]["limit"] == "model_calls"
