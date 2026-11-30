import json
import time
import uuid
from collections.abc import Awaitable, Callable

import httpx
from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    DeferredToolRequests,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    RetryPromptPart,
    RunContext,
    SystemPromptPart,
    TextPart,
    TextPartDelta,
    Tool,
    ToolCallPart,
    ToolDefinition,
    ToolReturnPart,
    UsageLimitExceeded,
    UsageLimits,
    UserPromptPart,
)
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.toolsets import ExternalToolset, FunctionToolset

from mlp_core import config
from mlp_proxy.endpoint_harnesses import EndpointHarnesses
from mlp_proxy.harness_calls import HarnessCalls

# The model calls of the tool loop; no timeout, as an answer takes as long as vLLM generates it.
model_client = httpx.AsyncClient(timeout=None)
# Chat request fields PydanticAI sets from its own settings; any other goes to vLLM as it is.
LOOP_FIELDS = {"model", "messages", "tools", "tool_choice", "stream", "stream_options"}
SETTING_FIELDS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "max_tokens": "max_tokens",
    "max_completion_tokens": "max_tokens",
    "seed": "seed",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
    "logit_bias": "logit_bias",
    "parallel_tool_calls": "parallel_tool_calls",
}


class HarnessLimitHit(Exception):
    """The request hit one of its Endpoint's limits."""

    def __init__(self, limit: str, maximum: int, used: int):
        super().__init__(f"{limit} {used}/{maximum}")
        self.error = {"type": "harness_limit", "limit": limit, "max": maximum, "used": used}


Send = Callable[[dict], None]


async def chat_answer(
    request: dict,
    endpoint: EndpointHarnesses,
    calls: HarnessCalls,
    upstream: str,
    trace_headers: dict,
    send_text: Callable[[str], Awaitable[None]],
    send_step: Send,
    document_tools: list[Tool],
) -> dict:
    """The chat completion once the model answered: its text, or tool calls only the client runs."""
    # 1. The model on the Endpoint's vLLM, with the request's settings.
    provider = OpenAIProvider(base_url=f"{upstream}/v1", api_key="none", http_client=model_client)
    model = OpenAIChatModel(request.get("model", ""), provider=provider)
    settings = model_settings(request, trace_headers)
    limits = endpoint.limits
    usage_limits = UsageLimits(
        request_limit=limits["model_calls"],
        tool_calls_limit=limits["tool_calls"],
        total_tokens_limit=limits["tokens"],
    )
    loop = ToolLoop(model, settings, usage_limits, calls.usage, endpoint, calls, send_step)
    # The file tools over its Documents sit next to the Harness tools, for Subagents too.
    loop.harness_tools += document_tools

    # 2. The client's tools next to the Harness tools; calling one ends the loop.
    client_tools = [
        ToolDefinition(
            name=tool["function"]["name"],
            parameters_json_schema=tool["function"].get("parameters") or {"type": "object"},
            description=tool["function"].get("description"),
        )
        for tool in request.get("tools") or []
        if tool.get("type") == "function"
    ]

    # 3. The loop; a limit it hits says which, how far and how much was used.
    try:
        output, text = await loop.run(history(request["messages"]), 0, client_tools, send_text)
    except Exception as error:
        hit = loop.limit_hit(error)
        if hit is None:
            raise
        raise hit from None

    # 4. As vLLM would answer, the client's tool calls with the text.
    message = {"role": "assistant", "content": text}
    finish_reason = "stop"
    if isinstance(output, DeferredToolRequests):
        message["tool_calls"] = [
            {
                "id": call.tool_call_id,
                "type": "function",
                "function": {"name": call.tool_name, "arguments": call.args_as_json_str()},
            }
            for call in output.calls
        ]
        finish_reason = "tool_calls"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.get("model"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": calls.usage.input_tokens,
            "completion_tokens": calls.usage.output_tokens,
            "total_tokens": calls.usage.total_tokens,
        },
    }


class ToolLoop:
    """The model calling Harness tools until it answers, and the Subagents it starts."""

    def __init__(self, model, settings, usage_limits, usage, endpoint, calls, send_step):
        self.model, self.settings = model, settings
        self.usage_limits, self.usage = usage_limits, usage
        self.endpoint, self.calls, self.send_step = endpoint, calls, send_step
        self.harness_tools = [
            self.harness_tool(harness.name, function)
            for harness in endpoint.harnesses
            for function in harness.functions_of("tool")
            if f"{harness.name}.{function}" in calls.tools
        ]
        for harness in endpoint.harnesses:
            if any(f"{harness.name}.{f}" not in calls.tools for f in harness.functions_of("tool")):
                calls.skip(harness.name, "its tools aren't in the Runner")
        self.contexts = [
            (harness.name, function)
            for harness in endpoint.harnesses
            for function in harness.functions_of("context")
        ]

    def harness_tool(self, harness: str, function: str) -> Tool:
        """The function as the model sees it: its own name, description and parameters."""
        described = self.calls.tools[f"{harness}.{function}"]

        async def call(context: RunContext[int], **arguments):
            if function == config.SUBAGENT_TOOL:
                return await self.subagent_answer(context, harness, arguments)
            answer = await self.calls.call(harness, function, "tool", arguments)
            return f"error: {answer['error']}" if "error" in answer else answer["result"]

        return Tool.from_schema(
            call, function, described.description, described.input_schema, takes_ctx=True
        )

    async def run(
        self,
        messages: list[ModelMessage],
        depth: int,
        client_tools: list[ToolDefinition],
        send_text: Callable[[str], Awaitable[None]] | None,
    ) -> tuple[str | DeferredToolRequests, str]:
        """The run's output and all the text its model wrote; steps and text go out as they come."""
        # Every `context` runs before each model call, on the messages the model is about to get.
        capabilities = [ProcessHistory(self.context_messages)] if self.contexts else None
        agent = Agent(
            self.model,
            output_type=[str, DeferredToolRequests],
            deps_type=int,
            capabilities=capabilities,
        )
        toolsets = [FunctionToolset(self.harness_tools), ExternalToolset(client_tools)]
        text, after_tools, output = "", False, None
        async with agent.run_stream_events(
            None,
            message_history=messages,
            deps=depth,
            toolsets=toolsets,
            model_settings=self.settings if depth == 0 else without_extra_body(self.settings),
            usage_limits=self.usage_limits,
            usage=self.usage,
        ) as events:
            async for event in events:
                written = ""
                if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
                    # Text after tool calls is a new paragraph of the same answer.
                    written = ("\n\n" if text and after_tools else "") + event.part.content
                    after_tools = False
                elif isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
                    written = event.delta.content_delta
                elif isinstance(event, FunctionToolCallEvent):
                    after_tools = True
                    self.send_step(step(event, depth))
                elif isinstance(event, FunctionToolResultEvent):
                    self.send_step(step(event, depth))
                elif isinstance(event, AgentRunResultEvent):
                    output = event.result.output
                if written:
                    text += written
                    if send_text:
                        await send_text(written)
        return output, text

    async def context_messages(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """The messages as every `context` returned them, in order; a failed one is skipped."""
        processed, chat_messages = messages, openai_messages(messages)
        for harness, function in self.contexts:
            answer = await self.calls.call(
                harness, function, "context", {"messages": chat_messages}
            )
            try:
                if "error" in answer:
                    raise ValueError(answer["error"])
                found = history(answer["result"])
                if not found or not isinstance(found[-1], ModelRequest):
                    raise ValueError("its messages don't end with a user or tool message")
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                self.calls.skip(harness, f"{function} failed: {error}")
                continue
            processed, chat_messages = found, answer["result"]
        return processed

    async def subagent_answer(self, context: RunContext[int], harness: str, arguments: dict) -> str:
        """The Subagent's final answer: a fresh conversation with the role's prompt and the task."""
        # 1. The Harness's function says the role's prompt, or why it can't.
        answer = await self.calls.call(harness, config.SUBAGENT_TOOL, "tool", arguments)
        if "error" in answer:
            return f"error: {answer['error']}"
        maximum = self.endpoint.limits["subagent_depth"]
        if context.deps >= maximum:
            raise HarnessLimitHit("subagent_depth", maximum, context.deps + 1)

        # 2. Its run, with the Endpoint's tools but no client tools, on the request's limits.
        started = time.monotonic()
        started_step = {"id": context.tool_call_id, "role": arguments.get("role")}
        self.send_step({"type": "subagent_start", "depth": context.deps, **started_step})
        task = answer["result"]
        messages = [
            ModelRequest(
                parts=[SystemPromptPart(task["system_prompt"]), UserPromptPart(task["task"])]
            )
        ]
        _, text = await self.run(messages, context.deps + 1, [], None)
        self.send_step({"type": "subagent_end", "depth": context.deps, **started_step})
        duration_ms = round((time.monotonic() - started) * 1000)
        self.calls.record(harness, config.SUBAGENT_TOOL, "subagent", "ok", duration_ms)
        return text

    def limit_hit(self, error: BaseException) -> HarnessLimitHit | None:
        """The limit the error says the request hit, also from inside parallel tool calls."""
        if isinstance(error, HarnessLimitHit):
            return error
        if isinstance(error, BaseExceptionGroup):
            return next(filter(None, map(self.limit_hit, error.exceptions)), None)
        if not isinstance(error, UsageLimitExceeded):
            return None
        limits = self.usage_limits
        if self.usage.requests >= limits.request_limit:
            return HarnessLimitHit("model_calls", limits.request_limit, self.usage.requests)
        if self.usage.tool_calls >= limits.tool_calls_limit:
            return HarnessLimitHit("tool_calls", limits.tool_calls_limit, self.usage.tool_calls)
        return HarnessLimitHit("tokens", limits.total_tokens_limit, self.usage.total_tokens)


def step(event: FunctionToolCallEvent | FunctionToolResultEvent, depth: int) -> dict:
    """A tool call or its result, as a step event."""
    if isinstance(event, FunctionToolCallEvent):
        part = event.part
        arguments = part.args_as_json_str()
        return {
            "type": "tool_call",
            "depth": depth,
            "id": part.tool_call_id,
            "name": part.tool_name,
            "arguments": arguments,
        }
    part = event.part
    content = (
        part.content if isinstance(part.content, str) else json.dumps(part.content, default=str)
    )
    return {
        "type": "tool_result",
        "depth": depth,
        "id": part.tool_call_id,
        "name": part.tool_name,
        "content": content,
    }


def model_settings(request: dict, trace_headers: dict) -> dict:
    """PydanticAI's settings from the request; vLLM gets its other fields, and the trace context."""
    settings = {
        SETTING_FIELDS[key]: value for key, value in request.items() if key in SETTING_FIELDS
    }
    if "stop" in request:
        stop = request["stop"]
        settings["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    extra = {
        key: value
        for key, value in request.items()
        if key not in LOOP_FIELDS and key not in SETTING_FIELDS and key != "stop"
    }
    return {**settings, "extra_body": extra, "extra_headers": trace_headers}


def without_extra_body(settings: dict) -> dict:
    """A Subagent's settings: the request's sampling, not its fields such as response_format."""
    return {key: value for key, value in settings.items() if key != "extra_body"}


def history(messages: list[dict]) -> list[ModelMessage]:
    """OpenAI chat messages as PydanticAI's message history."""
    found, parts, tool_names = [], [], {}
    for message in messages:
        role, content = message["role"], message.get("content")
        if role != "assistant":
            if role in ("system", "developer"):
                parts.append(SystemPromptPart(text_of(content)))
            elif role == "tool":
                call_id = message.get("tool_call_id", "")
                parts.append(ToolReturnPart(tool_names.get(call_id, ""), text_of(content), call_id))
            else:
                parts.append(UserPromptPart(user_content(content)))
            continue
        if parts:
            found.append(ModelRequest(parts=parts))
            parts = []
        response = [TextPart(text_of(content))] if text_of(content) else []
        for call in message.get("tool_calls") or []:
            tool_names[call["id"]] = call["function"]["name"]
            response.append(
                ToolCallPart(call["function"]["name"], call["function"]["arguments"], call["id"])
            )
        found.append(ModelResponse(parts=response))
    if parts:
        found.append(ModelRequest(parts=parts))
    return found


def openai_messages(messages: list[ModelMessage]) -> list[dict]:
    """PydanticAI's message history as OpenAI chat messages, the other way than `history`."""
    found = []
    for message in messages:
        if isinstance(message, ModelResponse):
            text = "".join(part.content for part in message.parts if isinstance(part, TextPart))
            calls = [
                {
                    "id": part.tool_call_id,
                    "type": "function",
                    "function": {"name": part.tool_name, "arguments": part.args_as_json_str()},
                }
                for part in message.parts
                if isinstance(part, ToolCallPart)
            ]
            found.append(
                {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}
            )
            continue
        for part in message.parts:
            if isinstance(part, SystemPromptPart):
                found.append({"role": "system", "content": part.content})
            elif isinstance(part, UserPromptPart):
                found.append({"role": "user", "content": openai_content(part.content)})
            elif isinstance(part, ToolReturnPart):
                content = part.model_response_str()
                found.append(
                    {"role": "tool", "tool_call_id": part.tool_call_id, "content": content}
                )
            elif isinstance(part, RetryPromptPart) and part.tool_name:
                content = part.model_response()
                found.append(
                    {"role": "tool", "tool_call_id": part.tool_call_id, "content": content}
                )
            elif isinstance(part, RetryPromptPart):
                found.append({"role": "user", "content": part.model_response()})
    return found


def openai_content(content):
    """A user message's text, or its parts with each image as a URL."""
    if isinstance(content, str):
        return content
    return [
        {"type": "image_url", "image_url": {"url": part.url}}
        if isinstance(part, ImageUrl)
        else {"type": "text", "text": part}
        for part in content
    ]


def text_of(content) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content or ""


def user_content(content):
    """A user message's text, or its parts with each image as a URL."""
    if not isinstance(content, list):
        return content or ""
    return [
        ImageUrl(part["image_url"]["url"])
        if part.get("type") == "image_url"
        else part.get("text", "")
        for part in content
    ]
