# Agent harness: building a server-side tool loop for vLLM Endpoints

Research for the planned **Agent**: a stored object made of an Endpoint, a system prompt, tools and limits, served behind its own OpenAI-compatible URL, with the platform running the loop. It covers which library should run the loop, how to serve it, which tools to reuse, how to capture trajectories for TRL, and what changes when vLLM is the backend.

This note builds on [harnesses.md](harnesses.md). That note covers output guardrails, the common agent loop, and a first look at the Agents SDK, OGX, smolagents, LangGraph, Codex and OpenHands. It also covers vLLM's structured outputs, `tool_choice` constraints, the Responses API store and `--tool-server`. None of that is repeated here.

Researched in November 2026 from primary sources: docs, source code at a tagged release, release notes, PyPI and GitHub metadata. Every claim links to its source. Versions move weekly, so check the link before relying on a detail. Pages I could not read are listed at the end.

---

## 1. Frameworks

### Fact sheet

Versions and dates come from PyPI on 2026-11-15 (`https://pypi.org/pypi/<name>/json`). Licenses come from the GitHub repository metadata (`gh api repos/<repo>`).

| | OpenAI Agents SDK | PydanticAI | smolagents | Google ADK | Strands (AWS) | LangChain `create_agent` | MS Agent Framework | OGX |
|---|---|---|---|---|---|---|---|---|
| License | MIT | MIT | Apache-2.0 | Apache-2.0 | Apache-2.0 | MIT | MIT | MIT |
| Latest (PyPI) | 0.24.0, 2026-10-15 | 2.68.0, 2026-11-12 | 1.26.0, 2026-05-29 | 2.14.1, 2026-11-12 | 1.65.0, 2026-11-13 | langchain 1.5.0 / langgraph 1.2.22, 2026-11 | 1.26.0, 2026-11-12 | 1.5.0, 2026-10-09 |
| Stability promise | 0.Y.Z: minor versions may break ([release](https://openai.github.io/openai-agents-python/release/)) | No intentional breaks in minors; V2 stable since 2026-06-23 ([policy](https://pydantic.dev/docs/ai/project/version-policy/)) | "experimental API which is subject to change at any time" ([ref](https://huggingface.co/docs/smolagents/reference/models)) | Minors can break, e.g. 2.14 changed enum tool args ([releases](https://github.com/google/adk-python/releases)) | Breaking changes marked "!" in commits; no written policy ([releases](https://github.com/strands-agents/sdk-python/releases)) | Breaks only in majors; 1.x is LTS ([policy](https://docs.langchain.com/oss/python/release-policy)) | `[BREAKING]` items in minor releases ([releases](https://github.com/microsoft/agent-framework/releases)) | Not stated in the README ([README](https://github.com/ogx-ai/ogx)) |
| vLLM path | `OpenAIChatCompletionsModel` with `base_url` | `VLLMProvider` (`vllm:` prefix) | `OpenAIModel(api_base=…)` | `LiteLlm("hosted_vllm/…")` | `OpenAIModel(client_args={"base_url"})` | `init_chat_model(model_provider="openai", base_url=…)` | `OpenAIChatCompletionClient(base_url=…)` | `remote::vllm` inference provider |
| Tool schema from signature + docstring | Yes (griffe; google/sphinx/numpy) | Yes (griffe; google/numpy/sphinx) | Yes (`@tool`, `Args:` section) | Yes (signature + docstring) | Yes (`@tool`, `Args:` section) | Yes (type hints; docstring = description) | Yes (`@tool`, `Annotated`) | No: the server runs only built-in and MCP tools |
| Parallel tool calls run concurrently | Yes, all calls in a turn | Yes (`asyncio.create_task`) | Yes (thread pool) | Yes, for `async` tools (≥1.10) | Yes (default executor) | Yes (`Send` per call) | Yes | n/a |
| Subagents | `as_tool()`, handoffs | Delegation in a tool; Harness `SubAgents` | `managed_agents` | `AgentTool`, `sub_agents`, workflow agents | Agent in `tools`, `as_tool()`, Swarm/Graph | Subagent wrapped as a tool; Deep Agents | `as_tool()`, workflows | None |
| MCP client | stdio, Streamable HTTP, SSE | stdio, Streamable HTTP, SSE | stdio, Streamable HTTP | stdio, Streamable HTTP, SSE | stdio, Streamable HTTP, SSE | Streamable HTTP, stdio (`langchain.mcp`, beta) | `MCPStdioTool`, `MCPStreamableHTTPTool` | Server-side MCP in Responses |
| Built-in limits | `max_turns` (10) | `UsageLimits`: requests (50), tool calls, tokens, cost | `max_steps` (20) | `max_llm_calls` (500) | `limits=` turns / tokens | Middleware call limits; `recursion_limit` | `max_iterations` (40), `max_function_calls` | `max_infer_iters` (10), `max_tool_calls` |
| OTel GenAI semconv | No; own trace model | Yes, semconv 1.37.0 | Via OpenInference instrumentor | Yes, semconv 1.44 by default since 2.13 | `gen_ai.*` naming; opt-in for latest | Not checked | Yes (latest experimental, or 1.36) | Not checked |
| MLflow | `mlflow.openai.autolog()` | `mlflow.pydantic_ai.autolog()` | `mlflow.smolagents.autolog()` (sync only) | OTLP export | `mlflow.strands.autolog()` | `mlflow.langchain.autolog()` | OTLP export | Not listed |
| History in OpenAI chat format | Internal `Converter.items_to_messages`; public `to_input_list()` is Responses items | No; own `ModelMessage` types | No: tool calls replayed as text | No: genai `Content` events | No: Bedrock-style `toolUse` / `toolResult` blocks | Yes, `convert_to_openai_messages` | No; own `Message` / `Content` | Responses items |
| Serve as OpenAI API out of the box | No | No (AG-UI, Vercel AI; A2A via `fasta2a`) | No | No (`/run`, `/run_sse` in ADK format) | No (A2A) | No (Agent Server has its own API) | Partly: Responses helpers and DevUI | Yes (Responses), but no user Python tools |

### OpenAI Agents SDK

- **vLLM.** The docs recommend `OpenAIChatCompletionsModel` with your own `AsyncOpenAI(base_url=…)`, because "many LLM providers still do not support the Responses API". LiteLLM and any-llm adapters are "best-effort, beta". [models](https://openai.github.io/openai-agents-python/models/)
- **Known issues for other providers** [models](https://openai.github.io/openai-agents-python/models/):
  - Traces upload to OpenAI by default, which gives 401 errors without an OpenAI key.
  - Chat Completions "silently" drops Responses-only fields; `strict_feature_validation=True` fails fast instead.
  - Streamed backends may need `ModelSettings(include_usage=True)` to report usage.
- **Request parameters.** OpenAI-only defaults are gated on `is_openai(client)`, for example `stream_options.include_usage` and the default prompt cache key. `parallel_tool_calls` is sent only when tools are present. [openai_chatcompletions.py](https://github.com/openai/openai-agents-python/blob/v0.24.0/src/agents/models/openai_chatcompletions.py), [chatcmpl_helpers.py](https://github.com/openai/openai-agents-python/blob/v0.24.0/src/agents/models/chatcmpl_helpers.py)
- **Known bug class.** `output_type` was enforced on every turn through `response_format`, which suppressed tool calls on strict OpenAI-compatible servers. [#3709](https://github.com/openai/openai-agents-python/issues/3709)
- **Tools:** the schema comes from the signature. Docstrings are parsed with `griffe` (google, sphinx, numpy). [tools](https://openai.github.io/openai-agents-python/tools/)
  - All function calls in a turn start concurrently by default. `ToolExecutionConfig.max_function_tool_concurrency` caps them. [run_config.py](https://github.com/openai/openai-agents-python/blob/v0.24.0/src/agents/run_config.py)
- **Subagents** [tools](https://openai.github.io/openai-agents-python/tools/), [multi_agent](https://openai.github.io/openai-agents-python/multi_agent/):
  - `Agent.as_tool()` takes `max_turns`, `custom_output_extractor` and `is_enabled`. `on_stream` streams the nested run's events.
  - Handoffs switch the active agent instead.
  - For parallel work outside the model, the docs point to `asyncio.gather`.
- **MCP:** `MCPServerStdio`, `MCPServerStreamableHttp`, and `MCPServerSse` (deprecated), with static or dynamic tool filters and `cache_tools_list`. [mcp](https://openai.github.io/openai-agents-python/mcp/)
- **Tracing:** the SDK has its own trace model with pluggable processors, and the page does not mention OpenTelemetry. [tracing](https://openai.github.io/openai-agents-python/tracing/) MLflow traces it with `mlflow.openai.autolog()`. [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/openai-agent/)

### PydanticAI

- **vLLM is a first-class provider.** `VLLMProvider` (`vllm:<model>`, `VLLM_BASE_URL`, `VLLM_API_KEY`). [compatible APIs](https://pydantic.dev/docs/ai/models/compatible-apis/)
  - It merges multiple leading system messages by default, "because some vLLM chat templates reject them".
  - Profile flags exist for common self-hosted quirks: streams without a `finish_reason`, `max_tokens` vs `max_completion_tokens`, `reasoning_effort` values, and strict tool definitions.
- **Open issues relevant to us:**
  - `NativeOutput` silently prevents function-tool calls under vLLM structured decoding. [#6552](https://github.com/pydantic/pydantic-ai/issues/6552)
  - Thinking toggles for some Qwen models. [#9294](https://github.com/pydantic/pydantic-ai/issues/9294)
- **Tools** [tools](https://pydantic.dev/docs/ai/tools-toolsets/tools/):
  - Parameters come from the signature. Griffe parses google, numpy and sphinx docstrings.
  - `require_parameter_descriptions=True` makes a missing parameter description an error.
  - Only the description, the parameter descriptions and the first `Returns` entry reach the model.
- **Concurrency:** multiple calls in one response are scheduled concurrently. `sequential=True` on a tool, or `parallel_tool_calls=False`, serializes them. [advanced tools](https://pydantic.dev/docs/ai/tools-toolsets/tools-advanced/)
- **Limits:** `UsageLimits` [agent](https://pydantic.dev/docs/ai/core-concepts/agent/)
  - `request_limit` defaults to 50.
  - `tool_calls_limit` is checked before a batch runs, so "no tools will be executed" if a parallel batch would exceed it.
  - Token and `cost_limit` caps also exist.
- **Subagents, two ways:**
  - **Stable core pattern:** call another agent inside a tool with `usage=ctx.usage`, so the child's usage counts toward the parent's limits. [multi-agent](https://pydantic.dev/docs/ai/guides/multi-agent-applications/)
  - **Pydantic AI Harness `SubAgents`:** one `delegate_task(agent_name, task)` tool. [harness subagents](https://pydantic.dev/docs/ai/harness/subagents/)
    - "Delegations the model issues in parallel run as independent sub-agent runs".
    - Each delegate has its own `usage_limits`, `timeout_seconds` and `max_calls`; `max_depth` defaults to 3.
    - The harness is 0.x: "the API may change between minor releases".
    - Its repository is archived, and development moved into the pydantic-ai repo. [harness repo](https://github.com/pydantic/pydantic-ai-harness)
- **MCP:** `MCPToolset` over Streamable HTTP (recommended), SSE (deprecated) or stdio. `.prefixed()` avoids name clashes. Sampling and elicitation are supported. [MCP client](https://pydantic.dev/docs/ai/mcp/client/)
- **Streaming:** `run_stream_events()` or `event_stream_handler` yields every tool call and result. `agent.iter()` walks the graph node by node. [agent](https://pydantic.dev/docs/ai/core-concepts/agent/)
- **History:** `all_messages()` / `new_messages()` (and JSON variants), serialized with `ModelMessagesTypeAdapter`. [message history](https://pydantic.dev/docs/ai/core-concepts/message-history/)
  - The page documents no conversion to OpenAI chat format. The format "is independent of the model used", so we would write that mapping ourselves.
- **Tracing:** follows "version 1.37.0" of the OTel GenAI conventions. It works with any OTLP backend, and `include_content=False` redacts content. [Logfire / OTel](https://pydantic.dev/docs/ai/integrations/logfire/) MLflow: `mlflow.pydantic_ai.autolog()`. [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/pydantic_ai/)
- **Serving:** adapters for AG-UI and the Vercel AI Data Stream Protocol (`dispatch_request`), but none for OpenAI Chat Completions or Responses. [UI](https://pydantic.dev/docs/ai/integrations/ui/overview/)
  - A2A moved out to `fasta2a`: "`Agent.to_a2a()` was removed there; `agent_to_a2a` is its replacement." [fasta2a](https://github.com/datalayer/fasta2a)

### smolagents

- **vLLM:** `OpenAIModel(api_base=…)` works against any OpenAI-compatible server. `VLLMModel` loads vLLM in process instead. [models](https://huggingface.co/docs/smolagents/reference/models)
  - Open issues include [#908](https://github.com/huggingface/smolagents/issues/908) (OpenAIServerModel with `vllm serve`) and [#2417](https://github.com/huggingface/smolagents/issues/2417) (VLLMModel with vLLM ≥0.11).
- **Sends `tool_choice="required"` by default** whenever tools are passed. [models.py L510](https://github.com/huggingface/smolagents/blob/v1.26.0/src/smolagents/models.py#L510) On vLLM that means constrained decoding, and an HTTP 400 if the Endpoint has no tool parser loaded ([vLLM](https://docs.vllm.ai/en/latest/features/tool_calling.html)).
- **History is not native tool-call format.** `ActionStep.to_messages()` writes calls as text ("Calling tools:\n[…]") with role `tool-call`, and observations as `tool-response`. These are then converted to `assistant` and `user` messages. [memory.py](https://github.com/huggingface/smolagents/blob/v1.26.0/src/smolagents/memory.py), [models.py](https://github.com/huggingface/smolagents/blob/v1.26.0/src/smolagents/models.py) That is a poor fit for training a model on native tool calls.
- **Parallel tools:** `ToolCallingAgent` runs them in a `ThreadPoolExecutor(max_tool_threads)`. [agents.py](https://github.com/huggingface/smolagents/blob/v1.26.0/src/smolagents/agents.py)
- **Subagents:** `managed_agents` requires each agent to have a name and description.
- **MCP:** `MCPClient` over stdio or Streamable HTTP, with `structured_output=True`. [tools tutorial](https://huggingface.co/docs/smolagents/tutorials/tools)
- **Tracing:** OpenInference `SmolagentsInstrumentor`. [inspect runs](https://huggingface.co/docs/smolagents/tutorials/inspect_runs) MLflow autolog traces "only synchronous calls". [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/smolagents/)

### Google ADK

- **vLLM goes through LiteLLM:** `LiteLlm(model="hosted_vllm/…", api_base=…)`, with `--enable-auto-tool-choice` and a `--tool-call-parser` on the server. [vLLM page](https://adk.dev/agents/models/vllm/)
  - ADK requires `litellm>=1.84`.
  - The ADK docs warn that LiteLLM 1.82.7 and 1.82.8 on PyPI contained "unauthorized code" (2026-03-24). [LiteLLM page](https://adk.dev/agents/models/litellm/)
- **Tools:** schema from name, docstring, type hints and defaults. `ToolContext` parameters are hidden from the model. [function tools](https://adk.dev/tools-custom/function-tools/) Function tools run in parallel from 1.10.0 if they are `async`; a sync tool "will block other tools". [performance](https://adk.dev/tools-custom/performance/)
- **Subagents:** `AgentTool(agent=…)` keeps the caller in control (`skip_summarization`, `include_plugins`). [function tools](https://adk.dev/tools-custom/function-tools/) ADK 2.x adds collaborative, graph, and template workflows (sequential, loop, parallel). [workflows](https://adk.dev/workflows/)
- **MCP:** `McpToolset` with `StdioConnectionParams`, `StreamableHTTPConnectionParams` or `SseConnectionParams`, plus `tool_filter`. [MCP tools](https://adk.dev/tools-custom/mcp-tools/)
- **Limits:** `RunConfig.max_llm_calls` defaults to 500. [RunConfig](https://adk.dev/runtime/runconfig/)
- **Tracing:** since 2.13 the default is "OpenTelemetry GenAI v2 (`otel_semconv_1_44`)". [v2.13.0](https://github.com/google/adk-python/releases/tag/v2.13.0) MLflow ingests it through OTLP. [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/google-adk/)
- **Serving:** `adk api_server` exposes `/run` and `/run_sse` in ADK's own camelCase event format, where a step is a `functionCall` / `functionResponse` part. It has no OpenAI endpoint. [API server](https://adk.dev/runtime/api-server/)

### Strands Agents (AWS)

- **vLLM:** `OpenAIModel(client_args={"base_url": …})`. The only documented tool-calling issue concerns gpt-oss stop tokens. [OpenAI provider](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/model-providers/openai/)
- **Tools:** `@tool` takes the first docstring paragraph as the description and the `Args` section for parameters. [custom tools](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/tools/custom-tools/) "Both SDKs default to concurrent execution." [executors](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/tools/executors/)
- **Subagents** [agents as tools](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/multi-agent/agents-as-tools/):
  - An agent passed directly in `tools` becomes a tool with an `input` parameter.
  - `.as_tool(preserve_context=…, delegate=…)` customizes it.
  - Swarm and Graph patterns also exist.
- **MCP:** `MCPClient` over stdio, Streamable HTTP or SSE. It can be passed directly in `tools`. [MCP](https://strandsagents.com/latest/documentation/docs/user-guide/concepts/tools/mcp-tools/)
- **Limits:** `limits=` sets turns, `output_tokens`, `total_tokens` and `structured_output_attempts` per call. A run that hits one stops with a `stop_reason` such as `limit_turns` rather than an exception. [agent.py](https://github.com/strands-agents/sdk-python/blob/main/strands-py/src/strands/agent/agent.py)
- **History:** Bedrock Converse-style content blocks (`toolUse`, `toolResult`). [content.py](https://github.com/strands-agents/sdk-python/blob/main/strands-py/src/strands/types/content.py)
- **Tracing:** agent, cycle, model and tool spans with `gen_ai.*` attributes. `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental` drops the old aliases. [traces](https://strandsagents.com/latest/documentation/docs/user-guide/observability-evaluation/traces/) MLflow: `mlflow.strands.autolog()`. [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/strands/)

### LangChain `create_agent` / LangGraph

- **vLLM:** `init_chat_model(model_provider="openai", base_url=…)`. [models](https://docs.langchain.com/oss/python/langchain/models)
  - The docs warn that this "targets the official OpenAI API specification": provider-specific response fields "may not be extracted or preserved". A vLLM reasoning field is one such field.
  - `bind_tools(..., parallel_tool_calls=False)` serializes calls.
- **Tools:** "Type hints are required as they define the tool's input schema", and the docstring becomes the description. [tools](https://docs.langchain.com/oss/python/langchain/tools)
- **Subagents:** wrap the subagent as a tool. "The main agent can invoke multiple subagents in a single turn"; for built-in support the docs point to Deep Agents. [subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents)
- **MCP:** the new `langchain.mcp` `MCPAdapter` (beta, `langchain[mcp]>=1.4.0`) infers Streamable HTTP from a URL and stdio from a script path. [MCP](https://docs.langchain.com/oss/python/langchain/mcp)
- **Streaming:** the `updates` mode emits the AIMessage with the call, then the ToolMessage, then the answer; `messages` mode emits `tool_call_chunk`s. [streaming](https://docs.langchain.com/oss/python/langchain/streaming)
- **History export:** the only framework with a public OpenAI converter, `convert_to_openai_messages(messages)`, which maps `tool_calls` and `ToolMessage`. [reference](https://reference.langchain.com/python/langchain-core/messages/utils/convert_to_openai_messages)
- **Tracing:** `mlflow.langchain.autolog()` also covers LangGraph. [MLflow](https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/)

### Microsoft Agent Framework (successor of AutoGen and Semantic Kernel)

- **Lineage:** "the direct successor, created by the same teams". It ships Python, .NET and Go (Go is in preview). [overview](https://learn.microsoft.com/en-us/agent-framework/overview/)
- **vLLM:** `OpenAIChatCompletionClient(base_url=…)`. [OpenAI provider](https://learn.microsoft.com/en-us/agent-framework/integrations/by-component/model-providers/openai)
  - The docs show `response_parser` / `message_preparer` hooks for "some vLLM endpoints [that] return reasoning in a top-level `reasoning` field and require that field on later turns".
  - The concurrency guarantee covers the Responses client, not `OpenAIChatCompletionClient`.
- **Tools:** `@tool` with `Annotated[..., Field(description=…)]`, plus `agent.as_tool(name, description, arg_name)`, `MCPStdioTool` and `MCPStreamableHTTPTool`. [tools](https://learn.microsoft.com/en-us/agent-framework/agents/tools/)
- **Limits:** `max_iterations` (default 40), `max_function_calls`, `max_consecutive_errors_per_request` (default 3). Each iteration "may execute one or more function calls in parallel". [_tools.py](https://github.com/microsoft/agent-framework/blob/main/python/packages/core/agent_framework/_tools.py)
- **Tracing:** "emits traces, logs, and metrics according to the OpenTelemetry GenAI Semantic Conventions". [observability](https://learn.microsoft.com/en-us/agent-framework/agents/observability)
  - Spans are `invoke_agent`, `chat` and `execute_tool`.
  - Trace context is propagated to MCP servers in `params._meta`.
  - There is a documented MLflow `/v1/traces` exporter recipe.
- **Serving: the closest to an OpenAI-shaped server.**
  - `agent-framework-hosting-responses` converts a Responses request body into a run (`responses_to_run`) and converts results or streams back (`responses_from_run`, `responses_from_streaming_run`). Your FastAPI app keeps routes and auth. [README](https://github.com/microsoft/agent-framework/blob/main/python/packages/hosting-responses/README.md)
  - The default `SessionStore` is an in-memory dict with no eviction. [hosting README](https://github.com/microsoft/agent-framework/blob/main/python/packages/hosting/README.md)
  - DevUI serves `/v1/responses` and `/v1/conversations`. It maps tool steps to `response.output_item.added` / `response.function_call_arguments.delta` plus a custom `response.function_result.complete` event. [DevUI API](https://learn.microsoft.com/en-us/agent-framework/devui/api-reference)
- **Weight:** about 45 Python packages, centred on Azure and Foundry. [repo tree](https://github.com/microsoft/agent-framework/tree/main/python/packages)

### OGX (formerly llama-stack)

- **What it is:** a "drop-in replacement for the OpenAI API" server: Chat Completions, Responses with server-side tool orchestration and MCP, Vector Stores, Files and Batches. The Responses implementation passes the Open Responses conformance suite. vLLM is a pluggable inference provider. [README](https://github.com/ogx-ai/ogx)
- **Built-in web search** providers are Bing, Brave, Exa, Nimble, SearchAPI, Serply and Tavily; SearXNG is not one of them. MCP is also a tool runtime. [tool_runtime providers](https://github.com/ogx-ai/ogx/tree/main/src/ogx/providers/remote/tool_runtime)
- **Fit:** the loop runs only built-in tools and MCP. User function tools are returned to the client ([harnesses.md](harnesses.md#ogx-formerly-llama-stack)), and there are no subagents. Our Python tools would therefore all have to be MCP servers, and OGX would be one more stateful server to run.

---

## 2. Serving an Agent behind an OpenAI-compatible URL

| Option | Wire format | How tool steps stream | Fit |
|---|---|---|---|
| Own FastAPI `/v1/chat/completions` around any library | Chat Completions | **No standard.** Chat Completions has no item type for a server-executed tool. Either stream only the final answer, or add non-standard fields to the chunks | Simplest; stateless (the client sends the history), like our Endpoint Proxy |
| Own `/v1/responses` (MAF `hosting-responses` shows the mapping) | Responses | `response.output_item.added` (function_call), `response.function_call_arguments.delta`; results need a custom event such as DevUI's `response.function_result.complete` ([DevUI](https://learn.microsoft.com/en-us/agent-framework/devui/api-reference)) | Richer, but `previous_response_id` and `conversation` need a store ([hosting](https://github.com/microsoft/agent-framework/blob/main/python/packages/hosting/README.md)) |
| OGX Responses | Responses | Built-in and MCP tool items ([harnesses.md](harnesses.md#ogx-formerly-llama-stack)) | Only if every tool is MCP |
| AG-UI (PydanticAI `AGUIAdapter`, MAF `ag-ui` package) | AG-UI events | `ToolCallStart` / `ToolCallArgs` / `ToolCallEnd` / `ToolCallResult`, `StepStarted` / `StepFinished` ([AG-UI events](https://docs.ag-ui.com/concepts/events)) | The best way for a Web UI to show steps; not an OpenAI API |
| A2A (`fasta2a`, ADK, Strands, MAF `hosting-a2a`) | JSON-RPC, gRPC or HTTP+JSON; spec 1.0.0 | Task status and artifact update events; agents need not expose "internal thoughts, plans, or tool implementations" ([spec](https://a2a-protocol.org/latest/specification/)) | Agent-to-agent, not tool-step streaming |
| LiteLLM A2A gateway | Wraps A2A agents as `/chat/completions` with an `a2a/` model prefix; LangGraph and Pydantic AI have guides ([LiteLLM A2A](https://docs.litellm.ai/docs/a2a)) | Through A2A | Adds a gateway; doubles the translation |

**Takeaway:** nothing in a library serves *our* Agent (Endpoint + prompt + tools + limits) as `/v1/chat/completions` out of the box. Two things come close: MAF's Responses helpers, and the LiteLLM-over-A2A route. Either way we write a thin FastAPI route.

---

## 3. Tool building blocks

### MCP Python SDK (official)

- **v2 (latest 2.3.0)** implements the "2026-07-28 revision of MCP" and still serves 2025-era clients. [What's new](https://github.com/modelcontextprotocol/python-sdk/blob/main/docs/whats-new.md)
  - The 2026 revision removes the handshake, the session, and server-initiated requests (push elicitation, sampling).
  - **`FastMCP` was renamed `MCPServer`** (`from mcp.server import MCPServer`), and `FastMCPError` became `MCPServerError`.
  - The client is now one `Client` object that takes a URL, stdio parameters or a transport. `ClientSession` is still reachable as `client.session`.
- **Servers:** "`a: int, b: int` _is_ the schema", and the docstring is the description. It speaks stdio, Streamable HTTP and SSE. [README](https://github.com/modelcontextprotocol/python-sdk)
- **Not the same as the `fastmcp` package.** `fastmcp` is a separate Apache-2.0 package (4.2.0 on PyPI). Pick one; the official SDK already has the server API.

### Official reference servers

[modelcontextprotocol/servers](https://github.com/modelcontextprotocol/servers): the README says they are not "production-ready solutions" but educational examples.

| Active | Archived (moved to `servers-archived`) |
|---|---|
| Everything, **Fetch**, Filesystem, Git, Memory, Sequential Thinking, Time | AWS KB Retrieval, Brave Search (replaced by an official Brave server), EverArt, GitHub, GitLab, Google Drive, Google Maps, PostgreSQL, Puppeteer, Redis, Sentry, Slack, SQLite |

**Fetch** (`mcp-server-fetch`, Python) [README](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch):

- One tool, `fetch(url, max_length=5000, start_index=0, raw=false)`, which returns markdown.
- It obeys robots.txt for model-initiated requests.
- It "can access local/internal IP addresses" but blocks private and loopback addresses by default (`--allow-private-ips` turns that off). That matters inside a cluster.
- It supports `--proxy-url` and `--user-agent`.

### Self-hosted web search: SearXNG

- **License:** AGPL-3.0 (`gh api repos/searxng/searxng`). We would run it unmodified as a service.
- **API:** `GET` or `POST /search?q=…&format=json` with `categories`, `language`, `pageno`, `time_range` and `safesearch`. [Search API](https://docs.searxng.org/dev/search_api.html)
  - **JSON must be enabled under `search.formats` in `settings.yml`**, or the request returns 403.
- **MCP server:** [`ihor-sokoliuk/mcp-searxng`](https://github.com/ihor-sokoliuk/mcp-searxng) (MIT, Node ≥22, about 1.4k stars).
  - Tools: `searxng_web_search`, `web_url_read`, and more.
  - Transports: stdio, or Streamable HTTP when `MCP_HTTP_PORT` is set.
  - It is community-maintained; there is no official SearXNG MCP server.

### Hosted search APIs (briefly)

- **Tavily:** 1,000 free credits a month, then $0.008 per credit. A basic search costs 1 credit and an advanced one 2. [credits](https://docs.tavily.com/documentation/api-credits)
- **Brave:** I could not read the official pages (TLS handshake failure). Search results quoting the dashboard say $5 per 1,000 Search requests, with $5 of credit applied each month after the free plan was removed in February 2026. [dashboard pricing](https://api-dashboard.search.brave.com/documentation/pricing) (unverified)

### Code execution: how frameworks plug in a remote sandbox

- **smolagents `RemotePythonExecutor`** is the clearest interface. A subclass implements `run_code_raise_errors(code) -> CodeOutput`. The base class builds `send_tools` (pip installs plus tool definitions run as code) and `send_variables` (serialized into the remote namespace) on top of it. The E2B, Docker, Modal and Blaxel executors implement it. [remote_executors.py](https://github.com/huggingface/smolagents/blob/v1.26.0/src/smolagents/remote_executors.py)
  - **It assumes a stateful kernel**: variables and tool definitions persist between steps. Our Sandbox runs stateless Snippets, so a `CodeAgent` would lose state after every step.
- **Every other framework treats code execution as an ordinary function tool**, or as a provider-hosted tool on OpenAI or Foundry. PydanticAI Harness ships Modal Sandbox, and Code Mode in a "Monty sandbox". [harness repo](https://github.com/pydantic/pydantic-ai-harness)
- **Fit for our Sandbox:** a plain `run_python(code: str) -> str` function tool that calls the Sandbox service. That works the same way in any framework and in TRL.

---

## 4. Trajectories for training (TRL 1.18)

- **SFT format:** `{"messages": [...], "tools": [json_schema, ...]}`. [dataset formats](https://huggingface.co/docs/trl/dataset_formats)
  - Assistant turns carry `tool_calls` with `{"type": "function", "function": {"name", "arguments"}}`, and the example shows `arguments` as a **dict**. Tool results are `{"role": "tool", "name": …, "content": …}`.
  - `tools` is generated from a typed function with a Google-style docstring through `transformers.utils.get_json_schema`. Store it with `datasets`' `Json()` type, or as a JSON string on `datasets<4.7`.
- **OpenAI Chat Completions** sends `arguments` as a JSON **string** and links results by `tool_call_id`. Converting to TRL means parsing the arguments and adding the tool `name`.
- **Multi-turn GRPO with tools is built in** [GRPO trainer](https://huggingface.co/docs/trl/grpo_trainer):
  - **`tools=[f, g]`:** plain Python functions (sync or async) with type hints and a Google-style docstring.
  - **`max_tool_calling_iterations`** caps the turns; there is no limit by default.
  - **`environment_factory`:** one stateful environment per rollout. Its public methods become tools; `reset()` may return the prompt, and `get_reward()` returns a float. It needs `transformers>=5.2.0` and is marked experimental, as is `rollout_func`.
  - **Integrations:** OpenEnv, OpenReward and Harbor plug into the same slot.
  - **Chat templates** must be "prefix-preserving"; TRL patches known families such as Qwen3 and DeepSeek-V3.
- **TRL runs its own rollout loop.** No agent framework runs inside GRPO. What carries over is the *tool functions*: the same typed, docstring-documented Python callables (or an environment class wrapping our Sandbox, search and MCP calls).
- **Does any framework export TRL format directly?** None does.

  | Framework | Closest export |
  |---|---|
  | LangChain | `convert_to_openai_messages` (OpenAI format; arguments are strings) |
  | Agents SDK | Internal `Converter.items_to_messages` ([source](https://github.com/openai/openai-agents-python/blob/v0.24.0/src/agents/models/chatcmpl_converter.py)) |
  | PydanticAI, ADK, Strands, MAF | Own message types; we would write a mapper |
  | smolagents | Flattens calls to text, so native calls are lost |

- **Framework-independent alternative (our inference, not a documented feature):** the last chat-completion request of a run already holds the full `messages` and `tools` exactly as vLLM saw them. The Endpoint Proxy records that request. Appending the final response gives the trajectory in OpenAI format with no mapper.

---

## 5. vLLM interplay: what is new since harnesses.md

- **`tool_choice="auto"` reliability.** The docs now say plainly: "Most OpenAI-compatible clients and agent frameworks never set `strict` on their tools, so with `tool_choice="auto"` the model generates tool calls without any grammar and malformed markup can leak into the response." [tool calling](https://docs.vllm.ai/en/latest/features/tool_calling.html)
  - `--tool-strict-level function` constrains the call envelope and function name for every request with tools. `parameter` also pins every tool's argument schema.
  - "The floor never relaxes a constraint", and with `auto` a plain-text answer stays valid.
  - The default is `auto` (`function` for `glm47`).
  - For `parameter`, write schemas in the OpenAI strict style: `additionalProperties: false`, all fields required, and optional fields as `null` unions.
- **New parsers:** `hf` reads a checkpoint's `response_template` from `tokenizer_config.json`, and `beam` derives a structural-tag grammar from the template. [tool calling](https://docs.vllm.ai/en/latest/features/tool_calling.html)
  - Response templates "reject requests for strict tools, required or named tool choice, or `parallel_tool_calls=false`".
- **`parallel_tool_calls`** is accepted (default `True`) [protocol.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/chat_completion/protocol.py) and passed into the forced-tool JSON schema [abstract_tool_parser.py](https://github.com/vllm-project/vllm/blob/main/vllm/tool_parsers/abstract_tool_parser.py). Support depends on the model and parser, and there are open bugs:
  - `required` with the hermes structural tag drops parallel calls. [#60769](https://github.com/vllm-project/vllm/issues/60769)
  - Streamed `index` values skip rejected calls, which crashes the OpenAI SDK's stream helper. [#63581](https://github.com/vllm-project/vllm/issues/63581)
  - The docs note that Mistral 7B "struggles to generate parallel tool calls correctly".
- **Parameters vLLM rejects: very few.** Its base model is `extra="allow"` and only logs unknown fields. [serve/engine/protocol.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/serve/engine/protocol.py) Actual failures come from four sources:
  - `stream_options` without `stream=true` raises an error. [protocol.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/chat_completion/protocol.py)
  - `tool_choice="required"` or a named tool on an Endpoint without `--enable-auto-tool-choice --tool-call-parser` returns 400. smolagents sends `required` by default. [tool calling](https://docs.vllm.ai/en/latest/features/tool_calling.html)
  - Chat templates can reject multiple system messages, which PydanticAI merges for this reason. [compatible APIs](https://pydantic.dev/docs/ai/models/compatible-apis/) An empty `tools: []` list is rejected by vLLM-backed providers ([#11177](https://github.com/pydantic/pydantic-ai/issues/11177)).
  - **`response_format` together with tools under `auto`:** the structured-output grammar suppresses tool calls. Agents SDK [#3709](https://github.com/openai/openai-agents-python/issues/3709), PydanticAI [#6552](https://github.com/pydantic/pydantic-ai/issues/6552), and an open vLLM RFC [#66858](https://github.com/vllm-project/vllm/issues/66858). Use tool-based final output, not native `response_format`, in agent runs.
- **Responses API and `--tool-server`: unchanged at v0.33.0.**
  - MCP tool servers still connect only over SSE (`sse_client`). [tool_server.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/mcp/tool_server.py)
  - The store still warns "This may cause a memory leak". [responses/serving.py](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/entrypoints/openai/responses/serving.py)
  - So the [harnesses.md](harnesses.md#what-vllm-provides-today) conclusion stands: don't run the loop inside vLLM.

---

## 6. Recommendation

### Pick PydanticAI as the one framework

**Why it fits:**

- **Stability.** It is the only candidate with a written no-break policy for minor versions (V2, June 2026), and it is MIT-licensed.
- **vLLM is a named provider.** Its profile flags already cover the quirks we will hit: system-message merging, missing finish reasons, `max_tokens`, and reasoning values.
- **Tools.** A typed Python function plus a Google-style docstring becomes the schema, which is what we want users to write. TRL GRPO `tools=` and `transformers.get_json_schema` accept the same function, so one definition serves the Endpoint, distillation and RL.
- **Loop features we would otherwise write.** Concurrent tool calls, `UsageLimits` (requests, tool calls, tokens), MCP over Streamable HTTP and stdio, and an event stream of every step.
- **Tracing.** GenAI semconv OTel spans, plus `mlflow.pydantic_ai.autolog()`.
- **UI path.** The AG-UI adapter gives the Web UI a step-by-step view without extra work.

**Trade-offs, stated plainly:**

| Area | Gap |
|---|---|
| Serving | No OpenAI-compatible server. We write the `/v1/chat/completions` route and decide how tool steps appear in a chat stream. |
| Trajectories | No OpenAI or TRL export. We write a `ModelMessage → OpenAI messages` mapper (or capture from the Proxy, see §4). Each framework upgrade could add new message parts, which the policy explicitly allows. |
| Subagents | The ready-made `SubAgents` lives in the 0.x Harness. Use the stable core pattern instead (a tool that runs another Agent with `usage=ctx.usage`). Parallel subagents then come from concurrent tool execution. |
| Vendor tilt | Logfire is the default examples' backend; plain OTLP and MLflow work too. |

**Runner-up: Microsoft Agent Framework.**

- **For:** it is the only one with official Responses-API hosting helpers, documented vLLM reasoning hooks, and OTel GenAI conventions.
- **Against:** about 45 packages, centred on Azure and Foundry; `[BREAKING]` changes in minor releases; and the concurrency guarantee covers the Responses client, not the Chat Completions client that vLLM needs.

**Not recommended:**

- **smolagents:** text-flattened history, `tool_choice="required"` by default, and a stateful executor model.
- **ADK:** vLLM only through LiteLLM, and its own event format.
- **Strands:** Bedrock-format history.
- **OGX:** no user Python tools and no subagents.
- **Agents SDK:** 0.x breaking minors, tracing tied to OpenAI by default, and Responses-first. It is otherwise a close second.

**"Own loop + MCP SDK only" is the honest alternative.** The loop itself is short ([harnesses.md](harnesses.md#the-common-loop)), and its history *is* OpenAI messages, so trajectories come free. We would re-implement:

- schema from docstrings (or reuse `transformers.get_json_schema`);
- concurrent calls with per-call error handling;
- usage limits;
- MCP session management (the MCP `Client` makes that small);
- step streaming;
- OTel spans (`mlflow.openai.autolog()` would trace only the model calls).

Choose it only if the mapper or upgrade churn of PydanticAI proves costly in a spike.

### Tool building blocks to adopt

| Need | Adopt | Notes |
|---|---|---|
| Subagents | A built-in `delegate` tool that runs another stored Agent (same or other Endpoint) through PydanticAI's delegation pattern, passing `usage=ctx.usage` | Parallel subagents come free (concurrent tool calls). Cap depth ourselves, as Harness `max_depth=3` does. |
| Web search | SearXNG (self-hosted, JSON format enabled) behind a small built-in `web_search` tool, or `mcp-searxng` if every tool should be MCP | SearXNG is not an OGX provider; the MCP server is community-maintained Node |
| Fetch URL | Official `mcp-server-fetch` (Python, MIT/Apache) over stdio, private IPs blocked (default), with a proxy and user agent set | Not "production-ready" per its README, so wrap it with our own timeouts and size caps |
| Code execution | A built-in `run_python(code)` function tool that calls our Sandbox | Do not use smolagents `CodeAgent`; it needs a stateful kernel |
| User tools | Users write typed functions with Google docstrings; the **Harness Runner** serves them as an MCP server through the official SDK's `MCPServer`; the Agent connects over Streamable HTTP | Untrusted code stays out of the Agent process. The same functions can be passed to TRL `tools=` or wrapped in an `environment_factory` |
| External MCP servers | PydanticAI `MCPToolset` (Streamable HTTP; stdio only for servers we ship), `.prefixed()` per server | MCP SDK v2 / spec 2026-07-28 dropped sampling and elicitation from the server side |
| Endpoint flags | `--enable-auto-tool-choice --tool-call-parser <model>` and `--tool-strict-level function` on every Endpoint an Agent uses | Avoid `response_format` in agent runs (§5) |

### What we would still build ourselves

1. **The Agent object and its API:** CRUD, validation (Endpoint exists and has a tool parser; tool names unique; limits mapped to `UsageLimits`), and versioning.
2. **The Agent server:** a stateless FastAPI `/v1/chat/completions` that builds a PydanticAI `Agent` from the stored definition and runs it on the client's history.
   - Stream the final text as standard chunks.
   - Expose tool steps either as extra chunk fields or through a separate AG-UI endpoint for the Web UI.
   - A `/v1/responses` route later, if a store is wanted (MAF's `hosting-responses` is a good reference for the event mapping).
3. **Built-in tools:** `delegate`, `web_search`, `fetch` wiring, and `run_python`, with timeouts, output size caps, and per-Agent allow-lists.
4. **Trajectory capture:** a mapper to OpenAI messages plus a `tools` column. It parses arguments to dicts and adds tool names, which is what TRL needs. Alternatively, capture from the Endpoint Proxy's trace of the final request. Either way, store the result as a Dataset.
5. **Pipeline reuse:**
   - A distillation stage that runs the Teacher's Agent over prompts and writes trajectories with real tool results.
   - An evaluation stage over Agent runs.
   - A GRPO stage that turns the Agent's tools into TRL `tools=` or an `environment_factory` (TRL runs its own loop).
6. **Tracing wiring:** `mlflow.pydantic_ai.autolog()` or OTLP to MLflow's `/v1/traces`. Decide whether model-call spans from the Endpoint Proxy and agent spans share one trace (propagate `traceparent`).

---

## Pages I could not read

- Brave Search API pricing (`brave.com/search/api`, `api-dashboard.search.brave.com/documentation/pricing`): TLS handshake failure. The figures above come from search-result summaries.
- `openai.github.io/openai-agents-python/sandbox/`: 404.
- `pydantic.dev/docs/ai/models/openai-compatible/`: 404. I used `compatible-apis` instead.
- `adk.dev/agents/multi-agents/`: only a redirect stub to `workflows/`, which does not describe `ParallelAgent` history sharing.
- The A2A specification was read only up to about 100k characters; the binding-specific streaming sections were not reached.
- OGX: I found no OGX documentation on telemetry or stability, so the table says "not checked".
