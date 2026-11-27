# LLM harnesses: how open-source tools wrap model calls

Research notes for deciding where a user-defined harness runs on our platform: in the Endpoint Proxy (`packages/proxy/src/mlp_proxy/server.py`), in vLLM, or in a separate service. Researched November 2026 from primary sources only (official docs, source on GitHub, papers). Every claim links to its source. Versions move quickly, so check the link before relying on a detail.

There are two kinds of harness, and they need different things:

- **Output harness (guardrail).** It wraps a single model call: rewrite the request, constrain decoding, validate the answer, retry, block. It holds no state across calls. (Part 1)
- **Agent harness.** A loop around the model: run tools, feed their results back, manage the context, decide when to stop. It holds state across many model calls. (Part 2)

Part 3 maps both onto vLLM. The synthesis is at the end.

---

## Part 1: Output harnesses

### At a glance

| Tool | Where it sits | How a harness is defined | On failure | Streaming |
|---|---|---|---|---|
| vLLM structured outputs | Inference server | Request fields (`structured_outputs`, `response_format`) | Cannot fail structurally: invalid tokens are masked | Works, because the constraint applies per token |
| Outlines / XGrammar | Library inside the server | Schema, regex, or grammar | Same as above | Same as above |
| Instructor | Client library | Pydantic model plus validators (code) | Re-ask: the bad output and the error go back to the model | Partial objects; validators are not run on partials |
| Guardrails AI | Client library, or its own server | `Guard` plus hub validators (code or JSON) | `on_fail`: reask / fix / filter / refrain / exception / noop / fix_reask / custom | Validates per chunk window; re-ask not supported while streaming |
| NeMo Guardrails | Library, or its own OpenAI-compatible server | `config.yml` + Colang `.co` + `actions.py` | Rail blocks and returns a refusal; no re-ask loop | Buffers `chunk_size` tokens per check; can stream before checking |
| LiteLLM proxy | Proxy / gateway | `config.yaml` `guardrails:` entries plus a `CustomGuardrail` Python class | Hook raises an exception (block) or edits the data | `post_call` is audit-only on streams; the iterator hook can filter |
| Kong AI Gateway | Gateway (plugins) | Plugin config | 400 on a regex deny; an LLM rewrites the request or response | Not documented |
| Envoy AI Gateway (now "Agent Router") | Gateway | Kubernetes CRDs | Only header and body mutation; no guardrail feature listed | n/a |

### vLLM structured outputs (constrained decoding)

- **Constraint types:** `choice`, `regex`, `json` (JSON Schema), `grammar` (EBNF context-free grammar), and `structural_tag` (a JSON schema applied inside tags). Online requests send them as `extra_body={"structured_outputs": {...}}`. Offline code uses `SamplingParams(structured_outputs=StructuredOutputsParams(...))`. [vLLM docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- **The old `guided_*` fields were removed in v0.12.0.** For example, `guided_json` becomes `{"structured_outputs": {"json": ...}}`, and `guided_decoding_backend` is dropped. [vLLM docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- **OpenAI `response_format`** accepts `text`, `json_object`, `json_schema` and `structural_tag`. `json_object` is mapped to the internal `json_object=True` constraint. [source](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/generate/base/protocol.py), [validation](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/chat_completion/protocol.py)
- **Backends:** `xgrammar` and `guidance`; `auto` is the default and "will try to choose an appropriate backend based on the details of the request". Set it with `--structured-outputs-config.backend`. `lm-format-enforcer` is deprecated from v0.33.0 and is removed in v0.35.0. XGrammar and Guidance use Rust-style regex. [vLLM docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- **Reasoning models:** structured outputs work with a `--reasoning-parser`. To also constrain the reasoning, set `--structured-outputs-config.enable_in_reasoning=True`. [vLLM docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html)
- **Tool calling.** [vLLM tool calling docs](https://docs.vllm.ai/en/latest/features/tool_calling.html)
  - A **named function** in `tool_choice` is **constrained**: "vLLM will use structured outputs to ensure the response matches the tool parameter object". The docs add that this gives "a validly-parsable function call - not a high-quality one."
  - **`tool_choice: "required"`** is **constrained** too ("also uses structured outputs").
  - **`tool_choice: "auto"`** is **not constrained** by default. It needs `--enable-auto-tool-choice --tool-call-parser <name>`, and vLLM "extracts tool calls from raw text, so arguments may occasionally be malformed". The exception is when a tool sets `strict: true` or the server sets `--tool-strict-level function|parameter`; then structural-tag constraints apply.
  - **`tool_choice: "none"`** disables tool calls. `--exclude-tools-when-tool-choice-none` also removes the tool definitions from the prompt.
  - **Custom parsers** load with `--tool-parser-plugin`, a Python file with `ToolParser` implementations.
  - **vLLM never executes the tools.** The caller must "Handle the tool calls in your application logic".

### Outlines and XGrammar (how constrained decoding works)

- **Outlines** recasts generation as transitions of a finite-state machine compiled from a regex or grammar, with "an index over the language model's vocabulary". At each step, tokens that would leave the language are masked out, so the overhead per token is small. [Willard & Louf 2023](https://arxiv.org/abs/2307.09702)
  - It supports JSON schema / Pydantic, regex, `Literal` choices, CFGs, and function signatures.
  - It integrates with vLLM, Ollama, transformers, llama.cpp and OpenAI. [Outlines README](https://github.com/dottxt-ai/outlines)
- **XGrammar** handles full CFGs (a pushdown parser over a persistent stack). [XGrammar paper](https://arxiv.org/abs/2411.15100)
  - It splits the vocabulary into **context-independent tokens**, which are prechecked into cached masks, and **context-dependent tokens**, which are checked at runtime.
  - It overlaps grammar work with GPU execution. It claims "up to 100x speedup" and "near-zero overhead".
  - It is "the default structured generation backend for most LLM inference engines" (vLLM, SGLang, TensorRT-LLM, MLC-LLM). [XGrammar README](https://github.com/mlc-ai/xgrammar)
- **Consequence:** the output always parses. Whether the values are *right* is a separate question, which is the job of post-validation (next sections).

### Instructor

- **Where it sits:** client library. It patches the provider SDK, so `response_model=MyPydanticModel` is passed per call. [docs](https://python.useinstructor.com/concepts/reask_validation/)
- **How the schema reaches the model:** a `mode` setting, for example `TOOLS`, `TOOLS_STRICT`, `JSON` (`json_mode`), `JSON_SCHEMA`, `MD_JSON`, `RESPONSES_TOOLS`, and many provider-specific modes. [mode.py](https://github.com/567-labs/instructor/blob/main/instructor/v2/core/mode.py)
- **Validate and retry.** Pydantic validation errors and JSON decode errors trigger a re-ask. [docs](https://python.useinstructor.com/concepts/reask_validation/)
  - The assistant's failed message is appended to `messages`.
  - Then a `tool` message is appended per tool call, or a `user` message if the model made none: `"Validation Error found:\n{exception}\nRecall the function correctly, fix the errors"`. [openai handlers.py](https://github.com/567-labs/instructor/blob/main/instructor/v2/providers/openai/handlers.py)
- **`max_retries`** takes an int or a tenacity `Retrying`/`AsyncRetrying`. When retries run out it raises `InstructorRetryException`, which carries `n_attempts` and `failed_attempts`. [docs](https://python.useinstructor.com/concepts/retrying/)
- **`llm_validator`** is an LLM-judged `BeforeValidator`. Its error message is written by an LLM, which makes it useful for re-asking. [docs](https://python.useinstructor.com/concepts/reask_validation/)
- **Streaming:** `create_partial` yields partial objects in which every field is Optional, and the last value yielded is the complete one. The docs say "we do not support validators since they would not be able to be applied to the streaming response". [docs](https://python.useinstructor.com/concepts/partial/)
- **Tool loops:** none.

### Guardrails AI

- **Where it sits:** a client library (`Guard`), or the separate **Guardrails server** (`guardrails-api`), which wraps the LLM call.
- **How a harness is defined.** In code:
  - `Guard().use(validator, ...)`, `Guard.for_pydantic(...)`, or `Guard.for_string(...)`; validators come from the Guardrails Hub.
  - Calling the guard runs the LLM; `guard.parse()` and `guard.validate()` check output you already have. [guard.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/guard.py)
  - The server loads guards from a `--config` Python file, which instantiates `Guard` objects, or stores them through `POST /guards`. [start.py](https://github.com/guardrails-ai/guardrails-api/blob/main/guardrails_api/cli/start.py), [example config.py](https://github.com/guardrails-ai/guardrails/blob/main/server_ci/config.py), [routes](https://github.com/guardrails-ai/guardrails-api/blob/main/guardrails_api/api/guards.py)
- **`on_fail` actions** (`OnFailAction`): `REASK`, `FIX` (a static fix), `FILTER` (drop invalid values), `REFRAIN` (return an empty value), `NOOP`, `EXCEPTION`, `FIX_REASK` (fix, re-validate, then re-ask), `CUSTOM` (call your function with the value and the `FailResult`s). [on_fail.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/types/on_fail.py)
- **Re-ask:** `num_reasks`, which defaults to 1. [guard.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/guard.py)
  - For strings, the model receives: "This was a previous response you generated: ====== ${previous_response} ====== Generate a new response that corrects your old response such that the following issues are fixed ${error_messages}".
  - For JSON: "I was given the following JSON response, which had problems due to incorrect values ... Help me correct the incorrect values based on the given error messages". Only the failing sub-schema is re-asked. [constants.xml](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/constants.xml), [reask.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/actions/reask.py)
- **Server / OpenAI-compatible proxy mode:**
  - `POST /guards/{id}/openai/v1/chat/completions` accepts an OpenAI chat request. It calls the LLM itself and returns the completion with a `guardrails` field (for example `validation_passed`). `stream: true` returns `text/event-stream`.
  - `POST /guards/{id}/validate` validates text you pass in, and can also call the LLM (`llm_api`, `num_reasks`). [guards.py](https://github.com/guardrails-ai/guardrails-api/blob/main/guardrails_api/api/guards.py)
- **Streaming:**
  - Each validator collects chunks in `accumulated_chunks` until its `_chunking_function` returns a complete unit. The default is a sentence (`split_sentence_word_tokenizers_jl_separator`). Then it validates that unit. [validator_base.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/validator_base.py)
  - Re-ask is not available while streaming: "Reasks are not yet supported with streaming. Please remove reasks from schema or disable streaming." [stream_runner.py](https://github.com/guardrails-ai/guardrails/blob/main/guardrails/run/stream_runner.py)
- **Tool loops:** none.

### NVIDIA NeMo Guardrails

- **Where it sits:** a library (`LLMRails(RailsConfig.from_path(...)).generate(...)`), or a server. It calls the main LLM itself. [README](https://github.com/NVIDIA-NeMo/Guardrails)
- **How a harness is defined:** a config folder containing [README](https://github.com/NVIDIA-NeMo/Guardrails):
  - `config.yml`: models, active rails, custom data.
  - `*.co`: Colang flows.
  - `actions.py`: custom Python actions.
  - `config.py`: initialization code.
  - `prompts.yml`: prompts for LLM-based checks.
- **Rail types.** [config docs](https://docs.nvidia.com/nemo/guardrails/configure-guardrails/yaml-schema/guardrails-configuration.md)
  - **input** runs on the user message (for example `self check input`, `jailbreak detection heuristics`, `mask sensitive data on input`).
  - **retrieval** runs on RAG chunks.
  - **dialog** steers the flow, working on canonical forms.
  - **execution** runs around tool or action calls (`check tool input`, `check tool output`).
  - **output** runs on the answer (`self check output`, `self check facts`).
  - `rails.input.parallel: True` and `rails.output.parallel: True` run the rails concurrently.
- **A rail is a Colang flow.** If the check fails, it returns a refusal and stops; it does not re-ask. [Colang tutorial](https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/colang/colang-1/tutorials/4-input-rails)
  ```
  define flow self check input
    $allowed = execute self_check_input
    if not $allowed
      bot refuse to respond
      stop
  ```
- **Server mode:** `/v1/chat/completions` is "compatible with the OpenAI Chat Completions API". [server docs](https://docs.nvidia.com/nemo/guardrails/run-guardrailed-inference/using-fastapi-server/chat-with-guardrailed-model.md)
  - It takes an extra `guardrails` object: `config_id` / `config_ids`, `thread_id`, `context`, `options`.
  - SSE streaming is supported; threads are not supported in streaming mode.
- **Streaming output rails** are configured under `rails.output.streaming`. [streaming docs](https://docs.nvidia.com/nemo/guardrails/v0.22.0/configure-guardrails/yaml-schema/streaming/output-rail-streaming.md)
  - Keys: `enabled` (default False), `chunk_size` (default 200 tokens buffered per check), `context_size` (default 50 tokens of overlap), `stream_first` (default True).
  - With `stream_first: True`, tokens reach the client *before* the check. A blocked chunk therefore emits `{"error": {...}}` and ends the stream after the client has already seen that text. `stream_first: False` holds every chunk until it passes.

### LiteLLM proxy

- **Where it sits:** an OpenAI-compatible proxy or gateway in front of any provider, including vLLM.
- **How a harness is defined:** in `config.yaml`. [quick start](https://docs.litellm.ai/docs/proxy/guardrails/quick_start)
  ```yaml
  guardrails:
    - guardrail_name: "my-guard"
      litellm_params:
        guardrail: custom_guardrail.myCustomGuardrail   # module.Class, or a vendor name
        mode: [pre_call, post_call]
        default_on: true
  ```
  - **Modes:** `pre_call` (on input, before the call), `during_call` (on input, in parallel with the call; the response is held until the check ends), `post_call` (on input and output after the call), `logging_only` (in the background, with no effect on the response).
  - **Per request:** a client can pick guardrails with `"guardrails": [...]` in the body. The `x-litellm-applied-guardrails` response header lists what ran.
  - **`stream_scope`:** `streaming`, `non_streaming` or `both`.
- **`CustomGuardrail` hooks**, in Python. [custom guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail)
  - `async_pre_call_hook` can edit and return `data`.
  - `async_moderation_hook` runs in parallel and can only accept or reject.
  - `async_post_call_success_hook` receives the full response.
  - `async_post_call_streaming_iterator_hook` receives the whole upstream stream and yields `ModelResponseStream`s.
  - To block, raise an exception. To mask, edit `texts` or `tool_calls` in `apply_guardrail`.
- **Streaming:** `post_call` on a stream is "audit-only". To filter or block a stream in real time you must use the iterator hook, which can buffer the stream because it owns the generator. [custom guardrail docs](https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail)
- **Re-ask / tool loops:** none built in.

### Kong AI Gateway and Envoy AI Gateway

- **Kong** (plugins on `llm/v1/chat`):
  - `ai-prompt-guard` checks PCRE allow and deny lists against user messages and answers 400 on a match. It checks requests only. [docs](https://developer.konghq.com/plugins/ai-prompt-guard/)
  - `ai-prompt-decorator` prepends or appends chat messages. [docs](https://developer.konghq.com/plugins/ai-prompt-decorator/)
  - `ai-request-transformer` and `ai-response-transformer` send the request or response body to a second LLM with `config.prompt` as the system message, and replace the body with its reply.
    - `parse_llm_response_json_instructions` lets that LLM set headers and status. [request](https://developer.konghq.com/plugins/ai-request-transformer/), [response](https://developer.konghq.com/plugins/ai-response-transformer/)
    - The docs warn that "if the model does not produce strict JSON, the proxy chain cannot function correctly". [request](https://developer.konghq.com/plugins/ai-request-transformer/)
  - `ai-semantic-prompt-guard` is Enterprise-only. Streaming is not documented for any of these plugins.
- **Envoy AI Gateway**, renamed "Agent Router" ("Formerly Envoy AI Gateway"):
  - It lists provider routing, fallback, token rate limiting, an MCP gateway, and **header and body mutations**, but no guardrail capability. [capabilities](https://theagentrouter.ai/docs/capabilities/)
  - Body mutation is request-side only: `bodyMutation.set` and `remove` on top-level JSON fields, up to 16 entries, on `AIServiceBackend` or `AIGatewayRoute`. [mutations](https://theagentrouter.ai/docs/capabilities/traffic/header-body-mutations/)

---

## Part 2: Agent harnesses

### At a glance

| Tool | Loop runs in | Tools execute | State lives | Turn limit (default) | Stops when |
|---|---|---|---|---|---|
| OpenAI Agents SDK | Client (`Runner`) | Function tools in process; hosted tools and `HostedMCPTool` on OpenAI; local MCP over stdio or HTTP | App list, `session`, or server (`previous_response_id` / `conversation_id`) | `max_turns`, 10 → `MaxTurnsExceeded` | Final output of `output_type` with no tool calls; `tool_use_behavior` |
| OpenAI Responses API | Server, for built-in tools | Server for web/file search, code interpreter, remote MCP; client for function tools | Server (`store`, `previous_response_id`) | n/a | Model answers without a built-in tool call, or returns a `function_call` |
| OGX (formerly llama-stack) | Server (Responses API) | Server: file_search, web_search, MCP; client: functions | Server response store | `max_infer_iters`, 10; `max_tool_calls` | No tool calls, or a limit reached |
| smolagents | Client (`MultiStepAgent`) | `CodeAgent`: code in a local AST interpreter or a remote sandbox | `agent.memory` (steps) | `max_steps`, 20 → `AgentMaxStepsError` plus a forced final answer | `final_answer` and `final_answer_checks` |
| LangGraph `create_react_agent` (deprecated) → LangChain `create_agent` | Client (graph) | `ToolNode` in process | Graph state plus a checkpointer | `recursion_limit` (env default 10007); `remaining_steps` | No tool calls |
| OpenAI Codex CLI | Client (Rust) | Shell commands in an OS sandbox (bubblewrap + seccomp on Linux); MCP servers | Client history, compacted | none found in config | Model ends the turn |
| OpenHands SDK | Client or a containerized agent server | `ToolExecutor` in the workspace (local, or Docker) | Event-sourced `ConversationState` on disk | not specified in the paper | Finish / pause / confirmation |

### The common loop

Every tool above implements the same loop. They differ in where state and tools live.

```
messages = [system, user]
for turn in range(max_turns):
    reply = model(messages, tools)                 # optionally constrained (output_type / response_format)
    if no tool calls in reply: return reply        # optionally output-guardrail it first
    for call in reply.tool_calls:
        result = run(call)                         # in process / sandbox / MCP / hosted
        messages += [reply, tool_result(call.id, result)]
    messages = compact_if_too_long(messages)       # truncation, summarization, or clearing old tool outputs
raise MaxTurns
```

### OpenAI Agents SDK

- **Loop:** call the LLM; if the output is final, return it; on a handoff, switch agent and loop; on tool calls, "we run those tool calls, append the results, and re-run the loop". Exceeding `max_turns` raises `MaxTurnsExceeded`, and `max_turns=None` disables the limit. [running agents](https://openai.github.io/openai-agents-python/running_agents/)
  - The default is `DEFAULT_MAX_TURNS = 10`. [run_config.py](https://github.com/openai/openai-agents-python/blob/main/src/agents/run_config.py)
- **Stop rules:** `tool_use_behavior`, `output_type`. [agent.py](https://github.com/openai/openai-agents-python/blob/main/src/agents/agent.py)
  - `tool_use_behavior` is `"run_llm_again"` (default), `"stop_on_first_tool"`, `StopAtTools(...)`, or a function.
  - `output_type` makes the final answer a typed object, sent as a strict JSON schema by default (`strict_json_schema=True`). [agent_output.py](https://github.com/openai/openai-agents-python/blob/main/src/agents/agent_output.py)
- **Tools.** [tools](https://openai.github.io/openai-agents-python/tools/), [MCP](https://openai.github.io/openai-agents-python/mcp/)
  - `@function_tool` derives a schema from the function signature and runs locally. On an error, `failure_error_function` tells the model what went wrong, or re-raises if set to `None`.
  - Hosted tools (`WebSearchTool`, `FileSearchTool`, `CodeInterpreterTool`, `HostedMCPTool`) "execute for the model on OpenAI servers".
  - Local MCP connects through `MCPServerStdio` (a subprocess) or `MCPServerStreamableHttp`.
- **Guardrails are tripwires, not re-asks.** [guardrails](https://openai.github.io/openai-agents-python/guardrails/)
  - `@input_guardrail` runs on the first agent only. It runs in parallel by default; `run_in_parallel=False` blocks until it finishes.
  - `@output_guardrail` runs on the final output of the last agent.
  - Each returns `GuardrailFunctionOutput(tripwire_triggered, output_info)`. A trip raises `InputGuardrailTripwireTriggered` or `OutputGuardrailTripwireTriggered`.
  - Tool guardrails (`tool_input_guardrails`, `tool_output_guardrails`) wrap each function-tool call.
- **State:** four options. [running agents](https://openai.github.io/openai-agents-python/running_agents/)
  - `result.to_input_list()`: the app keeps the history.
  - `session`: the SDK stores the history.
  - Server-managed: `conversation_id`, or `previous_response_id` (`auto_previous_response_id=True`).
- **Streaming:** `Runner.run_streamed()` → `.stream_events()`. [running agents](https://openai.github.io/openai-agents-python/running_agents/)
- **With vLLM / non-OpenAI models:** use `OpenAIChatCompletionsModel` with a custom `base_url`, or `set_default_openai_api("chat_completions")`. [models](https://openai.github.io/openai-agents-python/models/)
  - Responses-only features are rejected or dropped on that path; `strict_feature_validation=True` fails fast instead.
  - The docs warn that providers without `json_schema` support can produce malformed JSON.

### OpenAI Responses API

- **Server-side vs client-side tools.** [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
  - Built-in tools (web search, file search, code interpreter, computer use, remote MCP) "run server-side within a single request".
  - Your own functions come back as `function_call` items. You answer with `function_call_output` items, matched by `call_id`.
- **State:** responses are stored by default (`store: false` opts out). `previous_response_id` chains turns on the server; earlier input tokens are still billed. [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- **Structured output:** moves from `response_format` to `text.format`. [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- **Streaming:** typed semantic events such as `response.output_text.delta` and `response.completed`. [migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- **Remote MCP:** a `{"type":"mcp","server_label","server_url","require_approval"}` tool. [MCP guide](https://developers.openai.com/api/docs/guides/tools-connectors-mcp)
  - The API emits `mcp_list_tools`, then `mcp_call` items. "The API will make a request to the remote MCP server to call the tool".
  - Approval is required by default: the API returns `mcp_approval_request`, and the client answers with `mcp_approval_response`.

### OGX (formerly llama-stack)

- **Renamed:** "Llama Stack is now OGX". [README](https://github.com/llamastack/llama-stack)
- **Responses API is the recommended path**; the session-based Agents API is legacy. [Responses vs Agents](https://github.com/llamastack/llama-stack/blob/main/docs/docs/building_applications/responses_vs_agents.mdx)
  - The server runs `file_search`, `web_search`, MCP and function tools, and chains turns with `previous_response_id`.
  - **Guardrails:** `guardrails=true` on a request requires a `moderation_endpoint` configured on the server.
- **Loop:** [agent execution loop](https://github.com/llamastack/llama-stack/blob/main/docs/docs/building_applications/agent_execution_loop.mdx)
  1. Input guardrails.
  2. Inference.
  3. If there are tool calls: guardrail the tool input, execute, feed the results back.
  4. Repeat until there are no tool calls, `max_infer_iters` is reached, or the token limit is exceeded.
  5. Final output guardrail.
  - In source, the defaults are `max_infer_iters=10` and an optional `max_tool_calls`. [openai_responses.py](https://github.com/llamastack/llama-stack/blob/main/src/ogx/providers/inline/responses/builtin/responses/openai_responses.py)
- **Context management:** [streaming.py](https://github.com/llamastack/llama-stack/blob/main/src/ogx/providers/inline/responses/builtin/responses/streaming.py)
  - On a provider context-length error, it drops the oldest turn and retries.
  - Compaction summarizes with a "CONTEXT CHECKPOINT COMPACTION" prompt, triggered by `default_compact_threshold`. [config.py](https://github.com/llamastack/llama-stack/blob/main/src/ogx/providers/inline/responses/builtin/config.py)
- **Streaming guardrails:** output text is checked in batches of `_GUARDRAIL_BATCH_CHARS = 200`, with events held back until each check passes. [streaming.py](https://github.com/llamastack/llama-stack/blob/main/src/ogx/providers/inline/responses/builtin/responses/streaming.py)

### smolagents

- **Loop:** `MultiStepAgent` (ReAct). Memory is a list of steps (`SystemPromptStep`, `TaskStep`, `ActionStep`, `PlanningStep`). [ReAct guide](https://huggingface.co/docs/smolagents/conceptual_guides/react)
  1. `write_memory_to_messages()` turns memory into chat messages.
  2. Call the model.
  3. Parse the action: JSON for `ToolCallingAgent`, a Python snippet for `CodeAgent`.
  4. Execute it and log the result as an `ActionStep`.
  5. Run `step_callbacks`. Optional planning every `planning_interval` steps.
- **Limits:** `max_steps=20`. At the limit it records `AgentMaxStepsError` and calls `provide_final_answer` to force an answer. `final_answer_checks` validate a final answer before it is accepted. `run(stream=True)` streams the steps. [agents.py](https://github.com/huggingface/smolagents/blob/main/src/smolagents/agents.py)
- **Execution:** [secure code execution](https://huggingface.co/docs/smolagents/tutorials/secure_code_execution)
  - The default `LocalPythonExecutor` is an AST interpreter with an import allowlist and capped operation counts. The docs warn that "no local python sandbox can ever be completely secure".
  - `executor_type="e2b"|"docker"|"modal"|"blaxel"` sends only the code snippets to a sandbox; the model calls stay local.

### LangGraph prebuilt ReAct agent → LangChain `create_agent`

- **Deprecated:** `create_react_agent` "has been moved to `langchain.agents`... `create_agent`". [chat_agent_executor.py](https://github.com/langchain-ai/langgraph/blob/main/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py)
- **Loop:** the graph alternates an `agent` node (LLM) and a `tools` node until a reply has no tool calls. [chat_agent_executor.py](https://github.com/langchain-ai/langgraph/blob/main/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py)
  - `version="v2"` sends each tool call to its own tool node through the `Send` API.
  - `pre_model_hook` trims or summarizes the history (`llm_input_messages`); there is also a `post_model_hook`.
  - `response_format` makes **a separate LLM call after the loop**, using `.with_structured_output`.
- **Stop condition:** [chat_agent_executor.py](https://github.com/langchain-ai/langgraph/blob/main/libs/prebuilt/langgraph/prebuilt/chat_agent_executor.py), [is_last_step.py](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/managed/is_last_step.py)
  - `remaining_steps` is `recursion_limit` minus the current step. When it drops below 2 while the reply still has tool calls, the agent answers "Sorry, need more steps to process this request."
  - The default `recursion_limit` is `LANGGRAPH_DEFAULT_RECURSION_LIMIT`, "10007" when unset. [_config.py](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/_internal/_config.py)
  - State persists through a `checkpointer`.
- **`create_agent` middleware** (hooks: `before_model`, `after_model`, `wrap_model_call`, `wrap_tool_call`). [custom middleware](https://docs.langchain.com/oss/python/langchain/middleware/custom)
  - Built-ins include `SummarizationMiddleware`, `ModelCallLimitMiddleware` (`run_limit`, `thread_limit`), `ToolCallLimitMiddleware`, `ContextEditingMiddleware` (clears old tool outputs), `HumanInTheLoopMiddleware`, `ModelRetry`, `ToolRetry` and `PII`. [built-in middleware](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
  - **Structured output** uses `ProviderStrategy` (native, provider-enforced) or `ToolStrategy` (an artificial tool call). With `handle_errors`, a validation failure goes back as a `ToolMessage` ("Failed to parse structured output for tool ... Please fix your mistakes") and the model retries. [structured output](https://docs.langchain.com/oss/python/langchain/structured-output)

### OpenAI Codex CLI

- **Loop runs on the client:** Rust core, Responses API only. `wire_api` accepts only `responses`. [config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
  - A per-turn session streams one or more Responses requests over a cached WebSocket, which can reuse `previous_response_id` incrementally. [client.rs](https://github.com/openai/codex/blob/main/codex-rs/core/src/client.rs)
- **Context:** [config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
  - `model_auto_compact_token_limit` is the "Token threshold that triggers automatic history compaction".
  - `model_context_window` sets the context size.
  - `tool_output_token_limit` caps each tool output stored in history.
  - No max-turns setting appears in the config reference.
- **Tools:** shell commands run under `sandbox_mode` (`read-only | workspace-write | danger-full-access`) and `approval_policy`. MCP servers are configured with `mcp_servers.<id>.command` (stdio) or `.url` (streamable HTTP), with `tool_timeout_sec` (default 60 s). [config reference](https://learn.chatgpt.com/docs/config-file/config-reference)
  - On Linux the sandbox is bubblewrap for filesystem and namespace isolation, plus seccomp. [linux-sandbox README](https://github.com/openai/codex/blob/main/codex-rs/linux-sandbox/README.md)
  - The agent runs on the host; only the commands it launches are sandboxed.

### OpenHands Software Agent SDK

- **State:** "all changing variables live in ConversationState, making it the only stateful component". It is event-sourced: `base_state.json` plus one JSON file per event, replayed to resume. [paper §4.2](https://arxiv.org/html/2511.03690v2)
- **Loop:** event-driven, step by step, with `pause()` / `run()`; pausing persists the state. The paper lists "stuck detection" but does not describe it. [paper §4.5, §4.7](https://arxiv.org/html/2511.03690v2)
- **Context:** `LLMSummarizingCondenser` by default. It removes forgotten events and inserts summaries before each LLM call; the paper reports up to 2× lower cost. [paper §4.6](https://arxiv.org/html/2511.03690v2)
- **Tools:** an Action (Pydantic input schema), a `ToolExecutor`, and an Observation. MCP tools are "first-class SDK tools", executed through FastMCP. [paper §4.4](https://arxiv.org/html/2511.03690v2)
  - **Where they run:** `LocalWorkspace` runs in process on the host. `DockerWorkspace` runs an agent server inside a container ("Each agent instance runs in an independent container"). [paper §4.10](https://arxiv.org/html/2511.03690v2), [SDK docs](https://docs.openhands.dev/sdk/arch/sdk)
- **Safety:** `SecurityAnalyzer` rates each tool call. A `ConfirmationPolicy` (`ConfirmRisky`) can put the agent in `WAITING_FOR_CONFIRMATION`. [paper §4.9](https://arxiv.org/html/2511.03690v2)
- **Streaming:** events stream over WebSocket from the agent server. [paper §4.10](https://arxiv.org/html/2511.03690v2)

---

## Part 3: How to do it with vLLM

### What vLLM provides today

| Need | vLLM feature | Since | Source |
|---|---|---|---|
| Enforce JSON / regex / choice / grammar | `structured_outputs` or `response_format` (`json_object`, `json_schema`, `structural_tag`) | `guided_*` removed in v0.12.0 | [docs](https://docs.vllm.ai/en/latest/features/structured_outputs.html) |
| Valid tool-call JSON | `tool_choice` named or `required` (constrained); `auto` plus `strict` / `--tool-strict-level` | "required" with `$defs`: v0.10.0 | [docs](https://docs.vllm.ai/en/latest/features/tool_calling.html), [v0.10.0](https://github.com/vllm-project/vllm/releases/tag/v0.10.0) |
| Parse tool calls from text | `--enable-auto-tool-choice --tool-call-parser`, `--tool-parser-plugin` | | [cli_args.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/common/cli_args.py) |
| Responses API | `/v1/responses`, `/v1/responses/{id}`, `/cancel` | v0.10.0 | [endpoints](https://docs.vllm.ai/en/latest/serving/online_serving/), [v0.10.0](https://github.com/vllm-project/vllm/releases/tag/v0.10.0) |
| Server-side built-in tools / MCP | `--tool-server demo` or `host:port,...` (MCP over SSE); `tools: [{type: "mcp", server_label}]` | v0.10.1 (gpt-oss) | [v0.10.1](https://github.com/vllm-project/vllm/releases/tag/v0.10.1), [GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html) |
| Code-level hooks | `--middleware` (ASGI, an import path), `--logits-processors` | | [cli_args.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/common/cli_args.py), [arg_utils.py](https://github.com/vllm-project/vllm/blob/main/vllm/engine/arg_utils.py) |

Details and limits of vLLM's Responses API:

- **The store is off by default.** [serving.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/responses/serving.py)
  - Without `VLLM_ENABLE_RESPONSES_API_STORE=1`, "the 'store' option is (silently) ignored", so `previous_response_id` and background mode have nothing to look up.
  - With it on, responses live in an in-process dict that is never cleaned up ("This may cause a memory leak"). That is per-replica, in-memory state, which does not fit a stateless or multi-replica setup.
- **The server-side tool loop is narrow.** [serving.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/responses/serving.py), [context.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/responses/context.py)
  - vLLM loops `generate → need_builtin_tool_call() → call_tool() → append → generate` until there is no built-in call or `max_tool_calls` is spent.
  - Only built-in tools take part (`python` / `code_interpreter`, `browser` / `web_search_preview`, `container`, plus MCP labels). Ordinary function tools are always returned to the client.
  - The full loop runs for gpt-oss (`HarmonyContext`). For other models it runs only with `VLLM_USE_EXPERIMENTAL_PARSER_CONTEXT` (`ParsableContext`); otherwise `SimpleContext.need_builtin_tool_call()` returns `False`.
- **MCP servers are fixed at launch.** They come from the server's `--tool-server` list (SSE). A request names one by `server_label`, not by an arbitrary `server_url`. [tool_server.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/mcp/tool_server.py), [cli_args.py](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/common/cli_args.py)
- **The demo Python tool** needs Docker, or `PYTHON_EXECUTION_BACKEND=dangerously_use_uv`, which runs model code on the vLLM host. [GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)
- **gpt-oss function calling** supports only `tool_choice="auto"`, and not on the streaming Responses API. [GPT-OSS recipe](https://docs.vllm.ai/projects/recipes/en/latest/OpenAI/GPT-OSS.html)

### Output harness with vLLM: what goes where

| Layer | In vLLM | Must live outside vLLM (our proxy or a service) |
|---|---|---|
| Request rewriting (system-prompt decoration, injecting `response_format`) | none | Proxy: rewrite the JSON body before forwarding. Stateless, no extra model call. |
| Constrained decoding (JSON schema, regex, choice, grammar) | Yes: the request carries the constraint | Nothing more. The proxy only adds the field. |
| Semantic post-validation (Pydantic validators, business rules) | No | A validator that needs the whole answer, so the proxy must buffer the stream. User code would have to run in the Sandbox. |
| Re-ask on failure | No | Proxy: send a second request with the bad answer and the error appended (Instructor / Guardrails pattern). Bounded by `max_retries`. |
| Input/output classifiers (moderation, PII, jailbreak) | No (`--middleware` is in-process ASGI only) | A proxy hook calling a classifier, which could be another Endpoint we host. Streaming: buffer per window (NeMo `chunk_size`, Guardrails sentences, OGX 200 characters). |

### Agent harness with vLLM: what goes where

| Concern | vLLM today | Outside vLLM |
|---|---|---|
| Valid tool-call syntax | Yes (`required` / named / `strict`) | — |
| Executing function tools | No; always returned to the caller | The loop runner (client SDK, or a service of ours) |
| Server-side tools / MCP | Only built-in tools from `--tool-server`, fully only for gpt-oss | For any model: our own loop, with tools in the Sandbox |
| Conversation state (`previous_response_id`) | Optional in-memory dict per replica, never evicted | A store (Postgres) in a stateful service, or the client keeps the history |
| Compaction / truncation | No | Loop runner (summaries like OGX/Codex, or drop the oldest turn) |
| Turn limits | `max_tool_calls` for built-in tools only | Loop runner (`max_turns`) |
| Streaming intermediate steps | Responses events for built-in tool turns | Loop runner emits its own events (Agents SDK, OGX) |

---

## Synthesis

### Taxonomy

| Pattern | What it does | Examples | Needs state? | Extra model calls |
|---|---|---|---|---|
| **Request rewriting** | Adds or changes messages, system prompt, `response_format`, tool definitions | Kong prompt decorator, LiteLLM `pre_call`, Envoy body mutation | No | 0 (or 1 for Kong's LLM transformer) |
| **Constrained decoding** | Masks invalid tokens so the output always parses | vLLM `structured_outputs`, XGrammar, Outlines | No | 0 |
| **Post-validation with re-ask** | Validates the full answer; on failure, sends the bad output and the error back | Instructor, Guardrails AI `reask`, LangChain `ToolStrategy.handle_errors` | Only within one request | 0..N retries |
| **Input/output classifiers** | Allow or block or mask, before, during, or after the call | NeMo rails, LiteLLM guardrails, Agents SDK tripwires, OGX shields, Kong prompt guard | No | 0..1 classifier calls per check |
| **Server-side agent loop** | Model ↔ tools until done, with context management and limits | Responses API built-ins, OGX, vLLM `--tool-server` (gpt-oss) | Yes (history, tool sessions) | Many |

### What fits a stateless proxy in front of vLLM

- **Fits well:**
  - Request rewriting, including turning a harness's "enforce this schema" into `response_format` / `structured_outputs` on the forwarded request.
  - Input classifiers.
  - Output blocking or masking on the complete answer.
- **Fits, with a streaming cost:**
  - Post-validation and re-ask. The proxy must either buffer the whole answer (and give up token streaming) or stream optimistically and append an error at the end, as NeMo does with `stream_first`.
  - Every re-ask tool turns validation errors into a new request, and none of them re-asks while streaming (Guardrails AI says so explicitly; Instructor skips validators on partials).
  - Each retry is a full extra generation, all inside one HTTP request, so the proxy stays stateless.
- **Constrains user code:** validators written in Python are untrusted. They must run as Sandbox Snippets called by the proxy. A declarative harness (JSON Schema, regex, choice lists, a classifier Endpoint) needs no Sandbox.
- **Does not fit:** agent loops. They need tool execution (Sandbox), conversation state across requests (the `previous_response_id` store), compaction, and turn limits. Every tool studied keeps that state in the loop runner (client SDK, OGX server, Codex client, OpenHands event log), not in a pass-through proxy.
  - vLLM's own store is per-replica memory that is never evicted, and its built-in tool loop fully works only for gpt-oss.
  - A server-side agent harness would be a separate, stateful service in front of vLLM, or the loop stays in the client (Agents SDK / LangChain pointed at the Endpoint).

### Near-universal practice for "enforce JSON"

1. **Constrain at decode time with a JSON Schema.** OpenAI `response_format: {"type": "json_schema", ...}` (or `text.format` in Responses) is the common interface. vLLM implements it with XGrammar or Guidance, and the client libraries prefer it when available (LangChain's `ProviderStrategy`, the Agents SDK's strict `output_type`, Instructor's `TOOLS_STRICT` / `JSON_SCHEMA` modes).
   - The fallback is a forced tool call (`tool_choice` named or `required`), which vLLM also constrains. [vLLM](https://docs.vllm.ai/en/latest/features/tool_calling.html), [LangChain](https://docs.langchain.com/oss/python/langchain/structured-output)
2. **Then validate the content in code** (Pydantic), because constrained decoding guarantees the output parses, not that it is right ("validly-parsable ... not a high-quality one").
3. **Re-ask on validation failure.** Append the model's output and the error text, retry 1–3 times, then raise. Instructor, Guardrails AI and LangChain all do this, and none of them does it mid-stream.

For our proxy, a JSON harness is therefore mostly a request rewrite: inject `response_format` from the user's schema. Optional post-validation and re-ask comes on top, either declarative (JSON Schema keywords) or as user Python run in the Sandbox.
