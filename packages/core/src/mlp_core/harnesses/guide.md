# Writing a Harness

A Harness is one Python file that an Endpoint runs around its model. Decorators from the `harness` module mark what each function does; undecorated functions are helpers. A file may mix roles. An Endpoint runs its Harnesses in the order it lists them.

```python
from harness import Block, Retry, check, context, prepare, tool
```

## The four roles

### `@prepare`: `(request: dict) -> dict`

Runs before the model on each chat (`/v1/chat/completions`) or completion (`/v1/completions`) request, and again before each retry. It gets the request as the client sent it, with the Endpoint's system prompt first and the tools the model may call in `tools`, and returns the request the model should get, for example with `response_format` added. It doesn't run inside Subagents.

### `@context`: `(messages: list[dict]) -> list[dict]`

Runs before every model call of a chat's tool loop, Subagents included, and returns the messages the model gets for that call, for example with old tool results shortened. It gets OpenAI chat messages: `system`, `user`, `assistant` (with `tool_calls`) and `tool`. What it returns must end with a `user` or `tool` message. It changes only what the model sees, not what the client gets back. Completion requests have no messages, so it doesn't run there. The Context trimmer Harness ships one.

```python
@context
def drop_old_turns(messages: list[dict]) -> list[dict]:
    """Keeps the system prompt and the newest 20 messages."""
    system = [message for message in messages if message["role"] == "system"]
    rest = [message for message in messages if message["role"] != "system"]
    return system + rest[-20:]
```

### `@tool`: a typed function the model may call

Its name, its docstring and its typed parameters become the JSON Schema the model sees. The docstring is Google style and must describe every parameter under `Args:`, or saving is refused. Return anything JSON can hold; it goes back to the model. If it raises, the model sees `error: <the exception>` and carries on.

```python
@tool
def lookup_order(order_id: str, include_items: bool = False) -> dict:
    """Finds an order by its ID.

    Args:
        order_id: The order's ID, such as A-1042.
        include_items: Whether to list the order's items too.
    """
    ...
```

A tool named `spawn_subagent` returning `{"system_prompt": ..., "task": ...}` starts a Subagent: a fresh conversation on the same model with that system prompt and task, the Endpoint's tools, and no `@prepare` or `@check`; its `@context` functions do run. Its final answer is the tool's result. The Subagents Harness ships one with five roles.

### `@check`: `(text: str) -> str | Retry | Block`

Runs on the final answer only; an answer that only calls the client's tools is not checked. Return:

- the text as the client should get it, edited or not;
- `Retry("what was wrong")`: the answer and "Your answer was rejected: what was wrong. Answer again." go back to the model, which answers again from `@prepare`, up to the Harness's max retries; after that the last answer stays;
- `Block("why")`: the client gets HTTP 422 naming the Harness and why, or an error event if the answer is streaming.

A Harness's check mode says how it sees the answer:

- `whole`: the whole answer at once; it can retry. The client gets nothing of the answer until every check passed it.
- `stream`: windows of about its window size in characters, cut at whitespace, as the answer streams. It can edit or block a window but not retry.

## Request and answer shapes

A chat request is OpenAI's: `{"model": ..., "messages": [{"role": "system" | "user" | "assistant" | "tool", "content": ...}], "tools": [...], "temperature": ..., "max_tokens": ..., ...}`. A completion request has `prompt` instead of `messages`. The client gets an OpenAI chat completion; while the model calls Harness tools, a streaming client also gets extra events (`tool_call`, `tool_result`, `subagent_start`, `subagent_end`) whose data has empty `choices`, which ordinary clients ignore.

## What runs where

The Runner runs each Harness in a few Python processes of its own, each answering one call at a time, with internet access. Its packages: the standard library, `httpx2`, `jsonschema`, `markdownify`, `readabilipy`, `pydantic` and `mcp`. Code the model writes belongs in the Sandbox, through the Python Harness's `run_python`, not here.

Limits, set by the platform: a `@prepare`, `@context` or `@check` call may take 2 seconds and a `@tool` call 60 seconds; each process may use 512 MB. A call that hits a limit fails, and its process starts again. Anything a function `print()`s is kept with its call for 30 days, shown on the Harness's page.

An Endpoint limits each request, Subagents included: model calls (150), tool calls (500), tokens (2,000,000) and Subagent depth (2). A request that hits one gets HTTP 422 `{"error": {"type": "harness_limit", "limit": ..., "max": ..., "used": ...}}`.

A function that raises, times out or is missing never fails the request: a tool's error goes to the model, and a failed `@prepare`, `@context` or `@check` skips that Harness, which the response's `x-mlp-harness-warning` header says.

## Secrets

Harness Secrets are stored with the Harness, write-only, and reach its processes as environment variables:

```python
import os

API_KEY = os.environ["WEATHER_API_KEY"]
```

## Example: a support assistant

```python
import os

import httpx2 as httpx
from harness import Block, check, prepare, tool

POLICY = "Answer as the support assistant of Example Inc. Never promise refunds."


@prepare
def add_policy(request: dict) -> dict:
    """Puts the support policy first in every chat."""
    if "messages" not in request:
        return request
    return {**request, "messages": [{"role": "system", "content": POLICY}, *request["messages"]]}


@tool
def order_status(order_id: str) -> dict:
    """Looks up where an order is.

    Args:
        order_id: The order's ID, such as A-1042.
    """
    headers = {"authorization": f"Bearer {os.environ['SHOP_TOKEN']}"}
    response = httpx.get(f"https://shop.example.com/orders/{order_id}", headers=headers)
    response.raise_for_status()
    return response.json()


@check
def no_refund_promises(text: str) -> str | Block:
    """Blocks answers that promise a refund."""
    if "refund" in text.lower() and "guarantee" in text.lower():
        return Block("It promises a refund")
    return text
```
