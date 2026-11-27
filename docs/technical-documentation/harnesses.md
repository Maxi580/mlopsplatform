# Harnesses

[← Overview](index.md)

A **Harness** is one Python file that wraps a served model. Give an Endpoint one or more Harnesses, and every request to it runs through them, in order. Clients notice nothing: they still call a normal OpenAI-compatible URL.

## The three kinds of functions

| Decorator | Runs | Use it to |
|---|---|---|
| `@prepare` | before the model | change the request, e.g. add context or a system prompt |
| `@tool` | when the model calls it | give the model a tool, e.g. web search or an internal API |
| `@check` | on the answer | accept, edit, retry or block the answer |

```python
import os
import httpx2 as httpx
from harness import Retry, check, tool

@tool
def weather(city: str) -> str:
    """The current weather.

    Args:
        city: The city to look up.
    """
    return httpx.get(f"https://api.example.com/weather?q={city}",
                     headers={"key": os.environ["WEATHER_KEY"]}).text

@check
def no_empty_answer(text: str) -> str | Retry:
    return text if text.strip() else Retry("Answer the question.")
```

A tool needs a docstring that describes every parameter; that is what the model reads. A `@check` checks the whole answer, or window by window while it streams.

## How it runs

```
client ──► Endpoint Proxy ──► @prepare ──► model ⇄ @tool (in the Runner) ──► @check ──► client
```

- The **Endpoint Proxy** runs the tool loop: the model calls tools until it answers.
- The **Runner** executes your code isolated (gVisor), with internet. Secrets you save with a Harness reach it as environment variables and can't be read back.
- If your code fails, the request doesn't: a tool's error goes to the model, a failed `@prepare` or `@check` is skipped with a warning.
- Every request is traced, and each Harness page shows how its calls went.
- Limits per request (model calls, tool calls, tokens) keep a loop from running forever.

## Built-in Harnesses

| Harness | What it gives the model |
|---|---|
| **Subagents** | Starts helper conversations with a role (researcher, engineer, reviewer, planner, writer). |
| **Web search** | Searches the web. |
| **Fetch URL** | Reads a public web page. |
| **Python** | Runs Python in the Sandbox. |
| **JSON enforcer** | Makes the answer valid JSON for a schema. |

## Use one

In the Web UI, open **Harnesses → New**, write or upload the file and save; a file that doesn't load is refused with the Python error. Then add it in an Endpoint's Harness section. With the CLI:

```sh
mlp harnesses create weather --file weather.py --secret WEATHER_KEY=...
mlp endpoints start hf:Qwen/Qwen3-0.6B --name agent --harness weather --harness subagents
```

To have an LLM write a Harness for you, give it the guide: `mlp harnesses guide`, or **Copy guide** in the Web UI.
