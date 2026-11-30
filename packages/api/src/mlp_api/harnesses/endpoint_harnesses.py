import base64
import json
from collections.abc import Callable

from sqlalchemy import Engine, select

from mlp_api.harnesses.table import harness
from mlp_core import config
from mlp_core.endpoint_spec import HarnessOptions


def refuse_unrunnable_harnesses(
    engine: Engine, options: HarnessOptions, tool_parser: Callable[[], str | None]
) -> None:
    """ValueError if a Harness is missing, offers tools the model can't call, a tool twice or
    under a file tool's name."""
    # 1. Every Harness exists.
    rows = selected_harnesses(engine, options.harnesses)
    missing = [name for name in options.harnesses if name not in rows]
    if missing:
        raise ValueError(f"No Harness {', '.join(missing)}")

    # 2. Tools need a tool parser, which vLLM reads the model's tool calls with.
    offering = {
        name: [f["name"] for f in rows[name].functions or [] if f["role"] == "tool"]
        for name in options.harnesses
    }
    with_tools = [name for name, tools in offering.items() if tools]
    if with_tools and not tool_parser():
        raise ValueError(
            f"Harness {', '.join(with_tools)} offers tools, but vLLM knows no tool parser for "
            "this model; set Tool parser in the serving options"
        )

    # 3. The model calls a tool by its name alone, and the proxy's file tools have theirs.
    offered_by = {}
    for name, tools in offering.items():
        for tool in tools:
            if tool in config.DOCUMENT_TOOLS:
                raise ValueError(
                    f"Harness {name} offers a tool {tool}, but {tool} is the name of a file tool "
                    "for Documents; rename it"
                )
            if tool in offered_by:
                raise ValueError(f"Harness {offered_by[tool]} and {name} both offer a tool {tool}")
            offered_by[tool] = name


def proxy_harnesses_header(engine: Engine, row) -> str:
    """What the Endpoint Proxy runs around the Endpoint's model, and which version of its
    Documents it gives it, as base64 JSON."""
    options = HarnessOptions.model_validate(
        {key: row.spec[key] for key in HarnessOptions.model_fields if key in row.spec}
    )
    rows = selected_harnesses(engine, options.harnesses)
    harnesses = [
        {
            "name": name,
            "check_mode": rows[name].check_mode,
            "max_retries": rows[name].max_retries,
            "window_size": rows[name].window_size,
            "functions": [
                {"name": f["name"], "role": f["role"]} for f in rows[name].functions or []
            ],
        }
        for name in options.harnesses
        if name in rows
    ]
    payload = {
        "endpoint": row.name,
        "system_prompt": options.system_prompt,
        "harnesses": harnesses,
        "limits": options.harness_limits.model_dump(),
        "tool_parser": row.tool_parser,
        "documents_version": row.documents_version,
    }
    return base64.b64encode(json.dumps(payload).encode()).decode()


def selected_harnesses(engine: Engine, names: list[str]) -> dict:
    with engine.connect() as connection:
        rows = connection.execute(select(harness).where(harness.c.name.in_(names))).all()
    return {row.name: row for row in rows}
