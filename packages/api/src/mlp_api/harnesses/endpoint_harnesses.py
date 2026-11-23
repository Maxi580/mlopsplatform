import base64
import json
from collections.abc import Callable

from sqlalchemy import Engine, select

from mlp_api.harnesses.table import harness
from mlp_core.endpoint_spec import HarnessOptions


def refuse_unrunnable_harnesses(
    engine: Engine, options: HarnessOptions, tool_parser: Callable[[], str | None]
) -> None:
    """ValueError if a Harness is missing, offers tools the model can't call, or a tool twice."""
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

    # 3. The model calls a tool by its name alone.
    offered_by = {}
    for name, tools in offering.items():
        for tool in tools:
            if tool in offered_by:
                raise ValueError(f"Harness {offered_by[tool]} and {name} both offer a tool {tool}")
            offered_by[tool] = name


def proxy_harnesses_header(engine: Engine, endpoint_name: str, spec: dict) -> str:
    """What the Endpoint Proxy runs around the Endpoint's model, as base64 JSON."""
    options = HarnessOptions.model_validate(
        {key: spec[key] for key in HarnessOptions.model_fields if key in spec}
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
        "endpoint": endpoint_name,
        "system_prompt": options.system_prompt,
        "harnesses": harnesses,
        "limits": options.harness_limits.model_dump(),
    }
    return base64.b64encode(json.dumps(payload).encode()).decode()


def selected_harnesses(engine: Engine, names: list[str]) -> dict:
    with engine.connect() as connection:
        rows = connection.execute(select(harness).where(harness.c.name.in_(names))).all()
    return {row.name: row for row in rows}
