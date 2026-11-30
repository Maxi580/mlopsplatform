import json
from functools import cache

import mcp_types as types
from mcp.server import Server
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from mlp_core import config
from mlp_core.settings import Settings
from mlp_runner.harness_processes import HarnessCodeError, HarnessProcesses

# Harness name -> its processes; the API loads every Harness here, again after a restart.
harnesses: dict[str, HarnessProcesses] = {}
# What the Endpoint Proxy sends a `prepare`, `context` or `check` function, by its role.
ROLE_INPUT_SCHEMAS = {
    "prepare": {"type": "object", "properties": {"request": {"type": "object"}}},
    "context": {
        "type": "object",
        "properties": {"messages": {"type": "array", "items": {"type": "object"}}},
    },
    "check": {"type": "object", "properties": {"text": {"type": "string"}}},
}


@cache
def settings() -> Settings:
    return Settings()


async def list_tools(context, params) -> types.ListToolsResult:
    """Every loaded Harness's functions as `<harness>.<function>`, with their role in `_meta`."""
    tools = [
        types.Tool(
            name=f"{name}.{function['name']}",
            description=function["description"],
            input_schema=function.get("parameters") or ROLE_INPUT_SCHEMAS[function["role"]],
            _meta={"role": function["role"]},
        )
        for name, processes in harnesses.items()
        for function in processes.functions
    ]
    return types.ListToolsResult(tools=tools)


async def call_tool(context, params) -> types.CallToolResult:
    """The function's `result` or `error`, its `output` and `duration_ms`, never an MCP error."""
    name, _, function = params.name.partition(".")
    processes = harnesses.get(name)
    if processes is None:
        answer = {"error": f"No Harness {name} is loaded", "output": "", "duration_ms": 0}
    else:
        answer = await processes.call(function, params.arguments or {})
    text = types.TextContent(type="text", text=json.dumps(answer, default=str))
    return types.CallToolResult(content=[text], structured_content=answer)


async def loaded_harnesses(request: Request) -> Response:
    """Each loaded Harness's version, which the API compares with its own."""
    return JSONResponse({name: processes.version for name, processes in harnesses.items()})


async def load_harness(request: Request) -> Response:
    """The Harness's functions once loaded; 422 with the Python error, keeping the old one."""
    name, body = request.path_params["name"], await request.json()
    processes = HarnessProcesses(body["code"], body["secrets"], body["version"], settings())
    try:
        functions = await processes.start()
    except HarnessCodeError as error:
        processes.stop()
        return JSONResponse({"detail": str(error)}, status_code=422)
    if name in harnesses:
        harnesses[name].stop()
    harnesses[name] = processes
    return JSONResponse({"functions": functions})


async def stop_harness(request: Request) -> Response:
    processes = harnesses.pop(request.path_params["name"], None)
    if processes:
        processes.stop()
    return Response(status_code=204)


server = Server("runner", on_list_tools=list_tools, on_call_tool=call_tool)
harness_routes = [
    Route(config.RUNNER_HARNESSES_PATH, loaded_harnesses, methods=["GET"]),
    Route(f"{config.RUNNER_HARNESSES_PATH}/{{name}}", load_harness, methods=["PUT"]),
    Route(f"{config.RUNNER_HARNESSES_PATH}/{{name}}", stop_harness, methods=["DELETE"]),
]
# Stateless, as each request of the Endpoint Proxy connects anew; only it and the API reach here.
app = server.streamable_http_app(
    streamable_http_path=config.RUNNER_MCP_PATH,
    stateless_http=True,
    json_response=True,
    host="0.0.0.0",
    custom_starlette_routes=harness_routes,
)
