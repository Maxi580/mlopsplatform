import asyncio
import contextlib
import inspect
import io
import json
import os
import sys
import traceback
from typing import Any

import docstring_parser
from pydantic import Field, create_model

import harness

# How tracebacks name the Harness's code.
HARNESS_FILE = "<harness>"


def main() -> None:
    """Loads the Harness code sent first, describes its functions, then answers calls one by one."""
    # 1. Replies go out on a copy of stdout; what the code prints is captured per call instead.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w")
    os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())

    def reply(message: dict) -> None:
        replies.write(json.dumps(message, default=str) + "\n")
        replies.flush()

    # 2. The code, and what each decorated function is.
    namespace = {"__name__": "harness_code"}
    try:
        exec(compile(json.loads(sys.stdin.readline())["code"], HARNESS_FILE, "exec"), namespace)
        functions = {
            name: value
            for name, value in namespace.items()
            if callable(value) and getattr(value, "harness_role", None)
        }
        if not functions:
            raise ValueError("The file has no @prepare, @context, @tool or @check function")
        reply({"functions": [described(name, function) for name, function in functions.items()]})
    except Exception as error:
        reply({"error": python_error(error)})
        return

    # 3. Each call's result, or its error, with what it printed.
    for line in sys.stdin:
        request = json.loads(line)
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            try:
                function = functions[request["function"]]
                arguments = request["arguments"]
                # A tool takes the model's arguments by name, the other roles their one value.
                if function.harness_role == "tool":
                    value = function(**arguments)
                else:
                    value = function(*arguments.values())
                result = function_result(function, value)
                answer = {"result": result}
            except Exception as error:
                answer = {"error": python_error(error)}
        reply({**answer, "output": printed.getvalue()})


def described(name: str, function) -> dict:
    """The function's name, role and description; a tool's parameters as the model sees them."""
    role = function.harness_role
    docstring = docstring_parser.parse(function.__doc__ or "")
    description = {"name": name, "role": role, "description": (docstring.description or "").strip()}
    if role != "tool":
        return description

    # A tool's every parameter needs its line in the docstring, as the model reads only that.
    documented = {param.arg_name: param.description for param in docstring.params}
    parameters = inspect.signature(function).parameters
    missing = [parameter for parameter in parameters if not documented.get(parameter)]
    if missing:
        raise ValueError(f"@tool {name} documents no {', '.join(missing)} in its docstring Args")
    fields = {
        parameter.name: (
            Any if parameter.annotation is inspect.Parameter.empty else parameter.annotation,
            Field(
                ... if parameter.default is inspect.Parameter.empty else parameter.default,
                description=documented[parameter.name],
            ),
        )
        for parameter in parameters.values()
    }
    # Without pydantic's titles, which only repeat the names.
    schema = create_model(name, **fields).model_json_schema()
    schema.pop("title", None)
    for parameter in schema["properties"].values():
        parameter.pop("title", None)
    return {**description, "parameters": schema}


def function_result(function, value):
    """What a call returned, awaited, and for a check as `text`, `retry` or `block`."""
    if inspect.isawaitable(value):
        value = asyncio.run(value)
    if function.harness_role == "prepare" and not isinstance(value, dict):
        raise TypeError(f"@prepare returned {type(value).__name__}, not the request dict")
    if function.harness_role == "context" and not isinstance(value, list):
        raise TypeError(f"@context returned {type(value).__name__}, not the list of messages")
    if function.harness_role != "check":
        return value
    if isinstance(value, harness.Retry):
        return {"retry": value.error}
    if isinstance(value, harness.Block):
        return {"block": value.reason}
    if not isinstance(value, str):
        raise TypeError(f"@check returned {type(value).__name__}, not str, Retry or Block")
    return {"text": value}


def python_error(error: Exception) -> str:
    """The exception with the lines of the Harness's code it passed through."""
    frames = [f for f in traceback.extract_tb(error.__traceback__) if f.filename == HARNESS_FILE]
    lines = traceback.format_list(frames) + traceback.format_exception_only(error)
    return "".join(lines).strip()


if __name__ == "__main__":
    main()
