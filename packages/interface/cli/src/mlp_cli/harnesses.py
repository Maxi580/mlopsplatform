from pathlib import Path
from typing import Annotated

import typer

from mlp_cli.api import api_client, exit_on_error
from mlp_core import api_paths, config

app = typer.Typer()

FileOption = Annotated[Path | None, typer.Option("--file", "-f", help="The Harness's Python file")]
DescriptionOption = Annotated[str | None, typer.Option(help="One line saying what it does")]
CheckModeOption = Annotated[
    str | None,
    typer.Option(help=f"How its checks see the answer: {', '.join(config.HARNESS_CHECK_MODES)}"),
]
MaxRetriesOption = Annotated[int | None, typer.Option(help="`whole` checks: answers again at most")]
WindowSizeOption = Annotated[
    int | None, typer.Option(help="`stream` checks: characters per window")
]
SecretOption = Annotated[
    list[str] | None,
    typer.Option("--secret", "-s", help="A Harness Secret as KEY=value; KEY= removes it"),
]


@app.callback(invoke_without_command=True)
def harnesses(context: typer.Context) -> None:
    """List Harnesses with their roles, tools and Endpoints; create, update, delete, restore."""
    if context.invoked_subcommand:
        return
    with api_client() as client:
        listing = exit_on_error(client.get(api_paths.HARNESSES)).json()
    for found in listing:
        roles = sorted({function["role"] for function in found["functions"]})
        tools = [f["name"] for f in found["functions"] if f["role"] == "tool"]
        typer.echo(f"{found['name']}  [{', '.join(roles)}]  {found['description']}")
        if tools:
            typer.echo(f"  tools: {', '.join(tools)}")
        if found["endpoints"]:
            typer.echo(f"  used by: {', '.join(found['endpoints'])}")


@app.command()
def show(name: str) -> None:
    """Print the Harness's settings, what the model sees of its tools, and its code."""
    with api_client() as client:
        found = exit_on_error(client.get(api_paths.HARNESS.format(name=name))).json()
    typer.echo(f"{found['name']}: {found['description']}")
    typer.echo(
        f"check mode {found['check_mode']}, max retries {found['max_retries']}, "
        f"window size {found['window_size']}, secrets: {', '.join(found['secret_names']) or 'none'}"
    )
    for function in found["functions"]:
        typer.echo(f"@{function['role']} {function['name']}: {function['description']}")
    typer.echo(f"\n{found['code']}")


@app.command()
def create(
    name: str,
    file: FileOption = None,
    description: DescriptionOption = None,
    check_mode: CheckModeOption = None,
    max_retries: MaxRetriesOption = None,
    window_size: WindowSizeOption = None,
    secret: SecretOption = None,
) -> None:
    """Create a Harness from a Python file; refused with the Python error if it doesn't load."""
    if file is None:
        raise typer.BadParameter("name the Harness's Python file", param_hint="--file")
    settings = harness_settings(file, description, check_mode, max_retries, window_size, secret)
    with api_client() as client:
        exit_on_error(client.post(api_paths.HARNESSES, json={"name": name, **settings}))
    typer.echo(f"Created Harness {name}")


@app.command()
def update(
    name: str,
    file: FileOption = None,
    description: DescriptionOption = None,
    check_mode: CheckModeOption = None,
    max_retries: MaxRetriesOption = None,
    window_size: WindowSizeOption = None,
    secret: SecretOption = None,
) -> None:
    """Change the Harness; Endpoints use it from their next request."""
    settings = harness_settings(file, description, check_mode, max_retries, window_size, secret)
    with api_client() as client:
        exit_on_error(client.put(api_paths.HARNESS.format(name=name), json=settings))
    typer.echo(f"Updated Harness {name}")


def harness_settings(file, description, check_mode, max_retries, window_size, secret) -> dict:
    """The settings given, the file's code, and each secret, None removing it."""
    settings = {
        "code": file.read_text() if file else None,
        "description": description,
        "check_mode": check_mode,
        "max_retries": max_retries,
        "window_size": window_size,
    }
    secrets = {}
    for pair in secret or []:
        key, separator, value = pair.partition("=")
        if not separator:
            raise typer.BadParameter(f"{pair} is not KEY=value", param_hint="--secret")
        secrets[key] = value or None
    return {key: value for key, value in settings.items() if value is not None} | {
        "secrets": secrets
    }


@app.command()
def delete(name: str) -> None:
    """Delete the Harness, unless an Endpoint still uses it."""
    with api_client() as client:
        exit_on_error(client.delete(api_paths.HARNESS.format(name=name)))
    typer.echo(f"Deleted Harness {name}")


@app.command()
def restore(name: str) -> None:
    """Reset a built-in Harness to the code and settings it shipped with."""
    with api_client() as client:
        exit_on_error(client.post(api_paths.RESTORE_HARNESS.format(name=name)))
    typer.echo(f"Restored Harness {name}")


@app.command()
def guide() -> None:
    """Print the guide for an LLM writing a Harness."""
    with api_client() as client:
        typer.echo(exit_on_error(client.get(api_paths.HARNESS_GUIDE)).text)
