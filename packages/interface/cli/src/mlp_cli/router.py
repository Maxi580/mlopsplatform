from pathlib import Path
from typing import Annotated

import typer

from mlp_cli.api import api_client, exit_on_error
from mlp_core import api_paths, config

app = typer.Typer(no_args_is_help=True)


@app.callback()
def router() -> None:
    """Switch the Router on or off, the one URL that sends each chat to the best fitting
    Endpoint; choose its Decision Model and prompt, or show its key."""


@app.command()
def on() -> None:
    """Switch the Router on; a hosted Decision Model starts."""
    echo_router(save_settings(enabled=True))


@app.command()
def off() -> None:
    """Switch the Router off; a hosted Decision Model is removed."""
    echo_router(save_settings(enabled=False))


@app.command()
def show() -> None:
    """Print the Router's settings, URL and Decision Model."""
    with api_client() as client:
        echo_router(exit_on_error(client.get(api_paths.ROUTER)).json())


@app.command()
def key(
    refresh: Annotated[bool, typer.Option(help="Replace it; the old one stops working")] = False,
) -> None:
    """Print the Router Key, the bearer token the Router's URL takes."""
    with api_client() as client:
        if refresh:
            found = exit_on_error(client.post(api_paths.REFRESH_ROUTER_KEY)).json()
        else:
            found = exit_on_error(client.get(api_paths.ROUTER)).json()
    typer.echo(found["key"])


@app.command("decision-model")
def decision_model(
    endpoint: Annotated[str | None, typer.Option(help="A running Endpoint to use")] = None,
    host: Annotated[
        str | None, typer.Option(help="hf:org/name[@revision] for the platform to host")
    ] = None,
    gpu_share: Annotated[
        float | None,
        typer.Option(help=f"A hosted one's GPU Share. {config.GPU_SHARE_LEFT_OUT_HINT}"),
    ] = None,
) -> None:
    """Choose the model that rates which Endpoints fit a request: a running Endpoint, or a Base
    Model the platform hosts."""
    if (endpoint is None) == (host is None):
        raise typer.BadParameter("Give either --endpoint or --host")
    chosen = {"endpoint": endpoint} if endpoint else {"host": host}
    if gpu_share is not None:
        chosen["gpu_memory_utilization"] = gpu_share
    echo_router(save_settings(decision_model=chosen))


@app.command()
def prompt(file: Path) -> None:
    """Set the editable part of the Decision Model's prompt from a file; the fixed part stays."""
    echo_router(save_settings(prompt=file.read_text(encoding="utf-8").strip()))


def save_settings(**changes) -> dict:
    """The Router after saving its settings with the changes; what isn't changed stays."""
    with api_client() as client:
        found = exit_on_error(client.get(api_paths.ROUTER)).json()
        settings = {key: found[key] for key in ("enabled", "decision_model", "prompt")}
        response = client.put(api_paths.ROUTER, json={**settings, **changes}, timeout=None)
        return exit_on_error(response).json()


def echo_router(found: dict) -> None:
    typer.echo(f"Router: {'on' if found['enabled'] else 'off'}")
    typer.echo(f"URL: {found['url']}")
    chosen = found["decision_model"]
    if chosen.get("endpoint"):
        typer.echo(f"Decision Model: Endpoint {chosen['endpoint']}")
    else:
        hosted = f"{found['model']} ({found['status']})" if found["model"] else chosen["host"]
        typer.echo(f"Decision Model: hosted {hosted}")
    typer.echo(f"Prompt: {found['prompt']}")
