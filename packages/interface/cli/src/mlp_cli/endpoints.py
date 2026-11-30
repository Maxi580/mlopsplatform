from pathlib import Path
from typing import Annotated
from urllib.parse import quote

import typer
import yaml

from mlp_cli.api import api_client, exit_on_error
from mlp_cli.pipelines import format_bytes
from mlp_core import api_paths, config

app = typer.Typer()

HarnessOption = Annotated[
    list[str] | None, typer.Option("--harness", help="A Harness to run around the model, in order")
]
SystemPromptOption = Annotated[str | None, typer.Option(help="Put before every chat's messages")]


@app.callback(invoke_without_command=True)
def endpoints(context: typer.Context) -> None:
    """List Endpoints with model, status and URL; start, stop, restart, delete them, set their
    Harnesses and Documents or show keys."""
    if context.invoked_subcommand:
        return
    # 1. Every Endpoint, stopped ones included, from the API.
    with api_client() as client:
        listing = exit_on_error(client.get(api_paths.ENDPOINTS)).json()
    if not listing:
        typer.echo("No Endpoints yet; start one with `mlp endpoints start`")
        return

    # 2. One row per Endpoint, under a header, in aligned columns.
    rows = [(e["name"], e["model"], e["status"], e["url"]) for e in listing]
    header = ("Endpoint", "Model", "Status", "URL")
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(3)]
    for *aligned, endpoint_url in [header, *rows]:
        columns = [value.ljust(width) for value, width in zip(aligned, widths, strict=True)]
        typer.echo("  ".join([*columns, endpoint_url]))

    # 3. Why any of them failed.
    for e in listing:
        if e.get("failure"):
            typer.echo(f"{e['name']} failed: {e['failure']}")


@app.command()
def start(
    model: Annotated[str, typer.Argument(help="hf:org/name[@revision] or model:name[@version]")],
    name: Annotated[str, typer.Option(help="Names the Endpoint and its URL")],
    option: Annotated[
        list[str] | None,
        typer.Option(
            "--option",
            "-o",
            help="A serving option as key=value, e.g. max_model_len=8192. "
            f"gpu_memory_utilization: {config.VLLM_GPU_SHARE_HINT}",
        ),
    ] = None,
    harness: HarnessOption = None,
    system_prompt: SystemPromptOption = None,
) -> None:
    """Start an Endpoint serving the model; it shows `waiting for GPU` while none is free."""
    # 1. The serving options, their values read as YAML so numbers and booleans keep their type.
    options = {}
    for pair in option or []:
        key, separator, value = pair.partition("=")
        if not separator:
            raise typer.BadParameter(f"{pair} is not key=value", param_hint="--option")
        options[key] = yaml.safe_load(value)
    if harness:
        options["harnesses"] = harness
    if system_prompt is not None:
        options["system_prompt"] = system_prompt

    # 2. The Endpoint, from the API.
    with api_client() as client:
        response = client.post(api_paths.ENDPOINTS, json={"name": name, "model": model, **options})
    started = exit_on_error(response).json()
    typer.echo(f"Started Endpoint {started['name']} ({started['status']})")
    typer.echo(f"OpenAI base URL: {started['url']}")


@app.command()
def stop(name: str) -> None:
    """Stop the Endpoint and free its GPUs."""
    with api_client() as client:
        exit_on_error(client.post(api_paths.STOP_ENDPOINT.format(name=name)))
    typer.echo(f"Stopped {name}")


@app.command()
def restart(
    name: str,
    gpu_memory_utilization: Annotated[
        float | None,
        typer.Option(help=f"{config.VLLM_GPU_SHARE_HINT} {config.GPU_SHARE_LEFT_OUT_HINT}"),
    ] = None,
) -> None:
    """Restart the stopped or failed Endpoint at the same URL and Endpoint Key."""
    entered = gpu_memory_utilization is not None
    new = {"gpu_memory_utilization": gpu_memory_utilization} if entered else None
    with api_client() as client:
        response = client.post(api_paths.RESTART_ENDPOINT.format(name=name), json=new)
    restarted = exit_on_error(response).json()
    typer.echo(f"Restarted Endpoint {restarted['name']} ({restarted['status']})")
    typer.echo(f"OpenAI base URL: {restarted['url']}")


@app.command()
def delete(name: str) -> None:
    """Delete the stopped Endpoint from the list."""
    with api_client() as client:
        exit_on_error(client.delete(api_paths.ENDPOINT.format(name=name)))
    typer.echo(f"Deleted {name}")


@app.command()
def key(name: str) -> None:
    """Print the Endpoint's Endpoint Key, the bearer token its URL takes."""
    typer.echo(named_endpoint(name)["key"])


@app.command("harnesses")
def set_harnesses(
    name: str,
    harness: Annotated[list[str] | None, typer.Argument(help="The Harnesses, in order")] = None,
    system_prompt: SystemPromptOption = None,
) -> None:
    """Set the Harnesses the Endpoint runs, live from its next request; none removes them all."""
    # 1. What it runs now, so what isn't named stays.
    with api_client() as client:
        listing = exit_on_error(client.get(api_paths.ENDPOINTS)).json()
        named = [e for e in listing if e["name"] == name]
        if not named:
            typer.echo(f"No Endpoint {name}", err=True)
            raise typer.Exit(1)
        spec = named[0]["spec"]

        # 2. The Harnesses named, with the system prompt given or kept.
        options = {
            "system_prompt": spec.get("system_prompt", "")
            if system_prompt is None
            else system_prompt,
            "harnesses": harness or [],
            "harness_limits": spec.get("harness_limits", {}),
        }
        exit_on_error(client.put(api_paths.ENDPOINT_HARNESSES.format(name=name), json=options))
    typer.echo(f"Endpoint {name} runs {', '.join(harness or []) or 'no Harnesses'}")


@app.command("refresh-key")
def refresh_key(name: str) -> None:
    """Replace the Endpoint's Endpoint Key; the old one stops working at once."""
    with api_client() as client:
        path = api_paths.REFRESH_ENDPOINT_KEY.format(name=name)
        refreshed = exit_on_error(client.post(path)).json()
    typer.echo(f"New Endpoint Key of {name}: {refreshed['key']}")


@app.command()
def documents(
    name: str,
    add: Annotated[
        list[Path] | None, typer.Option(help="A text file or PDF to upload; the same name replaces")
    ] = None,
    delete: Annotated[list[str] | None, typer.Option(help="A Document to delete")] = None,
    download: Annotated[
        list[str] | None, typer.Option(help="A Document whose text to save as <name>.txt")
    ] = None,
) -> None:
    """List the Endpoint's Documents, the files its model gets on every request; delete, upload
    or download some first. Changes apply from its next request."""
    listed = api_paths.ENDPOINT_DOCUMENTS.format(name=name)
    with api_client() as client:
        # 1. The deletes, then the uploads, with what each upload warns about.
        for document in delete or []:
            path = api_paths.ENDPOINT_DOCUMENT.format(name=name, document=quote(document))
            exit_on_error(client.delete(path))
            typer.echo(f"Deleted {document}")
        if add:
            files = [("files", (file.name, file.read_bytes())) for file in add]
            for uploaded in exit_on_error(client.post(listed, files=files, timeout=None)).json():
                warnings = "; ".join(uploaded["warnings"])
                typer.echo(f"Uploaded {uploaded['name']}" + (f": {warnings}" if warnings else ""))

        # 2. The downloads, each into the current directory.
        for document in download or []:
            path = api_paths.ENDPOINT_DOCUMENT.format(name=name, document=quote(document))
            text = exit_on_error(client.get(path)).text
            Path(f"{document}.txt").write_text(text, encoding="utf-8")
            typer.echo(f"Saved {document}.txt")

        # 3. Every Document, in aligned columns.
        found = exit_on_error(client.get(listed)).json()
    if not found:
        typer.echo(f"Endpoint {name} has no Documents yet; add some with --add")
        return
    header = ("Document", "Type", "Pages", "Size", "Characters", "Uploaded")
    rows = [
        (
            d["name"],
            d["type"],
            str(d["pages"] or "-"),
            format_bytes(d["size"]),
            str(d["characters"]),
            d["uploaded_at"],
        )
        for d in found
    ]
    widths = [max(len(row[column]) for row in [header, *rows]) for column in range(len(header))]
    for row in [header, *rows]:
        typer.echo("  ".join(value.ljust(width) for value, width in zip(row, widths, strict=True)))


@app.command()
def profile(
    name: str,
    tag: Annotated[
        list[str] | None, typer.Option(help="A tag to add, e.g. what it was trained on")
    ] = None,
    note: Annotated[
        list[str] | None,
        typer.Option(help="A note as Label=text; the same label replaces the note"),
    ] = None,
    remove_tag: Annotated[list[str] | None, typer.Option(help="A tag to remove")] = None,
    remove_note: Annotated[
        list[str] | None, typer.Option(help="The label of a note to remove")
    ] = None,
) -> None:
    """Change the Endpoint's Profile, the tags and notes the Router chooses by, live from its next
    request; then print it."""
    # 1. What it has now, so what isn't named stays.
    found = named_endpoint(name)
    tags = [t for t in found["profile"]["tags"] if t not in (remove_tag or [])]
    notes = {n["label"]: n["text"] for n in found["profile"]["notes"]}
    for label in remove_note or []:
        notes.pop(label, None)

    # 2. The tags and notes named, added.
    tags += [t for t in dict.fromkeys(tag or []) if t not in tags]
    for pair in note or []:
        label, separator, text = pair.partition("=")
        if not separator or not label:
            raise typer.BadParameter(f"{pair} is not Label=text", param_hint="--note")
        notes[label] = text
    if tag or note or remove_tag or remove_note:
        changed = {"tags": tags, "notes": [{"label": k, "text": v} for k, v in notes.items()]}
        with api_client() as client:
            path = api_paths.ENDPOINT_PROFILE.format(name=name)
            found = exit_on_error(client.put(path, json=changed)).json()
    echo_profile(found)


@app.command()
def show(name: str) -> None:
    """Print the Endpoint's model, status, URL, Profile and what the API derived about it."""
    found = named_endpoint(name)
    typer.echo(f"Endpoint: {found['name']}")
    typer.echo(f"Model: {found['model']}")
    typer.echo(f"Status: {found['status']}")
    typer.echo(f"URL: {found['url']}")
    echo_profile(found)
    derived = found["derived"]
    count = derived["parameter_count"]
    typer.echo(f"Parameters: {f'{count / 1e9:.1f}B' if count else 'unknown'}")
    typer.echo(f"Calls tools: {'yes' if derived['tools'] else 'no'}")
    typer.echo(f"Max model length: {derived['max_model_len'] or 'unknown'}")


def named_endpoint(name: str) -> dict:
    """The newest Endpoint with the name, from the API; exits if there is none."""
    with api_client() as client:
        listing = exit_on_error(client.get(api_paths.ENDPOINTS)).json()
    # Newest first, so the first is the one older databases restart.
    named = [e for e in listing if e["name"] == name]
    if not named:
        typer.echo(f"No Endpoint {name}", err=True)
        raise typer.Exit(1)
    return named[0]


def echo_profile(found: dict) -> None:
    typer.echo(f"Tags: {', '.join(found['profile']['tags']) or '-'}")
    for note in found["profile"]["notes"]:
        typer.echo(f"{note['label']}: {note['text']}")
