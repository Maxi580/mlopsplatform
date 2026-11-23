from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse

from mlp_api.harnesses.calls import (
    HarnessCall,
    failed_harness_calls,
    harness_overview,
    record_harness_calls,
)
from mlp_api.harnesses.registry import (
    HarnessCreate,
    HarnessSettings,
    create_harness,
    delete_harness,
    find_harness,
    harness_summary,
    list_harnesses,
    restore_harness,
    update_harness,
)
from mlp_api.harnesses.runner import HarnessCodeError
from mlp_core import api_paths, config

router = APIRouter()


@router.get(api_paths.HARNESSES)
def harnesses(request: Request) -> list[dict]:
    engine = request.app.state.engine
    return [
        {**found, "overview": harness_overview(engine, found["name"])}
        for found in list_harnesses(engine)
    ]


# Markdown for an LLM writing a Harness, and the file a new one starts from.
@router.get(api_paths.HARNESS_GUIDE)
def guide() -> PlainTextResponse:
    text = (config.HARNESSES_DIRECTORY / config.HARNESS_GUIDE).read_text()
    return PlainTextResponse(text, media_type="text/markdown")


@router.get(api_paths.HARNESS_TEMPLATE)
def template() -> PlainTextResponse:
    return PlainTextResponse((config.HARNESSES_DIRECTORY / config.HARNESS_TEMPLATE).read_text())


@router.get(api_paths.HARNESS)
def harness(name: str, request: Request) -> dict:
    found = find_harness(request.app.state.engine, name)
    if found is None:
        raise HTTPException(404, f"No Harness {name}")
    return harness_summary(request.app.state.engine, found)


@router.post(api_paths.HARNESSES, status_code=201)
def create(created: HarnessCreate, request: Request) -> dict:
    return saved(lambda: create_harness(request.app.state, created))


@router.put(api_paths.HARNESS)
def update(name: str, changed: HarnessSettings, request: Request) -> dict:
    return saved(lambda: update_harness(request.app.state, name, changed))


@router.post(api_paths.RESTORE_HARNESS)
def restore(name: str, request: Request) -> dict:
    return saved(lambda: restore_harness(request.app.state, name))


def saved(save) -> dict:
    """The saved Harness; 422 with the Python error of code the Runner refused."""
    try:
        return save()
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    except HarnessCodeError as error:
        raise HTTPException(422, str(error)) from None
    except RuntimeError as error:
        raise HTTPException(502, str(error)) from None


@router.delete(api_paths.HARNESS, status_code=204)
def delete(name: str, request: Request) -> Response:
    try:
        delete_harness(request.app.state, name)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    return Response(status_code=204)


@router.get(api_paths.HARNESS_OVERVIEW)
def overview(name: str, request: Request) -> dict:
    return harness_overview(request.app.state.engine, name)


@router.get(api_paths.HARNESS_FAILED_CALLS)
def failed_calls(name: str, request: Request) -> list[dict]:
    return failed_harness_calls(request.app.state.engine, name)


@router.post(api_paths.HARNESS_CALLS, status_code=204)
def harness_calls(calls: list[HarnessCall], request: Request) -> Response:
    record_harness_calls(request.app.state.engine, calls)
    return Response(status_code=204)
