from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from fastapi.responses import PlainTextResponse

from mlp_api.serving.documents.extracted_text import UnreadableDocument
from mlp_api.serving.documents.registry import (
    DocumentsTooLarge,
    delete_document,
    document_text,
    document_texts,
    list_documents,
    save_documents,
)
from mlp_core import api_paths, config

router = APIRouter()


# Any Endpoint state: Documents apply from its next request, and wait while it is stopped.
@router.get(api_paths.ENDPOINT_DOCUMENTS)
def documents(name: str, request: Request) -> list[dict]:
    try:
        return list_documents(request.app.state.engine, name)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None


# Sync, so reading a PDF's text runs in the thread pool, never in the event loop.
@router.post(api_paths.ENDPOINT_DOCUMENTS, status_code=201)
def upload(name: str, files: list[UploadFile], request: Request) -> list[dict]:
    """Each Document as stored, with its warnings; 413 over a limit, 422 for no text or PDF."""
    # One byte over the limit is enough to refuse a file.
    read = [(file.filename or "", file.file.read(config.DOCUMENT_MAX_BYTES + 1)) for file in files]
    try:
        return save_documents(request.app.state.engine, name, read)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except DocumentsTooLarge as error:
        raise HTTPException(413, str(error)) from None
    except UnreadableDocument as error:
        raise HTTPException(422, str(error)) from None


@router.get(api_paths.ENDPOINT_DOCUMENT)
def download(name: str, document: str, request: Request) -> PlainTextResponse:
    try:
        text = document_text(request.app.state.engine, name, document)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    disposition = f'attachment; filename="{document}.txt"'
    return PlainTextResponse(text, headers={"content-disposition": disposition})


@router.delete(api_paths.ENDPOINT_DOCUMENT, status_code=204)
def delete(name: str, document: str, request: Request) -> Response:
    try:
        delete_document(request.app.state.engine, name, document)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    return Response(status_code=204)


@router.get(api_paths.ENDPOINT_DOCUMENT_TEXTS)
def texts(name: str, request: Request) -> dict:
    return document_texts(request.app.state.engine, name)
