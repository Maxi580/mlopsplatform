import threading
import uuid
from datetime import UTC, datetime

from sqlalchemy import Connection, Engine, delete, func, insert, select, update

from mlp_api.documents.extracted_text import UnreadableDocument, extracted_text
from mlp_api.documents.table import document
from mlp_api.endpoints.table import endpoint
from mlp_core import config

# Uploads and deletes one at a time, so the limit per Endpoint and its version stay true.
documents_lock = threading.Lock()


class DocumentsTooLarge(Exception):
    """A file, or an Endpoint's Documents with it, is over its limit."""


def save_documents(engine: Engine, endpoint_name: str, files: list[tuple[str, bytes]]) -> list:
    """Each Document as stored, with its upload warnings; a file of the same name is replaced."""
    with documents_lock:
        # 1. The Endpoint, and each file within its limit and readable as text.
        refuse_unknown_endpoint(engine, endpoint_name)
        extracted = []
        for name, content in files:
            if len(content) > config.DOCUMENT_MAX_BYTES:
                raise DocumentsTooLarge(f"{name} is over {mebibytes(config.DOCUMENT_MAX_BYTES)}")
            if not name or "/" in name or "\\" in name:
                raise UnreadableDocument(f"{name!r} is no file name")
            extracted.append((name, content, extracted_text(name, content)))

        # 2. The Endpoint's Documents within their limit, counting those replaced only once.
        names = {name for name, _, _ in extracted}
        with engine.connect() as connection:
            kept = connection.execute(
                select(func.coalesce(func.sum(document.c.size), 0)).where(
                    document.c.endpoint == endpoint_name, document.c.name.not_in(names)
                )
            ).scalar_one()
        if kept + sum(len(content) for _, content, _ in extracted) > (
            config.DOCUMENTS_MAX_BYTES_PER_ENDPOINT
        ):
            limit = mebibytes(config.DOCUMENTS_MAX_BYTES_PER_ENDPOINT)
            raise DocumentsTooLarge(f"An Endpoint's Documents may take {limit} in all")

        # 3. The rows, and a new version, so the Endpoint Proxy reads them again.
        now = datetime.now(UTC)
        with engine.begin() as connection:
            connection.execute(
                delete(document).where(of(endpoint_name), document.c.name.in_(names))
            )
            for name, content, text in extracted:
                connection.execute(
                    insert(document).values(
                        endpoint=endpoint_name,
                        name=name,
                        text=text.text,
                        type=text.type,
                        size=len(content),
                        pages=text.pages,
                        characters=len(text.text),
                        uploaded_by=config.OWNER,
                        uploaded_at=now,
                    )
                )
            set_documents_version(connection, endpoint_name)
    saved = {found["name"]: found for found in list_documents(engine, endpoint_name)}
    return [{**saved[name], "warnings": text.warnings} for name, _, text in extracted]


def delete_document(engine: Engine, endpoint_name: str, name: str) -> None:
    """Deletes the Document; LookupError if the Endpoint has none of the name."""
    with documents_lock, engine.begin() as connection:
        deleted = connection.execute(
            delete(document).where(of(endpoint_name), document.c.name == name)
        ).rowcount
        if not deleted:
            raise LookupError(f"Endpoint {endpoint_name} has no Document {name}")
        set_documents_version(connection, endpoint_name)


def delete_endpoint_documents(connection: Connection, endpoint_name: str) -> None:
    connection.execute(delete(document).where(of(endpoint_name)))


def list_documents(engine: Engine, endpoint_name: str) -> list[dict]:
    """The Endpoint's Documents without their text, by name; LookupError for no Endpoint."""
    refuse_unknown_endpoint(engine, endpoint_name)
    columns = [c for c in document.columns if c.name not in ("id", "endpoint", "text")]
    query = select(*columns).where(of(endpoint_name)).order_by(document.c.name)
    with engine.connect() as connection:
        rows = connection.execute(query).all()
    return [{**row._asdict(), "uploaded_at": row.uploaded_at.isoformat()} for row in rows]


def document_text(engine: Engine, endpoint_name: str, name: str) -> str:
    """The Document's stored text; LookupError if there is none."""
    query = select(document.c.text).where(of(endpoint_name), document.c.name == name)
    with engine.connect() as connection:
        text = connection.execute(query).scalar()
    if text is None:
        raise LookupError(f"Endpoint {endpoint_name} has no Document {name}")
    return text


def document_texts(engine: Engine, endpoint_name: str) -> dict:
    """Every Document's name, pages, size and text, and the version they are, for the proxy."""
    with engine.connect() as connection:
        version = connection.execute(
            select(endpoint.c.documents_version).where(endpoint.c.name == endpoint_name)
        ).scalar()
        columns = (document.c.name, document.c.pages, document.c.size, document.c.text)
        rows = connection.execute(
            select(*columns).where(of(endpoint_name)).order_by(document.c.name)
        ).all()
    return {"version": version, "documents": [row._asdict() for row in rows]}


def set_documents_version(connection: Connection, endpoint_name: str) -> None:
    """A new version for the Endpoint's Documents; None once it has none."""
    left = connection.execute(select(document.c.id).where(of(endpoint_name)).limit(1)).first()
    version = uuid.uuid4().hex if left else None
    statement = update(endpoint).where(endpoint.c.name == endpoint_name)
    connection.execute(statement.values(documents_version=version))


def refuse_unknown_endpoint(engine: Engine, endpoint_name: str) -> None:
    with engine.connect() as connection:
        query = select(endpoint.c.id).where(endpoint.c.name == endpoint_name).limit(1)
        if connection.execute(query).first() is None:
            raise LookupError(f"No Endpoint {endpoint_name}")


def of(endpoint_name: str):
    return document.c.endpoint == endpoint_name


def mebibytes(size: int) -> str:
    return f"{size / 2**20:g} MiB"
