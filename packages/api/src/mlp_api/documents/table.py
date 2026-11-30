from sqlalchemy import Column, DateTime, Integer, String, Table, Text, UniqueConstraint

from mlp_api.storage.database import metadata

# A Document's text and what the uploaded file was; kept across stop and restart, deleted with
# its Endpoint.
document = Table(
    "document",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("endpoint", String, nullable=False, index=True),
    Column("name", String, nullable=False),
    Column("text", Text, nullable=False),
    # `text` or `pdf`.
    Column("type", String, nullable=False),
    # Of the uploaded file, which the limits count.
    Column("size", Integer, nullable=False),
    # A PDF's; None for a text file.
    Column("pages", Integer),
    Column("characters", Integer, nullable=False),
    Column("uploaded_by", String, nullable=False),
    Column("uploaded_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("endpoint", "name"),
)
