from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

from mlp_core import config

# The API adds the tables only it uses; a schema change means recreating the database.
metadata = MetaData()

endpoint = Table(
    "endpoint",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String, nullable=False),
    # Names its URL; it stays the same across restarts.
    Column("uuid", String, nullable=False, unique=True),
    # In plain text, so users can look it up again.
    Column("key", String, nullable=False),
    Column("owner", String, nullable=False),
    # The spec with its model pinned.
    Column("spec", JSON, nullable=False),
    # Every Reference it serves from, pinned: its model, and an Adapter's base.
    Column("uses", JSON, nullable=False),
    # Its Kubernetes objects; a pause deletes the Deployment, and its turn creates it again.
    Column("manifests", JSON, nullable=False),
    Column("status", String, nullable=False),
    # When its vLLM last started.
    Column("started_at", DateTime(timezone=True)),
    # Why it crashed, until a restart.
    Column("failure", String),
    Column("created_at", DateTime(timezone=True), nullable=False),
    # Whether the Judge scores every `judge_every`th of its Request Traces since `judging_since`,
    # at most `judge_max_per_hour`; `judge_count` counts the traces seen, so a restart goes on.
    Column("judged", Boolean, nullable=False, default=False),
    Column("judge_every", Integer, nullable=False, default=config.JUDGE_EVERY),
    Column("judge_max_per_hour", Integer, nullable=False, default=config.JUDGE_MAX_PER_HOUR),
    Column("judging_since", DateTime(timezone=True)),
    Column("judge_count", Integer, nullable=False, default=0),
    # The parser vLLM reads tool calls with, resolved at start; None serves without tool calling.
    Column("tool_parser", String),
    # New on every change to its Documents, so the Endpoint Proxy reads them again; None for none.
    Column("documents_version", String),
    # Its Endpoint Profile, written by its users; None for none.
    Column("tags", JSON),
    Column("notes", JSON),
    # Its model's parameters, read at start; None if its files don't say.
    Column("parameter_count", BigInteger),
)
not_stopped = endpoint.c.status != "stopped"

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

harness = Table(
    "harness",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String, nullable=False, unique=True),
    Column("description", String, nullable=False, default=""),
    Column("check_mode", String, nullable=False, default="whole"),
    Column("max_retries", Integer, nullable=False, default=config.HARNESS_MAX_RETRIES),
    Column("window_size", Integer, nullable=False, default=config.HARNESS_WINDOW_SIZE),
    Column("code", Text, nullable=False),
    # What the Runner found in the code: each function's name, role and description, and a tool's
    # parameters; None until the Runner first loaded it.
    Column("functions", JSON),
    Column("built_in", Boolean, nullable=False, default=False),
    Column("owner", String, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    # New on every change, so the Runner loads it again.
    Column("version", String, nullable=False),
)

# One row at most: the platform has one Router.
router = Table(
    "router",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("enabled", Boolean, nullable=False),
    Column("decision_model", JSON, nullable=False),
    # The editable part of the Decision Model's prompt, after the fixed one.
    Column("prompt", Text, nullable=False),
    # In plain text, so users can look it up again, like Endpoint Keys.
    Column("key", String, nullable=False),
)
