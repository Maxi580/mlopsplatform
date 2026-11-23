from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, String, Table, Text

from mlp_api.storage.database import metadata
from mlp_core import config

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
    # Its Harness Secrets' names; their values live only in its Kubernetes Secret.
    Column("secret_names", JSON, nullable=False, default=[]),
    Column("built_in", Boolean, nullable=False, default=False),
    Column("owner", String, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    # New on every change, so the Runner loads it again.
    Column("version", String, nullable=False),
)

# The built-ins seeded once, so one a user deleted stays deleted across upgrades.
seeded_harness = Table("seeded_harness", metadata, Column("name", String, primary_key=True))

# One `prepare`, `check`, `tool` or Subagent call the Endpoint Proxy made, kept for a while.
harness_call = Table(
    "harness_call",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("time", DateTime(timezone=True), nullable=False, index=True),
    Column("harness", String, nullable=False, index=True),
    Column("endpoint", String, nullable=False),
    Column("trace_id", String),
    Column("role", String, nullable=False),
    Column("function", String, nullable=False),
    # `ok`, `retry`, `block` or `error`, which counts as failed.
    Column("status", String, nullable=False),
    Column("retries", Integer, nullable=False, default=0),
    Column("duration_ms", Integer, nullable=False),
    Column("error", Text),
    Column("output", Text, nullable=False, default=""),
)
