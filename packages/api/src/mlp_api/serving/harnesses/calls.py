import statistics
from datetime import datetime
from typing import Literal

from pydantic import BaseModel
from sqlalchemy import (
    Column,
    DateTime,
    Engine,
    Integer,
    String,
    Table,
    Text,
    delete,
    insert,
    select,
)

from mlp_core import config
from mlp_core.tables import metadata

# One `prepare`, `check` or `tool` call the Endpoint Proxy made, kept for a while.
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


class HarnessCall(BaseModel):
    """One call the Endpoint Proxy made: a `prepare`, `check` or `tool`."""

    time: datetime
    harness: str
    endpoint: str
    trace_id: str | None = None
    role: Literal[config.HARNESS_ROLES]
    function: str
    status: Literal["ok", "retry", "block", "error"]
    retries: int = 0
    duration_ms: int
    error: str | None = None
    output: str = ""


def record_harness_calls(engine: Engine, calls: list[HarnessCall]) -> None:
    if calls:
        with engine.begin() as connection:
            connection.execute(insert(harness_call), [call.model_dump() for call in calls])


def harness_overview(engine: Engine, name: str) -> dict:
    """Calls kept of the Harness: how many, the share that didn't fail, failures, median time."""
    with engine.connect() as connection:
        query = select(harness_call.c.status, harness_call.c.duration_ms)
        rows = connection.execute(query.where(harness_call.c.harness == name)).all()
    failures = sum(row.status == "error" for row in rows)
    return {
        "calls": len(rows),
        "success_share": (len(rows) - failures) / len(rows) if rows else None,
        "failures": failures,
        "median_duration_ms": statistics.median(r.duration_ms for r in rows) if rows else None,
    }


def failed_harness_calls(engine: Engine, name: str) -> list[dict]:
    """The Harness's latest failed calls, newest first, with their error and print output."""
    query = (
        select(harness_call)
        .where(harness_call.c.harness == name, harness_call.c.status == "error")
        .order_by(harness_call.c.time.desc())
        .limit(config.HARNESS_FAILED_CALLS_SHOWN)
    )
    with engine.connect() as connection:
        rows = connection.execute(query).all()
    return [{**row._asdict(), "time": row.time.isoformat()} for row in rows]


def trim_harness_calls(engine: Engine, now: datetime) -> None:
    cutoff = now - config.HARNESS_CALL_RETENTION
    with engine.begin() as connection:
        connection.execute(delete(harness_call).where(harness_call.c.time < cutoff))
