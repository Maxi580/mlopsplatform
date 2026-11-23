import logging
import threading
import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Engine, delete, insert, select, update

from mlp_api.endpoints.table import endpoint
from mlp_api.harnesses.runner import HarnessCodeError
from mlp_api.harnesses.table import harness, harness_call, seeded_harness
from mlp_core import config
from mlp_core.endpoint_spec import HarnessName

logger = logging.getLogger(__name__)

# Saves, deletes and the Runner sync one at a time, so the Runner always ends on the stored code.
harnesses_lock = threading.Lock()


class HarnessSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str | None = Field(None, max_length=200, pattern=r"^[^\n]*$")
    check_mode: Literal[config.HARNESS_CHECK_MODES] | None = None
    max_retries: int | None = Field(None, ge=0, le=10)
    window_size: int | None = Field(None, gt=0)
    code: str | None = None
    # Write-only: a value sets the secret, None removes it, the rest stay.
    secrets: dict[str, str | None] = {}


class HarnessCreate(HarnessSettings):
    name: HarnessName
    code: str


def create_harness(state, created: HarnessCreate) -> dict:
    """The new Harness once the Runner loaded it; HarnessCodeError if its code doesn't load."""
    with harnesses_lock:
        if find_harness(state.engine, created.name) is not None:
            raise ValueError(f"Harness {created.name} already exists")
        now = datetime.now(UTC)
        values = created.model_dump(exclude={"secrets"}, exclude_none=True)
        values |= {"owner": config.OWNER, "created_at": now}
        secrets = {key: value for key, value in created.secrets.items() if value}
        save_harness(state, created.name, values, secrets, now, insert(harness))
    return harness_summary(state.engine, find_harness(state.engine, created.name))


def update_harness(state, name: str, changed: HarnessSettings) -> dict:
    """The Harness with its changes, live from the next request; HarnessCodeError if refused."""
    with harnesses_lock:
        found = find_harness(state.engine, name)
        if found is None:
            raise LookupError(f"No Harness {name}")
        values = changed.model_dump(exclude={"secrets"}, exclude_none=True)
        values["code"] = values.get("code", found.code)
        secrets = {**state.cluster.harness_secrets(name), **changed.secrets}
        secrets = {key: value for key, value in secrets.items() if value}
        statement = update(harness).where(by_name(name))
        save_harness(state, name, values, secrets, datetime.now(UTC), statement)
    return harness_summary(state.engine, find_harness(state.engine, name))


def save_harness(
    state, name: str, values: dict, secrets: dict[str, str], now: datetime, statement
) -> None:
    """Loads the code in the Runner first, then keeps the secrets and the row."""
    version = uuid.uuid4().hex
    functions = state.runner.load(name, values["code"], secrets, version)
    state.cluster.set_harness_secrets(name, secrets)
    stored = {"functions": functions, "secret_names": sorted(secrets), "version": version}
    with state.engine.begin() as connection:
        connection.execute(statement.values(**values, **stored, updated_at=now))


def delete_harness(state, name: str) -> None:
    """Deletes the Harness, its secrets and its calls; ValueError while an Endpoint uses it."""
    with harnesses_lock:
        if find_harness(state.engine, name) is None:
            raise LookupError(f"No Harness {name}")
        using = endpoints_using(state.engine).get(name)
        if using:
            names = ", ".join(using)
            raise ValueError(f"Harness {name} is used by Endpoint {names}; remove it there first")
        with state.engine.begin() as connection:
            connection.execute(delete(harness).where(by_name(name)))
            connection.execute(delete(harness_call).where(harness_call.c.harness == name))
        state.cluster.set_harness_secrets(name, {})
        state.runner.stop(name)


def restore_harness(state, name: str) -> dict:
    """The built-in Harness as it shipped, its secrets kept."""
    found = find_harness(state.engine, name)
    if found is None or not found.built_in:
        raise LookupError(f"No built-in Harness {name}")
    return update_harness(state, name, HarnessSettings(**built_in_harness(name)))


def built_in_harness(name: str) -> dict:
    """The shipped settings and code of a built-in Harness."""
    code = (config.HARNESSES_DIRECTORY / f"{name.replace('-', '_')}.py").read_text()
    return {
        "description": config.BUILT_IN_HARNESSES[name],
        "check_mode": "whole",
        "max_retries": config.HARNESS_MAX_RETRIES,
        "window_size": config.HARNESS_WINDOW_SIZE,
        "code": code,
    }


def seed_built_in_harnesses(engine: Engine) -> None:
    """Adds each built-in Harness never seeded before; the Runner sync loads them."""
    now = datetime.now(UTC)
    with engine.begin() as connection:
        seeded = set(connection.execute(select(seeded_harness.c.name)).scalars())
        for name in config.BUILT_IN_HARNESSES.keys() - seeded:
            connection.execute(insert(seeded_harness).values(name=name))
            if connection.execute(select(harness.c.id).where(by_name(name))).first():
                continue
            values = {**built_in_harness(name), "name": name, "built_in": True}
            row = {**values, "owner": config.OWNER, "created_at": now, "updated_at": now}
            row["version"] = uuid.uuid4().hex
            connection.execute(insert(harness).values(**row))


def load_harnesses_into_runner(state) -> None:
    """Loads every Harness the Runner lacks or has in an older version, and stops the deleted."""
    with harnesses_lock:
        loaded = state.runner.loaded()
        with state.engine.connect() as connection:
            rows = connection.execute(select(harness)).all()
        for row in rows:
            if loaded.get(row.name) == row.version:
                continue
            secrets = state.cluster.harness_secrets(row.name)
            try:
                functions = state.runner.load(row.name, row.code, secrets, row.version)
            except HarnessCodeError as error:
                logger.warning("The Runner refused Harness %s: %s", row.name, error)
                continue
            with state.engine.begin() as connection:
                statement = update(harness).where(by_name(row.name))
                connection.execute(statement.values(functions=functions))
        for name in loaded.keys() - {row.name for row in rows}:
            state.runner.stop(name)


def list_harnesses(engine: Engine) -> list[dict]:
    with engine.connect() as connection:
        rows = connection.execute(select(harness).order_by(harness.c.name)).all()
    using = endpoints_using(engine)
    return [harness_summary(engine, row, using) for row in rows]


def find_harness(engine: Engine, name: str):
    with engine.connect() as connection:
        return connection.execute(select(harness).where(by_name(name))).first()


def harness_summary(engine: Engine, row, using: dict[str, list[str]] | None = None) -> dict:
    using = endpoints_using(engine) if using is None else using
    return {
        "name": row.name,
        "description": row.description,
        "check_mode": row.check_mode,
        "max_retries": row.max_retries,
        "window_size": row.window_size,
        "code": row.code,
        "functions": row.functions or [],
        "secret_names": row.secret_names,
        "built_in": row.built_in,
        "owner": row.owner,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
        "endpoints": using.get(row.name, []),
    }


def endpoints_using(engine: Engine) -> dict[str, list[str]]:
    """Harness name -> the Endpoints that list it, stopped ones too."""
    with engine.connect() as connection:
        rows = connection.execute(select(endpoint.c.name, endpoint.c.spec)).all()
    using = {}
    for name, spec in rows:
        for found in spec.get("harnesses", []):
            using.setdefault(found, []).append(name)
    return {found: sorted(set(names)) for found, names in using.items()}


def by_name(name: str):
    return harness.c.name == name
