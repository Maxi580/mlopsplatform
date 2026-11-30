import secrets

from pydantic import Field, model_validator
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Engine,
    Integer,
    String,
    Table,
    Text,
    insert,
    select,
    update,
)

from mlp_api.storage.database import metadata
from mlp_core import config
from mlp_core.endpoint_spec import EndpointName, EndpointSpec
from mlp_core.pipeline_request.references import BaseModelReference
from mlp_core.pipeline_request.schema import Strict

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


class DecisionModel(Strict):
    """A running Endpoint, or a Base Model the API hosts like the Judge."""

    endpoint: EndpointName | None = None
    host: BaseModelReference | None = None
    gpu_memory_utilization: float | None = Field(None, gt=0, le=1)

    @model_validator(mode="after")
    def check_one(self) -> "DecisionModel":
        if (self.endpoint is None) == (self.host is None):
            raise ValueError("The Decision Model is either an `endpoint` or a `host`ed Base Model")
        if self.endpoint and self.gpu_memory_utilization is not None:
            raise ValueError("A running Endpoint keeps its own GPU Share; leave it out")
        return self


class RouterSettings(Strict):
    enabled: bool = False
    decision_model: DecisionModel = DecisionModel(host=config.DECISION_MODEL_DEFAULT)
    prompt: str = config.DECISION_PROMPT_DEFAULT

    def hosted_spec(self) -> EndpointSpec | None:
        """What the API hosts as the Decision Model; None while it hosts none."""
        if not self.enabled or self.decision_model.host is None:
            return None
        share = self.decision_model.gpu_memory_utilization
        return EndpointSpec(model=self.decision_model.host, gpu_memory_utilization=share)


def router_settings(engine: Engine) -> RouterSettings:
    row = router_row(engine)
    return RouterSettings(enabled=row.enabled, decision_model=row.decision_model, prompt=row.prompt)


def store_router_settings(engine: Engine, settings: RouterSettings) -> None:
    router_row(engine)
    with engine.begin() as connection:
        connection.execute(update(router).values(**settings.model_dump(mode="json")))


def router_key(engine: Engine) -> str:
    return router_row(engine).key


def refresh_router_key(engine: Engine) -> None:
    """Replaces the Router Key; the old one stops working."""
    router_row(engine)
    with engine.begin() as connection:
        connection.execute(update(router).values(key=new_router_key()))


def router_row(engine: Engine):
    """The one row, made with the default settings and a new key on first use."""
    with engine.begin() as connection:
        row = connection.execute(select(router)).first()
        if row is None:
            defaults = RouterSettings().model_dump(mode="json")
            connection.execute(insert(router).values(**defaults, key=new_router_key()))
            row = connection.execute(select(router)).first()
    return row


def new_router_key() -> str:
    return secrets.token_urlsafe(config.ENDPOINT_KEY_BYTES)
