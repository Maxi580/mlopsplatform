from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Engine,
    Integer,
    String,
    Table,
    delete,
    func,
    insert,
    select,
    update,
)

from mlp_core import config
from mlp_core.tables import endpoint, metadata

# One row per Pipeline that needs the GPU; the lowest `queued` ID is next.
gpu_queue = Table(
    "gpu_queue",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("pipeline_id", Integer, nullable=False, unique=True),
    Column("pipeline_name", String, nullable=False),
    # `queued`, `freeing_gpu`, `running`, `restoring_endpoints`, then `done`.
    Column("state", String, nullable=False),
    # When it entered that state.
    Column("since", DateTime(timezone=True), nullable=False),
)


def gpu_overview(engine: Engine) -> dict:
    """What holds the GPU, who waits for it in which place, and the Endpoints paused for it."""
    turn = current_turn(engine)
    with engine.connect() as connection:
        waiting = connection.execute(waiting_turns()).all()
    return {
        "state": turn and turn.state,
        "pipeline": turn and {"id": turn.pipeline_id, "name": turn.pipeline_name},
        "endpoints": endpoints_in(engine, *config.ENDPOINT_ACTIVE_STATUSES),
        "queue": [
            {"id": row.pipeline_id, "name": row.pipeline_name, "position": position}
            for position, row in enumerate(waiting, 1)
        ],
        "paused_endpoints": endpoints_in(engine, "paused"),
    }


def preview_gpu_turn(engine: Engine) -> dict:
    """What a Pipeline submitted now would do: the Endpoints it pauses and its place in line."""
    return {
        "pauses": endpoints_in(engine, *config.ENDPOINT_ACTIVE_STATUSES, "paused"),
        "position": len(queue_positions(engine)) + 1,
    }


def endpoints_in(engine: Engine, *statuses: str) -> list[str]:
    """The names of the Endpoints in one of the statuses, oldest first."""
    query = select(endpoint.c.name).where(endpoint.c.status.in_(statuses)).order_by(endpoint.c.id)
    with engine.connect() as connection:
        return list(connection.execute(query).scalars())


def queue_positions(engine: Engine) -> dict[int, int]:
    """Each waiting Pipeline's ID -> its place in line, 1 being next."""
    with engine.connect() as connection:
        waiting = connection.execute(waiting_turns()).all()
    return {row.pipeline_id: position for position, row in enumerate(waiting, 1)}


def waiting_turns():
    return select(gpu_queue).where(gpu_queue.c.state == "queued").order_by(gpu_queue.c.id)


def next_turn(engine: Engine):
    """The row of the Pipeline next in line, or None."""
    with engine.connect() as connection:
        return connection.execute(waiting_turns()).first()


def current_turn(engine: Engine):
    """The row of the Pipeline whose turn it is, until its Endpoints are back; at most one."""
    query = select(gpu_queue).where(gpu_queue.c.state.not_in(("queued", "done")))
    with engine.connect() as connection:
        return connection.execute(query).first()


def set_turn_state(engine: Engine, turn, state: str, now: datetime) -> None:
    with engine.begin() as connection:
        connection.execute(
            update(gpu_queue).where(gpu_queue.c.id == turn.id).values(state=state, since=now)
        )


def join_gpu_queue(engine: Engine, pipeline_id: int, pipeline_name: str) -> None:
    with engine.begin() as connection:
        connection.execute(
            insert(gpu_queue).values(
                pipeline_id=pipeline_id,
                pipeline_name=pipeline_name,
                state="queued",
                since=datetime.now(UTC),
            )
        )


def leave_gpu_queue(engine: Engine, pipeline_id: int) -> None:
    """Removes the Pipeline if it still waits; the loop ends a turn that has begun."""
    with engine.begin() as connection:
        connection.execute(
            delete(gpu_queue).where(
                gpu_queue.c.pipeline_id == pipeline_id, gpu_queue.c.state == "queued"
            )
        )


@contextmanager
def gpu_queue_lock(engine: Engine) -> Iterator[bool]:
    """Whether this process may move the queue until the block ends, as only one may at a time."""
    # SQLite, which tests use, has no advisory locks.
    if engine.dialect.name != "postgresql":
        yield True
        return
    lock = select(func.pg_try_advisory_xact_lock(config.GPU_QUEUE_LOCK))
    with engine.begin() as connection:
        yield connection.execute(lock).scalar_one()
