import os

from sqlalchemy import Engine, create_engine

from mlp_core.tables import metadata


def open_database() -> Engine:
    """Postgres, with the tables of every imported module."""
    engine = create_engine(os.environ["DATABASE_URL"])
    metadata.create_all(engine)
    return engine
