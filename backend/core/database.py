"""Database engine and session lifecycle management."""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from sqlalchemy.engine import Engine, make_url
from sqlmodel import Session, SQLModel, create_engine

from backend.core.config import get_settings


def create_db_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create an engine and ensure a file-backed SQLite parent exists."""

    parsed_url = make_url(database_url)
    if parsed_url.get_backend_name() == "sqlite" and parsed_url.database not in {
        None,
        "",
        ":memory:",
    }:
        Path(parsed_url.database).expanduser().parent.mkdir(parents=True, exist_ok=True)

    connect_args = {"check_same_thread": False} if parsed_url.get_backend_name() == "sqlite" else {}
    return create_engine(database_url, echo=echo, connect_args=connect_args)


@lru_cache
def get_engine() -> Engine:
    """Return the configured process-wide database engine."""

    return create_db_engine(get_settings().database_url)


def init_db(engine: Engine | None = None) -> None:
    """Create missing tables without changing existing data."""

    # Import table models before metadata creation.
    from backend.domain import models  # noqa: F401

    SQLModel.metadata.create_all(engine or get_engine())


def get_session() -> Iterator[Session]:
    """Yield one transaction scope for a FastAPI request."""

    with Session(get_engine()) as session:
        yield session
