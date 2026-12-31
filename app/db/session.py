"""SQLAlchemy 2.0 database engine and session management.

Supports PostgreSQL (+ pgvector in production) and SQLite seamlessly for local dev.
"""

from __future__ import annotations

from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()
is_sqlite = settings.database_url.startswith("sqlite")

engine_kwargs = {"pool_pre_ping": True}
if is_sqlite:
    engine_kwargs["connect_args"] = {"check_same_thread": False}

engine = create_engine(settings.database_url, **engine_kwargs)

if is_sqlite:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    from sqlalchemy import inspect, text
    from app.db import models  # noqa: F401 - register metadata

    Base.metadata.create_all(bind=engine)
    insp = inspect(engine)
    if "documents" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("documents")}
        if "source_url" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE documents ADD COLUMN source_url VARCHAR(500)"))
    if "users" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("users")}
        if "supabase_auth_id" not in cols:
            column_type = "CHAR(32)" if engine.dialect.name == "sqlite" else "UUID"
            with engine.begin() as conn:
                conn.execute(text(f"ALTER TABLE users ADD COLUMN supabase_auth_id {column_type}"))
                conn.execute(text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_supabase_auth_id "
                    "ON users (supabase_auth_id)"
                ))
    if "departments" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("departments")}
        if "dean_name" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE departments ADD COLUMN dean_name VARCHAR(160) NOT NULL DEFAULT ''"))
    if "students" in insp.get_table_names():
        cols = {c["name"] for c in insp.get_columns("students")}
        if "program" not in cols:
            with engine.begin() as conn:
                conn.execute(text("ALTER TABLE students ADD COLUMN program VARCHAR(120) NOT NULL DEFAULT ''"))
