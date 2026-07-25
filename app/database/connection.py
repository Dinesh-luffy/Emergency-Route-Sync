"""
Database connection and session management for Emergency Route Sync.
PostgreSQL with PostGIS extension.
"""
import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker, declarative_base
from sqlalchemy.pool import NullPool

# Base for declarative models
Base = declarative_base()

# Database URL from environment
# Format: postgresql+psycopg2://user:password@host:port/database
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://ers_user:ers_password@localhost:5432/emergency_route_sync"
)

# Engine configuration
# Use NullPool for serverless/async contexts, QueuePool for traditional apps
engine = create_engine(
    DATABASE_URL,
    poolclass=NullPool if os.getenv("USE_NULL_POOL", "false").lower() == "true" else None,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=os.getenv("SQL_ECHO", "false").lower() == "true",
    connect_args={"connect_timeout": 10},
)

# Session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session,
)


@event.listens_for(engine, "connect")
def set_postgis(dbapi_connection, connection_record):
    """Ensure PostGIS extension is available on each connection."""
    # This runs on first connect - the extension should be created via migration
    pass


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency for database sessions.
    Yields a session and ensures it's closed after use.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """
    Context manager for database sessions outside of FastAPI.
    Usage:
        with get_db_context() as db:
            db.query(...)
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """
    Initialize database - create all tables and enable PostGIS.
    In production, use Alembic migrations instead.
    """
    # Import all models to register them with Base
    from app.models.database_models import (  # noqa: F401
        Device, Fleet, Hospital, TelemetryLog,
        AlertEvent, DeviceTrustHistory, ArbitrationLog,
        DeviceStatus, AlertType, AlertStatus, ArbitrationTier
    )

    # Create schema and enable PostGIS
    with engine.connect() as conn:
        # Create schema if not exists
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS ers"))
        conn.commit()

        # Enable PostGIS extension (requires superuser or extension pre-installed)
        try:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis_topology"))
            conn.commit()
        except Exception as e:
            print(f"Warning: Could not create PostGIS extension: {e}")
            print("Ensure PostGIS is installed in the database")

    # Create all tables
    Base.metadata.create_all(bind=engine)


def drop_db() -> None:
    """Drop all tables (use with caution - only for testing)."""
    Base.metadata.drop_all(bind=engine)


if __name__ == "__main__":
    print("Initializing database...")
    init_db()
    print("Database initialized successfully!")