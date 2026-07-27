from logging.config import fileConfig
import sys
from pathlib import Path
import re

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from sqlalchemy import engine_from_config, pool, text
from alembic import context

# Import models
from app.models.database_models import Base

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Add your model's MetaData object here
# for 'autogenerate' support
target_metadata = Base.metadata


def get_sync_database_url() -> str:
    """Convert async database URL to sync for alembic migrations."""
    from app.core.config import settings
    url = settings.DATABASE_URL
    # Replace asyncpg with psycopg2 for sync migrations
    url = re.sub(r'postgresql\+asyncpg://', 'postgresql+psycopg2://', url)
    return url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = get_sync_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        version_table_schema="ers",
        include_schemas=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = get_sync_database_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        # Ensure ers schema exists
        connection.execute(text("CREATE SCHEMA IF NOT EXISTS ers"))
        connection.commit()

        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            version_table_schema="ers",
            include_schemas=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()