from logging.config import fileConfig

import app.lab_evaluation.domain.models
import app.rag.domain.models
import app.rag.evaluation.models.orm
import app.rag_ops.models
from alembic import context

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here
# for 'autogenerate' support
# from myapp import mymodel
# target_metadata = mymodel.BaseORMModel.metadata
target_metadata = app.lab_evaluation.domain.models.BaseORMModel.metadata

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.

# Tablas que el módulo de eval gestiona vía Alembic. Autogenerate solo
# comparará estas tablas contra target_metadata; cualquier otra tabla
# existente en la base de datos (las 6 que ya tenía el proyecto) se
# ignora por completo durante la comparación, así que nunca aparecerá
# en un diff ni como "crear" ni como "borrar".
OWNED_TABLES = {
    "evaluation_catalog",
    "document_chunks",
    "chunking_strategy_feedback",
    "rag_evaluation_runs",
    "rag_evaluation_results",
    "query_events",
    "ingestion_jobs",
    "ingestion_job_documents",
    "index_health_snapshots",
}


def include_object(object, name, type_, reflected, compare_to):  # noqa: ARG001
    """Filtra qué objetos considera Alembic al comparar DB real vs metadata.

    Devolver False para un objeto equivale a que Alembic actúe como si
    no existiera para efectos del diff: ni lo propone crear ni borrar.
    """
    if type_ == "table":
        return name in OWNED_TABLES
    # Para columnas, índices, etc. dentro de una tabla que ya decidimos
    # que es nuestra, sí queremos la comparación normal.
    return True


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations():
    from sqlalchemy.ext.asyncio import AsyncEngine

    from app.core.config import get_config
    from app.core.database import build_async_engine

    async_engine: AsyncEngine = build_async_engine(config=get_config())

    async with async_engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await async_engine.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    import asyncio

    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
