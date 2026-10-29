FROM python:3.12-slim-bookworm AS builder

# Creates the root directory for the application
WORKDIR /app

# Installs the UV package manager using the astra binary URL
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /uvx /bin/

# Copies the dependencies files to the working directory
COPY ./pyproject.toml ./uv.lock ./

# Installs the main dependencies using UV
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-editable

# Copies the source code to the working directory
COPY ./src/ /app/src/
COPY ./entrypoint.sh /app/entrypoint.sh
COPY ./alembic /app/alembic/
COPY ./alembic.ini /app/alembic.ini

# Installs the project as package using UV
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev --frozen


# ------------------------------------------------
# Base image
# ------------------------------------------------

# This image is used as the base for the final image
# It should copy the .venv and source code from the builder image
# And set the working directory to /app

FROM python:3.12-slim-bookworm AS base

WORKDIR /app

# Update, upgrade, and install necessary packages for the production environment
# Then remove the package lists to reduce the image size
RUN apt-get update \
    && apt install -y --no-install-recommends \
        postgresql-client \
    && rm -rf /var/lib/apt/lists/*

# Creates a non-root user for running the backend application in the production image
RUN useradd --no-create-home --shell /bin/false --uid 1001 appuser

# Stage 1: Copy the entrypoint and chmod to be executable
# Then, add the user to make sure the container runs as a non-root user
COPY --from=builder /app/entrypoint.sh /app/entrypoint.sh

RUN chmod +x /app/entrypoint.sh \
  && chown -R appuser:appuser /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/src/ /app/src/
# Important step: copy the alembic migration to runs on production
COPY --from=builder /app/alembic/ /app/alembic/
COPY --from=builder /app/alembic.ini /app/alembic.ini


ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

ENTRYPOINT ["/app/entrypoint.sh"]
