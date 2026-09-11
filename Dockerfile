FROM python:3.12-slim-bookworm AS builder

# Creates the root directory for the application
WORKDIR /app

# Installs the UV package manager using the astra binary URL
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /uvx /bin/

# Copies the dependencies files to the working directory
COPY pyproject.toml uv.lock ./

# Installs the main dependencies using UV
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-editable

# Copies the source code to the working directory
COPY src/ /app/src/
COPY ./entrypoint.sh /app/entrypoint.sh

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

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

COPY --from=builder /app /app

RUN chmod +x /app/entrypoint.sh

RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["/app/entrypoint.sh"]
