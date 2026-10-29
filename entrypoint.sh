#!/bin/bash

set -e

echo "Running entrypoint.sh"
echo "Waiting for Postgres to be ready..."


echo "Waiting for Postgres to be ready..."
attempts=0
until pg_isready -h "$POSTGRES_HOST" -p "$POSTGRES_PORT" -U "$POSTGRES_USER"; do
  attempts=$((attempts + 1))
  if [ "$attempts" -ge 30 ]; then
    >&2 echo "Postgres not ready after 30 attempts, giving up"
    exit 1
  fi
  >&2 echo "Postgres is unavailable - sleeping"
  sleep 1
done

echo "Postgres available"


echo "Running migrations..."
alembic upgrade head
echo "Migrations completed."


if [[ "$RELOAD" == "true" ]]; then
  exec uv run uvicorn main:app \
    --app-dir src/app/ \
    --host 0.0.0.0 \
    --port 8000 \
    --reload
else
  exec uvicorn main:app \
    --app-dir src/app/ \
    --host 0.0.0.0 \
    --port 8000 \
    --workers "${WORKERS:-1}"
fi
