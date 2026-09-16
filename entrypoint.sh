#!/bin/bash

set -e

#echo "Running entrypoint.sh"
#echo "Waiting for Postgres to be ready..."
#
#
#until pg_isready \
#  -h "$POSTGRES_HOST" \
#  -p "$POSTGRES_PORT" \
#  -U "$POSTGRES_USER"; do
#  >&2 echo "Postgres is unavailable - sleeping"
#  sleep 1
#done
#
#echo "Postgres available"
#
#try
#  echo "Running migrations..."
#  alembic upgrade head
#  echo "Migrations completed."
#except Exception as e:
#  echo "Error running migrations: $e"
#
#echo "Starting the application..."

if [[ "$RELOAD" == "true" ]]; then
  exec uv run uvicorn main:app \
    --app-dir src/app/ \
    --host 0.0.0.0 \
    --port 8000 \
    --reload
else
  exec uv rund uvicorn main:app \
    --app-dir src/app/ \
    --host 0.0.0.0 \
    --port 8000 \
    --workers "${WORKERS:-1}"
fi
