-- This script is intended to be run in postgresql only.
-- It executes the script only the first time the volume is created.
-- Activate the vector extension in the databases declared in the compose.yaml file.
CREATE EXTENSION IF NOT EXISTS vector;
