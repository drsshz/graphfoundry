#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
test_image="${GF_POSTGRES_TEST_IMAGE:-graphfoundry:phase02-postgres-test}"
project="${COMPOSE_PROJECT_NAME:-graphfoundry}"
network="${project}_ray-network"
test_id="$(openssl rand -hex 8)"
dsn='postgresql+psycopg://graphfoundry@postgres:5432/graphfoundry'

printf 'Starting postgres and waiting up to 120s for health...\n'
docker compose up -d --no-deps --wait --wait-timeout 120 postgres
printf 'Applying the empty Alembic baseline...\n'
docker run --rm --network "$network" --entrypoint alembic \
  -e GF_POSTGRESQL__DSN="$dsn" "$test_image" upgrade head

printf 'Running database connectivity and CRUD checks...\n'
docker run --rm --network "$network" \
  -e GF_POSTGRESQL__DSN="$dsn" -e GF_POSTGRES_TEST_ID="$test_id" \
  -e GF_POSTGRES_TEST_PHASE=seed "$test_image" tests/integration/test_postgres.py \
  -q -p no:cacheprovider

printf 'Recreating only postgres and waiting for health...\n'
docker compose stop --timeout 30 postgres
docker compose up -d --no-deps --force-recreate --wait --wait-timeout 120 postgres

printf 'Verifying persistence and cleaning up test data...\n'
docker run --rm --network "$network" \
  -e GF_POSTGRESQL__DSN="$dsn" -e GF_POSTGRES_TEST_ID="$test_id" \
  -e GF_POSTGRES_TEST_PHASE=verify "$test_image" tests/integration/test_postgres.py \
  -q -p no:cacheprovider
printf 'PASS: PostgreSQL CRUD data survived container recreation and was removed.\n'
