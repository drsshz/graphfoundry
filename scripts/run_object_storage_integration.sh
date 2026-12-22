#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
test_image="${GF_OBJECT_STORAGE_TEST_IMAGE:-graphfoundry:phase02-storage-test}"
project="${COMPOSE_PROJECT_NAME:-graphfoundry}"
network="${project}_ray-network"
test_bucket="gf-verify-$(openssl rand -hex 8)"

printf 'Running anonymous Parquet upload/download...\n'
if seed_output="$(docker run --rm --network "$network" -e AWS_REQUEST_CHECKSUM_CALCULATION=when_required -e GF_OBJECT_STORAGE__ENDPOINT_URL=http://object-storage:8333 -e GF_OBJECT_STORAGE__REGION=us-east-1 -e GF_STORAGE_TEST_BUCKET="$test_bucket" -e GF_STORAGE_TEST_PHASE=seed "$test_image" tests/integration/test_object_storage.py -q -s -p no:cacheprovider 2>&1)"; then
  printf '%s\n' "$seed_output"
else
  status=$?
  printf 'Anonymous seed phase failed (exit %s):\n%s\n' "$status" "$seed_output" >&2
  exit "$status"
fi
expected_hash="$(printf '%s\n' "$seed_output" | sed -n 's/^GF_STORAGE_PARQUET_SHA256=//p')"
[[ "$expected_hash" =~ ^[0-9a-f]{64}$ ]] || { printf 'Seed phase did not emit a valid SHA-256.\n' >&2; exit 1; }

printf 'Stopping object-storage (30s graceful timeout)...\n'
started=$SECONDS
docker compose stop --timeout 30 object-storage
printf 'Shutdown completed in %ss.\n' "$((SECONDS - started))"
container_id="$(docker compose ps --all -q object-storage)"
docker inspect --format 'Shutdown exit={{.State.ExitCode}} OOMKilled={{.State.OOMKilled}}' "$container_id"
printf 'Recreating object-storage, then waiting up to 60s for Compose health...\n'
started=$SECONDS
docker compose up -d --no-deps --force-recreate object-storage
printf 'Container recreation completed in %ss.\n' "$((SECONDS - started))"
started=$SECONDS
docker compose up -d --no-deps --wait --wait-timeout 60 object-storage
printf 'Compose health readiness completed in %ss.\n' "$((SECONDS - started))"

printf 'Checking persisted Parquet data and SHA-256...\n'
docker run --rm --network "$network" -e AWS_REQUEST_CHECKSUM_CALCULATION=when_required -e GF_OBJECT_STORAGE__ENDPOINT_URL=http://object-storage:8333 -e GF_OBJECT_STORAGE__REGION=us-east-1 -e GF_STORAGE_TEST_BUCKET="$test_bucket" -e GF_STORAGE_TEST_PHASE=verify -e GF_STORAGE_TEST_EXPECTED_SHA256="$expected_hash" "$test_image" tests/integration/test_object_storage.py -q -p no:cacheprovider
printf 'PASS: Parquet data survived object-storage recreation.\n'
