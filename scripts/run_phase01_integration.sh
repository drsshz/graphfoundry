#!/usr/bin/env bash
set -Eeuo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

test_image="graphfoundry:phase-01-integration"
head_id="$(docker compose ps -q ray-head)"
if [[ -z "$head_id" ]]; then
  printf '%s\n' "Ray head is not running. Start the cluster with 'docker compose up --build --wait'." >&2
  exit 1
fi

host_tmp="$(mktemp -d "${TMPDIR:-/tmp}/graphfoundry-phase01.XXXXXX")"
fixture_id=""
head_tmp=""
cleanup() {
  if [[ -n "$head_tmp" ]]; then
    docker exec --user 0:0 "$head_id" rm -rf -- "$head_tmp" >/dev/null 2>&1 || true
  fi
  if [[ -n "$fixture_id" ]]; then
    docker rm "$fixture_id" >/dev/null 2>&1 || true
  fi
  rm -rf -- "$host_tmp"
}
trap cleanup EXIT

mkdir -p "$host_tmp/deps" "$host_tmp/tests"
fixture_id="$(docker create "$test_image")"
docker cp "$fixture_id:/app/tests/integration" "$host_tmp/tests/"
docker cp "$fixture_id:/app/pyproject.toml" "$host_tmp/"
docker cp \
  "$fixture_id:/opt/venv/lib/python3.13/site-packages/_pytest" \
  "$host_tmp/deps/"

for package in pytest py pluggy iniconfig pygments; do
  dist_info="$(docker run --rm --entrypoint python "$test_image" -c \
    "from importlib.metadata import distribution; print(distribution('$package')._path.name)")"
  docker cp \
    "$fixture_id:/opt/venv/lib/python3.13/site-packages/$package" \
    "$host_tmp/deps/"
  docker cp \
    "$fixture_id:/opt/venv/lib/python3.13/site-packages/$dist_info" \
    "$host_tmp/deps/"
done

chmod -R a+rX "$host_tmp"
head_tmp="$(docker exec --user 999:10001 "$head_id" mktemp -d /tmp/graphfoundry-phase01.XXXXXX)"
docker exec --user 999:10001 "$head_id" mkdir -p "$head_tmp/deps" "$head_tmp/tests"
docker cp "$host_tmp/deps/." "$head_id:$head_tmp/deps/"
docker cp "$host_tmp/tests/." "$head_id:$head_tmp/tests/"
docker cp "$host_tmp/pyproject.toml" "$head_id:$head_tmp/pyproject.toml"

exec_args=(
  docker exec
  --user 999:10001
  --workdir /app
  --env "PYTHONPATH=$head_tmp/deps"
  --env "GF_RAY_ADDRESS=${GF_RAY_ADDRESS:-127.0.0.1:6379}"
  --env "GF_EXPECTED_WORKERS=${GF_EXPECTED_WORKERS:-2}"
)
if [[ "${GF_ENABLE_FAULT_TESTS:-0}" == "1" ]]; then
  exec_args+=(--env GF_ENABLE_FAULT_TESTS=1)
fi
exec_args+=("$head_id" python -m pytest -p no:cacheprovider -c "$head_tmp/pyproject.toml")
"${exec_args[@]}" "$head_tmp/tests/integration" "$@"
