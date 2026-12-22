#!/usr/bin/env bash
set -euo pipefail

docker compose up -d --no-deps --wait --wait-timeout 60 object-storage
printf 'fs.configure -locationPrefix=/buckets/ -volumeGrowthCount=1 -apply\n' \
  | docker compose exec -T object-storage weed shell -master=localhost:9333
