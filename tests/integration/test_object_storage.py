"""Anonymous SeaweedFS S3 interoperability and restart persistence test."""

# pyright: reportMissingTypeStubs=false
# trunk-ignore-all(bandit/B101): Pytest assertions verify byte integrity and round-trip behavior.

from __future__ import annotations

import hashlib
import io
import os
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyarrow import fs

from graphfoundry.config import load_settings

pytestmark = pytest.mark.storage

# PyArrow exposes no typing stubs; keep its dynamic API at this integration boundary.
pa_api: Any = pa
pq_api: Any = pq
fs_api: Any = fs


def test_anonymous_parquet_round_trip_and_restart_persistence() -> None:
    app_settings = load_settings()
    settings = app_settings.object_storage
    endpoint = settings.endpoint_url
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    filesystem = fs_api.S3FileSystem(
        anonymous=True,
        endpoint_override=f"{endpoint.host}:{port}",
        scheme=endpoint.scheme,
        region=settings.region,
        force_virtual_addressing=settings.force_virtual_addressing,
        allow_bucket_creation=True,
        allow_bucket_deletion=True,
    )
    bucket = os.environ["GF_STORAGE_TEST_BUCKET"]
    key = f"{bucket}/sample.parquet"
    phase = os.environ["GF_STORAGE_TEST_PHASE"]
    table = pa_api.table({"step": [1, 2, 3], "label": ["ray", "seaweed", "parquet"]})

    if phase == "seed":
        filesystem.create_dir(bucket)
        original_stream = io.BytesIO()
        pq_api.write_table(table, original_stream)
        original = original_stream.getvalue()
        with filesystem.open_output_stream(key) as output:
            output.write(original)
        with filesystem.open_input_file(key) as source:
            downloaded = source.read()
        assert downloaded == original
        assert pq_api.read_table(io.BytesIO(downloaded)).equals(table)

        print(f"GF_STORAGE_PARQUET_SHA256={hashlib.sha256(original).hexdigest()}")
        return

    if phase != "verify":
        pytest.fail("GF_STORAGE_TEST_PHASE must be seed or verify.")

    with filesystem.open_input_file(key) as source:
        downloaded = source.read()
    expected_hash = os.environ["GF_STORAGE_TEST_EXPECTED_SHA256"]
    assert hashlib.sha256(downloaded).hexdigest() == expected_hash
    assert pq_api.read_table(io.BytesIO(downloaded)).equals(table)
    filesystem.delete_dir(bucket)
