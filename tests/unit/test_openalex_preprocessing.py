"""Small fixtures for streaming OpenAlex graph extraction."""

# trunk-ignore-all(bandit/B101): Assertions check deterministic extraction behavior.
# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
import pytest

from graphfoundry.datasets.preprocessing import (
    OUTPUT_BATCH_ROWS,
    RECORD_SCHEMA,
    assign_hash_partition,
    deduplicate_lazy_frame,
    extract_batches,
    partition_for_key,
    sink_parquet_with_schema,
)

pq_api: Any = pq


def test_extract_batches_streams_source_graph_records_for_many_authors() -> None:
    work = {
        "id": "https://openalex.org/W1",
        "title": "Distributed graph processing",
        "publication_year": 2026,
        "authorships": [
            {
                "author_position": "first" if index == 0 else "middle",
                "author": {
                    "id": f"https://openalex.org/A{index}",
                    "display_name": f"Author {index}",
                },
                "institutions": (
                    [{"id": "https://openalex.org/I1", "country_code": "US"}] if index == 0 else []
                ),
            }
            for index in range(150)
        ],
        "topics": [{"id": "https://openalex.org/T1", "score": 0.9}],
        "primary_location": {
            "source": {"id": "https://openalex.org/S1", "display_name": "Example Journal"}
        },
        "funders": [{"id": "https://openalex.org/F1", "display_name": "Example Funder"}],
        "referenced_works": ["https://openalex.org/W2"],
    }
    input_batch = pa.table(
        {
            "text": [json.dumps(work)],
            "path": ["graphfoundry-datasets/openalex/focal.jsonl"],
        }
    )

    output_batches = list(extract_batches(input_batch))
    records = [row for batch in output_batches for row in batch.to_pylist()]

    assert [batch.num_rows for batch in output_batches] == [OUTPUT_BATCH_ROWS, 100]
    assert len(records) == 612
    assert {row["record_type"] for row in records} == {"node", "relationship"}
    assert {row["entity_type"] for row in records if row["record_type"] == "node"} == {
        "Paper",
        "Author",
        "Authorship",
        "Institution",
        "Country",
        "Topic",
        "Venue",
        "Funder",
    }
    relationship_types = {
        row["relationship_type"] for row in records if row["record_type"] == "relationship"
    }
    assert relationship_types == {
        "HAS_AUTHORSHIP",
        "BY_AUTHOR",
        "AFFILIATED_WITH",
        "IN_COUNTRY",
        "HAS_TOPIC",
        "PUBLISHED_IN",
        "FUNDED_BY",
        "CITES",
    }
    assert "COAUTHORED_WITH" not in relationship_types
    assert all(row["source_path"].endswith("focal.jsonl") for row in records)


def test_extract_batches_rejects_malformed_json_without_echoing_input() -> None:
    batch = pa.table({"text": ["{secret payload"], "path": ["snapshot.jsonl"]})

    with pytest.raises(ValueError, match="Invalid JSON") as error:
        list(extract_batches(batch))

    assert "secret payload" not in str(error.value)


def test_hash_partition_and_lazy_dedup_selects_complete_record(tmp_path: Path) -> None:
    candidates = [
        {
            "record_type": "node",
            "record_key": "node:Author:A1",
            "entity_type": "Author",
            "relationship_type": None,
            "id": "https://openalex.org/A1",
            "source_id": None,
            "target_id": None,
            "source_work_id": "https://openalex.org/W1",
            "source_path": "focal.jsonl",
            "source_field": None,
            "properties_json": '{"display_name":"Zed","orcid":null}',
        },
        {
            "record_type": "node",
            "record_key": "node:Author:A1",
            "entity_type": "Author",
            "relationship_type": None,
            "id": "https://openalex.org/A1",
            "source_id": None,
            "target_id": None,
            "source_work_id": "https://openalex.org/W2",
            "source_path": "citation-context.jsonl",
            "source_field": None,
            "properties_json": '{"display_name":"Alice","orcid":"0000-0001"}',
        },
    ]
    import polars as pl

    table = cast(Any, pa).Table.from_pylist(candidates, schema=RECORD_SCHEMA)
    input_path = tmp_path / "duplicate-records.parquet"
    output_path = tmp_path / "deduplicated.parquet"
    pq_api.write_table(table, input_path)
    deduplicated = deduplicate_lazy_frame(pl.scan_parquet(input_path))
    physical_plan = deduplicated.show_graph(
        show=False,
        raw_output=True,
        engine="streaming",
        plan_stage="physical",
    )
    sink_parquet_with_schema(
        deduplicated,
        cast(Any, pa_fs).LocalFileSystem(),
        str(output_path),
    )
    forward = pl.read_parquet(output_path).to_dicts()[0]

    pq_api.write_table(table.take(cast(Any, pa).array([1, 0])), input_path)
    reverse = (
        deduplicate_lazy_frame(pl.scan_parquet(input_path))
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    partitioned = assign_hash_partition(table, 32)

    assert partition_for_key(cast(str, candidates[0]["record_key"]), 32) == partition_for_key(
        cast(str, candidates[1]["record_key"]), 32
    )
    assert cast(list[int], partitioned.column("partition_id").to_pylist()) == [
        partition_for_key(cast(str, row["record_key"]), 32) for row in candidates
    ]
    assert forward == reverse
    assert forward in candidates
    assert forward["source_work_id"] == "https://openalex.org/W2"
    assert forward["properties_json"] == '{"display_name":"Alice","orcid":"0000-0001"}'
    assert tuple(pl.read_parquet(output_path).columns) == tuple(RECORD_SCHEMA.names)
    assert pq_api.ParquetFile(output_path).schema_arrow.equals(RECORD_SCHEMA)
    assert physical_plan and "SCAN" in physical_plan.upper()
