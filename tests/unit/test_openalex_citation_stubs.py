"""Small fixtures for deterministic reference-only Paper placeholders."""

# trunk-ignore-all(bandit/B101): Assertions are the acceptance conditions for this fixture.
# pyright: reportMissingTypeStubs=false

from __future__ import annotations

from typing import Any

import polars as pl
import pyarrow as pa

from graphfoundry.datasets.citation_stubs import (
    PLACEHOLDER_PROPERTIES,
    build_stub_nodes,
    classify_relationships,
)
from graphfoundry.datasets.preprocessing import RECORD_SCHEMA


def _candidate_table(rows: list[dict[str, str]]) -> Any:  # noqa: ANN401 # PyArrow tables lack stubs.
    return pa_api.Table.from_pylist(
        rows,
        schema=pa_api.schema(
            [
                ("target_id", pa_api.string()),
                ("source_work_id", pa_api.string()),
                ("source_path", pa_api.string()),
                ("source_field", pa_api.string()),
            ]
        ),
    )


pa_api: Any = pa
pl_api: Any = pl


def test_stub_nodes_are_unique_deterministic_and_keep_complete_provenance() -> None:
    candidates = [
        {
            "target_id": "https://openalex.org/W900",
            "source_work_id": "https://openalex.org/W2",
            "source_path": "context.jsonl",
            "source_field": "referenced_works",
        },
        {
            "target_id": "https://openalex.org/W900",
            "source_work_id": "https://openalex.org/W1",
            "source_path": "focal.jsonl",
            "source_field": "referenced_works",
        },
        {
            "target_id": "https://openalex.org/W901",
            "source_work_id": "https://openalex.org/W3",
            "source_path": "context.jsonl",
            "source_field": "referenced_works",
        },
    ]

    def output(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
        return (
            build_stub_nodes(pl_api.from_arrow(_candidate_table(rows)).lazy())
            .collect(engine="streaming")
            .to_dicts()
        )

    result = output(candidates)
    assert result == output(list(reversed(candidates)))
    assert [row["id"] for row in result] == [
        "https://openalex.org/W900",
        "https://openalex.org/W901",
    ]
    assert result[0]["record_key"] == "node:Paper:https://openalex.org/W900"
    assert result[0]["source_work_id"] == "https://openalex.org/W1"
    assert result[0]["source_path"] == "focal.jsonl"
    assert result[0]["source_field"] == "referenced_works"
    assert result[0]["entity_type"] == "Paper"
    assert result[0]["properties_json"] == PLACEHOLDER_PROPERTIES
    assert pl_api.DataFrame(result).columns == RECORD_SCHEMA.names


def test_endpoint_classification_counts_external_citations_and_both_missing_ends() -> None:
    records = [
        {
            "record_type": "relationship",
            "record_key": "internal",
            "relationship_type": "CITES",
            "source_id": "W1",
            "target_id": "W2",
        },
        {
            "record_type": "relationship",
            "record_key": "external",
            "relationship_type": "CITES",
            "source_id": "W1",
            "target_id": "W3",
        },
        {
            "record_type": "relationship",
            "record_key": "both-missing",
            "relationship_type": "CITES",
            "source_id": "W8",
            "target_id": "W9",
        },
        {
            "record_type": "relationship",
            "record_key": "missing-target",
            "relationship_type": "HAS_TOPIC",
            "source_id": "W1",
            "target_id": "T9",
        },
    ]
    full_records = [
        {
            "record_type": row["record_type"],
            "record_key": row["record_key"],
            "entity_type": None,
            "relationship_type": row["relationship_type"],
            "id": None,
            "source_id": row["source_id"],
            "target_id": row["target_id"],
            "source_work_id": "W1",
            "source_path": "fixture.jsonl",
            "source_field": "fixture",
            "properties_json": "{}",
        }
        for row in records
    ]
    relationship_rows = pl_api.from_arrow(
        pa_api.Table.from_pylist(full_records, schema=RECORD_SCHEMA)
    ).lazy()
    nodes = pl_api.DataFrame({"node_id": ["W1", "W2"]}).lazy()

    valid, external, issues = classify_relationships(relationship_rows, nodes)

    assert valid.select("record_key").collect().to_series().to_list() == ["internal"]
    assert external.select("record_key").collect().to_series().to_list() == ["external"]
    assert set(issues.select("record_key", "missing_endpoint").collect().rows()) == {
        ("both-missing", "source"),
        ("both-missing", "target"),
        ("missing-target", "target"),
    }
