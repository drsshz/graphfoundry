"""Small graph fixtures for endpoint integrity classification."""

# trunk-ignore-all(bandit/B101): Assertions verify graph integrity classifications.
# pyright: reportMissingTypeStubs=false

from __future__ import annotations

from typing import Any, cast

import polars as pl
import pyarrow as pa

from graphfoundry.datasets.integrity import classify_relationships
from graphfoundry.datasets.preprocessing import RECORD_SCHEMA


def _record(
    record_type: str,
    record_key: str,
    relationship_type: str | None = None,
    source_id: str | None = None,
    target_id: str | None = None,
    identifier: str | None = None,
) -> dict[str, str | None]:
    return {
        "record_type": record_type,
        "record_key": record_key,
        "entity_type": "Paper" if record_type == "node" else None,
        "relationship_type": relationship_type,
        "id": identifier,
        "source_id": source_id,
        "target_id": target_id,
        "source_work_id": "W1",
        "source_path": "fixture.jsonl",
        "source_field": "fixture",
        "properties_json": "{}",
    }


def test_classifies_internal_external_and_unexpected_endpoints() -> None:
    records = [
        _record("node", "node:Paper:W1", identifier="W1"),
        _record("node", "node:Paper:W2", identifier="W2"),
        _record("relationship", "cite:internal", "CITES", "W1", "W2"),
        _record("relationship", "cite:external", "CITES", "W1", "W3"),
        _record("relationship", "cite:missing-source", "CITES", "W9", "W2"),
        _record("relationship", "cite:missing-both", "CITES", "W9", "W10"),
        _record("relationship", "author:missing-target", "BY_AUTHOR", "W1", "A9"),
        _record("relationship", "topic:missing-source", "HAS_TOPIC", "W9", "W2"),
        _record("relationship", "authorship:valid", "HAS_AUTHORSHIP", "W1", "W2"),
    ]
    source = cast(Any, pa).Table.from_pylist(records, schema=RECORD_SCHEMA)
    pl_api: Any = pl
    relationships = (
        pl_api.from_arrow(source).lazy().filter(pl_api.col("record_type") == "relationship")
    )
    node_index = pl_api.DataFrame({"node_id": ["W1", "W2"]}).lazy()

    valid, external, issues = classify_relationships(relationships, node_index)

    valid_keys = set(valid.select("record_key").collect(engine="streaming").to_series().to_list())
    external_keys = set(
        external.select("record_key").collect(engine="streaming").to_series().to_list()
    )
    issue_rows = (
        issues.select("record_key", "missing_endpoint", "missing_node_id")
        .collect(engine="streaming")
        .to_dicts()
    )

    assert valid_keys == {"cite:internal", "authorship:valid"}
    assert external_keys == {"cite:external"}
    assert {
        (row["record_key"], row["missing_endpoint"], row["missing_node_id"]) for row in issue_rows
    } == {
        ("cite:missing-source", "source", "W9"),
        ("cite:missing-both", "source", "W9"),
        ("cite:missing-both", "target", "W10"),
        ("author:missing-target", "target", "A9"),
        ("topic:missing-source", "source", "W9"),
    }
