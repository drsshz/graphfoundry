"""Boundary validation for the OpenAlex-to-Neo4j record mapping."""

# trunk-ignore-all(bandit/B101): Assertions verify graph record contracts.

from __future__ import annotations

import json
from typing import cast

import pytest
from neo4j import Driver

from graphfoundry.graph.ingestion import _neo4j_properties, _record_batches, _validate_record
from graphfoundry.graph.retrieval import recommend_shared_reference_papers


def _node(identifier: str, properties: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "record_type": "node",
        "record_key": f"node:Paper:{identifier}",
        "entity_type": "Paper",
        "id": identifier,
        "properties_json": json.dumps(properties or {}),
    }


def test_maps_placeholder_and_nested_source_properties_without_loss() -> None:
    properties = {
        "is_placeholder": True,
        "metadata_available": False,
        "domain": {"id": "D1", "display_name": "AI"},
        "institution_ids": ["I1", "I2"],
        "title": None,
    }
    row = _validate_record(_node("W1", properties), "node")

    assert row["properties"] == {
        "is_placeholder": True,
        "metadata_available": False,
        "domain": '{"display_name":"AI","id":"D1"}',
        "institution_ids": ["I1", "I2"],
    }
    assert json.loads(row["properties_json"]) == properties


def test_batches_are_bounded_and_keep_entity_types_separate() -> None:
    rows = [_node("W1"), _node("W2"), {**_node("A1"), "entity_type": "Author"}]

    batches = list(_record_batches(iter(rows), record_type="node", batch_size=1))

    assert [(label, len(batch)) for label, batch in batches] == [
        ("Paper", 1),
        ("Paper", 1),
        ("Author", 1),
    ]


@pytest.mark.parametrize(
    "record, message",
    [
        (
            {
                "record_type": "node",
                "record_key": "node:Paper:W1",
                "id": "W1",
                "entity_type": "Fake",
                "properties_json": "{}",
            },
            "unsupported entity_type",
        ),
        (
            {
                "record_type": "node",
                "record_key": "node:Paper:W1",
                "id": "W1",
                "entity_type": "Paper",
                "properties_json": "[]",
            },
            "JSON object",
        ),
        (
            {
                "record_type": "relationship",
                "record_key": "r1",
                "relationship_type": "CITES",
                "source_id": "W1",
                "target_id": "W2",
                "properties_json": "{}",
            },
            "Expected a node",
        ),
    ],
)
def test_rejects_malformed_or_unsupported_graph_records(
    record: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_record(record, "node")


def test_serializes_mixed_and_nested_lists_for_neo4j_properties() -> None:
    values = {"mixed": ["x", 1], "nested": [["x"], ["y"]]}

    assert _neo4j_properties(values) == {
        "mixed": '["x",1]',
        "nested": '[["x"],["y"]]',
    }


@pytest.mark.parametrize(("paper_id", "limit"), [(" ", 3), ("W1", 0), ("W1", 4)])
def test_retrieval_rejects_empty_seed_or_invalid_result_limit(paper_id: str, limit: int) -> None:
    with pytest.raises(ValueError):
        recommend_shared_reference_papers(cast(Driver, None), paper_id, limit)
