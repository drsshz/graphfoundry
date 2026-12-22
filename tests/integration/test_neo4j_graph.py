"""Neo4j graph ingestion and read-only retrieval acceptance."""

# trunk-ignore-all(bandit/B101): Assertions verify the integration contract.

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from neo4j import Driver, GraphDatabase

from graphfoundry.config import Neo4jSettings, load_settings
from graphfoundry.datasets.openalex import manifest_path, s3_filesystem
from graphfoundry.graph.ingestion import ingest_records
from graphfoundry.graph.retrieval import recommend_shared_reference_papers

pytestmark = [pytest.mark.integration]


@pytest.fixture
def neo4j_driver() -> Iterator[tuple[Driver, Neo4jSettings]]:
    settings = load_settings().neo4j
    if settings.password is None or not settings.password.get_secret_value():
        pytest.skip("Set GF_NEO4J__PASSWORD to run Neo4j integration tests.")
    driver = GraphDatabase.driver(
        settings.uri,
        auth=(settings.username, settings.password.get_secret_value()),
        max_transaction_retry_time=settings.retry_window_seconds,
    )
    driver.verify_connectivity()
    try:
        yield driver, settings
    finally:
        driver.close()


def _record(
    prefix: str,
    record_type: str,
    identifier: str,
    *,
    relationship_type: str | None = None,
    source_id: str | None = None,
    target_id: str | None = None,
    properties: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "record_type": record_type,
        "record_key": f"{prefix}:{record_type}:{relationship_type or 'Paper'}:{identifier}",
        "entity_type": "Paper" if record_type == "node" else None,
        "relationship_type": relationship_type,
        "id": identifier if record_type == "node" else None,
        "source_id": source_id,
        "target_id": target_id,
        "source_work_id": source_id,
        "source_path": "fixture.jsonl",
        "source_field": "fixture",
        "properties_json": json.dumps(properties or {}),
    }


def test_ingestion_is_idempotent_and_retrieval_ranks_titled_papers(
    neo4j_driver: tuple[Driver, Neo4jSettings],
) -> None:
    driver, settings = neo4j_driver
    prefix = f"gf-test-{uuid.uuid4().hex}"
    seed, ref1, ref2, best, next_best, placeholder = (
        f"{prefix}-{name}" for name in ("seed", "ref1", "ref2", "best", "next", "stub")
    )
    nodes = [
        _record(prefix, "node", seed, properties={"title": "Seed paper"}),
        _record(prefix, "node", ref1, properties={"title": "Reference one"}),
        _record(prefix, "node", ref2, properties={"title": "Reference two"}),
        _record(prefix, "node", best, properties={"title": "Two shared references"}),
        _record(prefix, "node", next_best, properties={"title": "One shared reference"}),
        _record(
            prefix,
            "node",
            placeholder,
            properties={"is_placeholder": True, "metadata_available": False},
        ),
    ]
    relationships = [
        _record(
            prefix,
            "relationship",
            f"{source}-{target}",
            relationship_type="CITES",
            source_id=source,
            target_id=target,
        )
        for source, target in (
            (seed, ref1),
            (seed, ref2),
            (best, ref1),
            (best, ref2),
            (next_best, ref1),
            (placeholder, ref1),
        )
    ]

    try:
        first_counts = ingest_records(driver, settings, nodes, relationships)
        second_counts = ingest_records(driver, settings, nodes, relationships)

        assert first_counts == (6, 6)
        assert second_counts == first_counts
        records, _, _ = driver.execute_query(
            "MATCH (n:Entity) WHERE n.id STARTS WITH $prefix RETURN count(n) AS count",
            prefix=f"{prefix}-",
            database_=settings.database,
        )
        assert records[0]["count"] == 6
        stub, _, _ = driver.execute_query(
            "MATCH (n:Paper {id: $paper_id}) RETURN n.is_placeholder AS placeholder, n.title AS title",
            paper_id=placeholder,
            database_=settings.database,
        )
        assert stub[0]["placeholder"] is True
        assert stub[0]["title"] is None

        recommendations = recommend_shared_reference_papers(driver, seed)
        assert [row["paper_id"] for row in recommendations] == [best, next_best]
        assert [row["shared_references"] for row in recommendations] == [2, 1]
        assert all(placeholder not in row["shared_reference_ids"] for row in recommendations)
    finally:
        driver.execute_query(
            "MATCH (n:Entity) WHERE n.id STARTS WITH $prefix DETACH DELETE n",
            prefix=f"{prefix}-",
            database_=settings.database,
        )


def test_e26_counts_survive_neo4j_container_recreation(
    neo4j_driver: tuple[Driver, Neo4jSettings],
) -> None:
    manifest_uri = os.environ.get("GF_NEO4J_TEST_MANIFEST_URI")
    if not manifest_uri:
        pytest.skip(
            "Set GF_NEO4J_TEST_MANIFEST_URI after importing the "
            "citation-complete snapshot to verify persisted counts."
        )
    driver, settings = neo4j_driver
    bucket, key = manifest_path(manifest_uri)
    with s3_filesystem().open_input_file(f"{bucket}/{key}") as source:
        manifest = json.loads(source.read())
    version = manifest["dataset_version"]
    expected_nodes = manifest["integrity"]["curated_node_records"]
    expected_relationships = manifest["integrity"]["curated_relationship_records"]

    nodes, _, _ = driver.execute_query(
        "MATCH (n:Entity) WHERE n.dataset_version_id = $version RETURN count(n) AS count",
        version=version,
        database_=settings.database,
    )
    relationships, _, _ = driver.execute_query(
        "MATCH ()-[r]->() WHERE r.dataset_version_id = $version RETURN count(r) AS count",
        version=version,
        database_=settings.database,
    )
    placeholders, _, _ = driver.execute_query(
        "MATCH (n:Paper) WHERE n.dataset_version_id = $version AND n.is_placeholder = true "
        "RETURN count(n) AS count",
        version=version,
        database_=settings.database,
    )
    citations, _, _ = driver.execute_query(
        "MATCH ()-[r:CITES]->() WHERE r.dataset_version_id = $version RETURN count(r) AS count",
        version=version,
        database_=settings.database,
    )
    relationship_types, _, _ = driver.execute_query(
        "MATCH ()-[r]->() WHERE r.dataset_version_id = $version "
        "RETURN type(r) AS type, count(r) AS count",
        version=version,
        database_=settings.database,
    )

    assert nodes[0]["count"] == expected_nodes == 301_607
    assert relationships[0]["count"] == expected_relationships == 547_319
    assert placeholders[0]["count"] == manifest["integrity"]["placeholder_node_records"] == 198_219
    assert citations[0]["count"] == manifest["integrity"]["citation_relationships"] == 356_616
    assert {row["type"]: row["count"] for row in relationship_types} == manifest["integrity"][
        "curated_relationship_type_counts"
    ]
