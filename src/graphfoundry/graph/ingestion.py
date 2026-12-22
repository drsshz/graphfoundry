"""Load a manifested OpenAlex Parquet graph into Neo4j in bounded transactions."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, cast

import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
from neo4j import Driver, GraphDatabase, ManagedTransaction

from graphfoundry.config import Neo4jSettings, load_settings
from graphfoundry.datasets.openalex import manifest_path, s3_filesystem

NODE_LABELS = (
    "Paper",
    "Author",
    "Authorship",
    "Institution",
    "Topic",
    "Venue",
    "Country",
    "Funder",
)
RELATIONSHIP_TYPES = (
    "CITES",
    "HAS_AUTHORSHIP",
    "BY_AUTHOR",
    "AFFILIATED_WITH",
    "HAS_TOPIC",
    "PUBLISHED_IN",
    "FUNDED_BY",
    "IN_COUNTRY",
)

NODE_CONSTRAINT = """
CREATE CONSTRAINT graphfoundry_entity_id IF NOT EXISTS
FOR (n:Entity) REQUIRE n.id IS UNIQUE
"""

RECOMMENDATIONS_QUERY = """
MATCH (seed:Paper {id: $paper_id})-[:CITES]->(shared:Paper)<-[:CITES]-(candidate:Paper)
WHERE candidate.id <> seed.id
  AND candidate.title IS NOT NULL
  AND trim(candidate.title) <> ''
  AND coalesce(candidate.is_placeholder, false) = false
WITH candidate, collect(DISTINCT shared.id) AS shared_reference_ids
RETURN candidate.id AS paper_id,
       candidate.title AS title,
       size(shared_reference_ids) AS shared_references,
       shared_reference_ids
ORDER BY shared_references DESC, paper_id ASC
LIMIT $limit
"""


def _validate_record(record: dict[str, Any], record_type: str) -> dict[str, Any]:
    if record.get("record_type") != record_type:
        raise ValueError(f"Expected a {record_type} record.")
    key = record.get("record_key")
    if not isinstance(key, str) or not key:
        raise ValueError("Every graph record must have a non-empty record_key.")
    properties_raw = record.get("properties_json")
    try:
        properties = json.loads(properties_raw) if isinstance(properties_raw, str) else None
    except json.JSONDecodeError as error:
        raise ValueError("Graph record properties_json must contain a JSON object.") from error
    if not isinstance(properties, dict):
        raise ValueError("Graph record properties_json must contain a JSON object.")

    result = dict(record)
    result["properties_json"] = properties_raw
    result["properties"] = _neo4j_properties(properties)
    if record_type == "node":
        if record.get("entity_type") not in NODE_LABELS:
            raise ValueError("Graph node has an unsupported entity_type.")
        if not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError("Graph nodes must have a non-empty id.")
    else:
        if record.get("relationship_type") not in RELATIONSHIP_TYPES:
            raise ValueError("Graph record has an unsupported relationship_type.")
        if not all(
            isinstance(record.get(field), str) and record[field]
            for field in ("source_id", "target_id")
        ):
            raise ValueError("Graph relationships must have source_id and target_id.")
    return result


def _neo4j_properties(properties: dict[str, Any]) -> dict[str, Any]:
    """Keep primitive properties native and encode complex values without data loss."""
    result: dict[str, Any] = {}
    for name, value in properties.items():
        if value is None:
            continue
        if isinstance(value, dict) or (
            isinstance(value, list)
            and (
                any(isinstance(item, (dict, list)) or item is None for item in value)
                or len({type(item) for item in value}) > 1
            )
        ):
            result[name] = json.dumps(value, sort_keys=True, separators=(",", ":"))
        else:
            result[name] = value
    return result


def _record_batches(
    records: Iterator[dict[str, Any]], *, record_type: str, batch_size: int
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    batches: dict[str, list[dict[str, Any]]] = {}
    for raw_record in records:
        record = _validate_record(raw_record, record_type)
        field = "entity_type" if record_type == "node" else "relationship_type"
        value = cast(str, record[field])
        batch = batches.setdefault(value, [])
        batch.append(record)
        if len(batch) == batch_size:
            yield value, batch
            batches[value] = []
    for value, batch in batches.items():
        if batch:
            yield value, batch


def _parquet_records(filesystem: Any, s3_uri: str, batch_size: int) -> Iterator[dict[str, Any]]:
    bucket, key = manifest_path(s3_uri)
    selector = pa_fs.FileSelector(f"{bucket}/{key}", recursive=True, allow_not_found=True)
    files = sorted(
        info.path
        for info in filesystem.get_file_info(selector)
        if info.type == pa_fs.FileType.File and info.path.endswith(".parquet")
    )
    if not files:
        raise ValueError(f"No Parquet files found at manifested dataset path: {s3_uri}")
    for path in files:
        with filesystem.open_input_file(path) as source:
            parquet_file = pq.ParquetFile(source)
            for batch in parquet_file.iter_batches(batch_size=batch_size):
                yield from cast(list[dict[str, Any]], batch.to_pylist())


def _execute_batch(
    transaction: ManagedTransaction,
    query: str,
    rows: list[dict[str, Any]],
    entity_type: str,
) -> int:
    result = transaction.run(query, rows=rows, entity_type=entity_type)
    record = result.single()
    if record is None:
        return 0
    return int(record["processed"])


def _ingest_nodes(
    driver: Driver, settings: Neo4jSettings, records: Iterator[dict[str, Any]]
) -> int:
    count = 0
    with driver.session(database=settings.database) as session:
        for label, rows in _record_batches(
            records, record_type="node", batch_size=settings.batch_size
        ):
            if label not in NODE_LABELS:
                raise ValueError("Graph node has an unsupported entity_type.")
            query = f"""
            UNWIND $rows AS row
            MERGE (n:Entity {{id: row.id}})
            ON CREATE SET n.entity_type = $entity_type
            WITH n, row WHERE n.entity_type = $entity_type
            SET n:{label}
            SET n += row.properties
            SET n.id = row.id,
                n.record_key = row.record_key,
                n.entity_type = $entity_type,
                n.dataset_version_id = row.dataset_version_id,
                n.source_work_id = row.source_work_id,
                n.source_path = row.source_path,
                n.source_field = row.source_field,
                n.source_properties_json = row.properties_json
            RETURN count(n) AS processed
            """
            processed = session.execute_write(_execute_batch, query, rows, label)
            if processed != len(rows):
                raise ValueError("Graph node IDs must identify one entity type across the dataset.")
            count += processed
    return count


def _ingest_relationships(
    driver: Driver, settings: Neo4jSettings, records: Iterator[dict[str, Any]]
) -> int:
    count = 0
    with driver.session(database=settings.database) as session:
        for relationship_type, rows in _record_batches(
            records, record_type="relationship", batch_size=settings.batch_size
        ):
            if relationship_type not in RELATIONSHIP_TYPES:
                raise ValueError("Graph record has an unsupported relationship_type.")
            query = f"""
            UNWIND $rows AS row
            MATCH (source:Entity {{id: row.source_id}})
            MATCH (target:Entity {{id: row.target_id}})
            MERGE (source)-[r:{relationship_type} {{record_key: row.record_key}}]->(target)
            SET r += row.properties
            SET r.record_key = row.record_key,
                r.source_work_id = row.source_work_id,
                r.dataset_version_id = row.dataset_version_id,
                r.source_path = row.source_path,
                r.source_field = row.source_field,
                r.source_properties_json = row.properties_json
            RETURN count(r) AS processed
            """
            processed = session.execute_write(_execute_batch, query, rows, relationship_type)
            if processed != len(rows):
                raise ValueError("One or more graph relationship endpoints are missing.")
            count += processed
    return count


def ingest_records(
    driver: Driver,
    settings: Neo4jSettings,
    nodes: Iterable[dict[str, Any]],
    relationships: Iterable[dict[str, Any]],
    dataset_version_id: str = "fixture",
) -> tuple[int, int]:
    """Idempotently ingest nodes, then their relationships in bounded batches."""
    with driver.session(database=settings.database) as session:
        session.run(NODE_CONSTRAINT).consume()

    def versioned(records: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for record in records:
            yield {**record, "dataset_version_id": dataset_version_id}

    node_count = _ingest_nodes(driver, settings, versioned(nodes))
    relationship_count = _ingest_relationships(driver, settings, versioned(relationships))
    return node_count, relationship_count


def create_driver(settings: Neo4jSettings | None = None) -> Driver:
    """Create a driver from typed settings without exposing the configured secret."""
    resolved = settings or load_settings().neo4j
    if resolved.password is None or not resolved.password.get_secret_value():
        raise ValueError("Set GF_NEO4J__PASSWORD before connecting to Neo4j.")
    return GraphDatabase.driver(
        resolved.uri,
        auth=(resolved.username, resolved.password.get_secret_value()),
        max_transaction_retry_time=resolved.retry_window_seconds,
    )


def _read_manifest(filesystem: Any, uri: str) -> dict[str, Any]:
    bucket, key = manifest_path(uri)
    with filesystem.open_input_file(f"{bucket}/{key}") as source:
        manifest = json.loads(source.read())
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("outputs"), dict)
        or not isinstance(manifest.get("dataset_version"), str)
    ):
        raise ValueError(
            "Graph dataset manifest must contain a dataset_version and outputs object."
        )
    outputs = cast(dict[str, Any], manifest["outputs"])
    for name in ("source_nodes", "placeholder_nodes", "relationships"):
        if not isinstance(outputs.get(name), str) or not outputs[name].startswith("s3://"):
            raise ValueError(f"Graph dataset manifest is missing output path {name}.")
    return manifest


def ingest_manifest(manifest_uri: str, settings: Neo4jSettings | None = None) -> dict[str, Any]:
    """Ingest citation-complete manifest outputs without collecting a dataset in memory."""
    resolved = settings or load_settings().neo4j
    filesystem = s3_filesystem()
    manifest = _read_manifest(filesystem, manifest_uri)
    outputs = cast(dict[str, str], manifest["outputs"])
    driver = create_driver(resolved)
    started = time.monotonic()
    try:
        nodes, relationships = ingest_records(
            driver,
            resolved,
            (
                record
                for uri in (outputs["source_nodes"], outputs["placeholder_nodes"])
                for record in _parquet_records(filesystem, uri, resolved.batch_size)
            ),
            _parquet_records(filesystem, outputs["relationships"], resolved.batch_size),
            dataset_version_id=cast(str, manifest["dataset_version"]),
        )
        return {
            "dataset_version": manifest.get("dataset_version"),
            "manifest_uri": manifest_uri,
            "nodes_processed": nodes,
            "relationships_processed": relationships,
            "duration_seconds": time.monotonic() - started,
        }
    finally:
        driver.close()


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-uri", required=True, help="Immutable S3 graph manifest URI")
    options = parser.parse_args(arguments)
    print(json.dumps(ingest_manifest(options.manifest_uri), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
