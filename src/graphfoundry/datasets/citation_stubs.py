"""Add reference-only Paper placeholders to a deduplicated OpenAlex graph."""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
import ray

from graphfoundry.config import load_settings
from graphfoundry.datasets.openalex import (
    SnapshotFileInfo,
    SnapshotFileSystem,
    s3_filesystem,
)
from graphfoundry.datasets.preprocessing import (
    DEFAULT_PARTITION_COUNT,
    RECORD_SCHEMA,
    partition_for_key,
    sink_parquet_with_schema,
)

if TYPE_CHECKING:
    import polars as pl

ray_api: Any = ray
ray_data_api: Any = ray.data
pa_api: Any = pa
pa_compute_api: Any = pc
pa_fs_api: Any = pa_fs
pa_parquet_api: Any = pq

CITATION_CANDIDATE_SCHEMA: Any = pa_api.schema(
    [
        ("target_id", pa_api.string()),
        ("source_work_id", pa_api.string()),
        ("source_path", pa_api.string()),
        ("source_field", pa_api.string()),
    ]
)
PLACEHOLDER_PROPERTIES = json.dumps(
    {"is_placeholder": True, "metadata_available": False},
    sort_keys=True,
    separators=(",", ":"),
)
INTEGRITY_ISSUE_SCHEMA: Any = pa_api.schema(
    [
        *RECORD_SCHEMA,
        pa_api.field("missing_endpoint", pa_api.string()),
        pa_api.field("missing_node_id", pa_api.string()),
    ]
)


def build_stub_nodes(candidates: pl.LazyFrame) -> pl.LazyFrame:
    """Select one deterministic citation provenance row per target and make Paper stubs."""
    import polars as pl

    canonical = candidates.sort(
        ["target_id", "source_work_id", "source_path", "source_field"]
    ).unique(subset=["target_id"], keep="first", maintain_order=True)
    return canonical.select(
        [
            pl.lit("node").alias("record_type"),
            pl.concat_str([pl.lit("node:Paper:"), pl.col("target_id")]).alias("record_key"),
            pl.lit("Paper").alias("entity_type"),
            pl.lit(None, dtype=pl.String).alias("relationship_type"),
            pl.col("target_id").alias("id"),
            pl.lit(None, dtype=pl.String).alias("source_id"),
            pl.lit(None, dtype=pl.String).alias("target_id"),
            pl.col("source_work_id"),
            pl.col("source_path"),
            pl.col("source_field"),
            pl.lit(PLACEHOLDER_PROPERTIES).alias("properties_json"),
        ]
    ).select(RECORD_SCHEMA.names)


def select_node_identities(batch: Any) -> Any:  # noqa: ANN401 # Ray supplies Arrow batches.
    """Keep node IDs and entity labels for a compact identity index and Work count."""
    is_node = pa_compute_api.equal(batch.column("record_type"), "node")
    return (
        batch.filter(is_node)
        .select(["id", "entity_type"])
        .rename_columns(["node_id", "entity_type"])
    )


def assign_target_partition(
    batch: Any,  # noqa: ANN401 # Ray supplies Arrow batches.
    partition_count: int,
) -> Any:  # noqa: ANN401 # Keep the Ray Data boundary in Arrow.
    """Send identical missing Paper IDs to the same deterministic output partition."""
    target_ids = cast(list[str], batch.column("target_id").to_pylist())
    partition_ids = [
        partition_for_key(f"node:Paper:{target_id}", partition_count) for target_id in target_ids
    ]
    return batch.append_column("partition_id", pa_api.array(partition_ids, type=pa_api.int32()))


def classify_relationships(
    relationships: Any,  # noqa: ANN401 # Polars LazyFrames are a processing boundary.
    node_identity_index: Any,  # noqa: ANN401 # Polars LazyFrames are a processing boundary.
) -> tuple[Any, Any, Any]:  # noqa: ANN401 # Return lazy query plans.
    """Split valid relationships, external citation targets, and endpoint issues."""
    import polars as pl

    nodes = node_identity_index.select(pl.col("node_id").alias("_node_id"))
    source_valid = relationships.join(nodes, left_on="source_id", right_on="_node_id", how="semi")
    valid = source_valid.join(nodes, left_on="target_id", right_on="_node_id", how="semi")
    missing_target = relationships.join(nodes, left_on="target_id", right_on="_node_id", how="anti")
    external = missing_target.filter(pl.col("relationship_type") == "CITES").join(
        nodes, left_on="source_id", right_on="_node_id", how="semi"
    )
    missing_source = relationships.join(
        nodes, left_on="source_id", right_on="_node_id", how="anti"
    ).with_columns(
        pl.lit("source").alias("missing_endpoint"),
        pl.col("source_id").alias("missing_node_id"),
    )
    unexpected_target = pl.concat(
        [
            missing_target.filter(pl.col("relationship_type") != "CITES"),
            missing_target.filter(pl.col("relationship_type") == "CITES").join(
                nodes, left_on="source_id", right_on="_node_id", how="anti"
            ),
        ],
        how="vertical",
    ).with_columns(
        pl.lit("target").alias("missing_endpoint"),
        pl.col("target_id").alias("missing_node_id"),
    )
    issues = pl.concat([missing_source, unexpected_target], how="vertical").select(
        [*RECORD_SCHEMA.names, "missing_endpoint", "missing_node_id"]
    )
    return valid, external, issues


def _polars_s3_storage_options() -> dict[str, str]:
    settings = load_settings().object_storage
    options = {
        "aws_endpoint_url": str(settings.endpoint_url),
        "aws_region": settings.region,
        "aws_skip_signature": "true",
        "aws_virtual_hosted_style_request": str(settings.force_virtual_addressing).lower(),
    }
    if settings.endpoint_url.scheme == "http":
        options["aws_allow_http"] = "true"
    return options


def _s3_path(value: str) -> tuple[str, str]:
    if not value.startswith("s3://"):
        raise ValueError("Deduplicated dataset path must use s3://bucket/key.")
    bucket, separator, key = value[5:].partition("/")
    if not separator or not bucket or not key:
        raise ValueError("Deduplicated dataset path must include a bucket and key.")
    return bucket, key


def _parquet_files(filesystem: SnapshotFileSystem, path: str) -> list[str]:
    selector = pa_fs_api.FileSelector(path, recursive=True, allow_not_found=True)
    infos = cast(list[SnapshotFileInfo], filesystem.get_file_info(selector))
    return [
        info.path
        for info in infos
        if info.type == pa_fs_api.FileType.File and info.path.endswith(".parquet")
    ]


def _partitioned_files(files: list[str]) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for path in files:
        for part in PurePosixPath(path).parts:
            if part.startswith("partition_id="):
                partition_id = int(part.partition("=")[2])
                result.setdefault(partition_id, []).append(path)
                break
    return result


def _read_partitioned_files(filesystem: SnapshotFileSystem, path: str) -> dict[int, list[str]]:
    selector = pa_fs_api.FileSelector(path, recursive=True, allow_not_found=True)
    infos = cast(list[SnapshotFileInfo], filesystem.get_file_info(selector))
    files = [
        info.path
        for info in infos
        if info.type == pa_fs_api.FileType.File and info.path.endswith(".parquet")
    ]
    return _partitioned_files(files)


def _count_rows(frame: Any) -> int:  # noqa: ANN401 # Polars LazyFrame boundary.
    import polars as pl

    return int(frame.select(pl.len()).collect(engine="streaming").item())


def _sink_integrity_issues(
    frame: Any,  # noqa: ANN401 # Polars LazyFrame boundary.
    filesystem: SnapshotFileSystem,
    output_file: str,
) -> None:
    with tempfile.TemporaryDirectory(prefix="graphfoundry-integrity-") as temporary_directory:
        temporary_file = Path(temporary_directory) / "issues.parquet"
        frame.sink_parquet(temporary_file, engine="streaming")
        with (
            filesystem.open_output_stream(output_file) as sink,
            pa_parquet_api.ParquetWriter(
                sink, INTEGRITY_ISSUE_SCHEMA, compression="zstd"
            ) as writer,
        ):
            for batch in pa_parquet_api.ParquetFile(temporary_file).iter_batches(batch_size=8192):
                writer.write_table(pa_api.Table.from_batches([batch]).cast(INTEGRITY_ISSUE_SCHEMA))


def _parquet_schema(filesystem: SnapshotFileSystem, path: str) -> Any:  # noqa: ANN401 # PyArrow schema is dynamically typed.
    with filesystem.open_input_file(path) as source:
        return pa_parquet_api.ParquetFile(source).schema_arrow


def _parquet_row_count(filesystem: SnapshotFileSystem, path: str) -> int:
    with filesystem.open_input_file(path) as source:
        return cast(int, pa_parquet_api.ParquetFile(source).metadata.num_rows)


@ray_api.remote(num_cpus=2, max_retries=0)
def _validate_relationship_partition(
    partition_id: int,
    input_files: list[str],
    node_identity_index: Any,  # noqa: ANN401 # Compact Arrow index is distributed by Ray.
    nodes_output: str,
    relationships_output: str,
    issues_output: str,
) -> dict[str, Any]:
    """Retain valid records and report any endpoint gaps in one source hash partition."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    import polars as pl

    pl_api: Any = pl
    started = time.monotonic()
    if pl.thread_pool_size() != 2:
        raise RuntimeError(f"Expected two Polars threads, got {pl.thread_pool_size()}.")
    filesystem = s3_filesystem()
    source = pl.scan_parquet(
        [f"s3://{path}" for path in input_files],
        storage_options=_polars_s3_storage_options(),
    )
    nodes = source.filter(pl.col("record_type") == "node").select(RECORD_SCHEMA.names)
    relationships = source.filter(pl.col("record_type") == "relationship").select(
        RECORD_SCHEMA.names
    )
    node_index = pl_api.from_arrow(node_identity_index).lazy()
    valid, external, issues = classify_relationships(relationships, node_index)

    input_relationship_rows = _count_rows(relationships)
    relationship_type_counts = {
        str(row["relationship_type"]): int(row["len"])
        for row in relationships.group_by("relationship_type")
        .len()
        .collect(engine="streaming")
        .to_dicts()
    }
    curated_relationship_type_counts = {
        str(row["relationship_type"]): int(row["len"])
        for row in valid.group_by("relationship_type").len().collect(engine="streaming").to_dicts()
    }
    external_citation_count = _count_rows(external)
    issue_rows = _count_rows(issues)
    issue_types = (
        {
            str(row["relationship_type"]): int(row["relationship_count"])
            for row in issues.group_by("relationship_type")
            .agg(pl.col("record_key").n_unique().alias("relationship_count"))
            .collect(engine="streaming")
            .to_dicts()
        }
        if issue_rows
        else {}
    )
    valid_citation_count = _count_rows(valid.filter(pl.col("relationship_type") == "CITES"))

    sink_parquet_with_schema(nodes, filesystem, nodes_output)
    sink_parquet_with_schema(valid, filesystem, relationships_output)
    if issue_rows:
        _sink_integrity_issues(issues, filesystem, issues_output)
    if not _parquet_schema(filesystem, nodes_output).equals(RECORD_SCHEMA):
        raise RuntimeError("Curated node output schema differs from the graph record schema.")
    if not _parquet_schema(filesystem, relationships_output).equals(RECORD_SCHEMA):
        raise RuntimeError(
            "Curated relationship output schema differs from the graph record schema."
        )

    output_node_rows = _parquet_row_count(filesystem, nodes_output)
    if output_node_rows != _count_rows(nodes):
        raise RuntimeError("Curated output did not preserve every source node in this partition.")
    output_relationship_rows = _parquet_row_count(filesystem, relationships_output)
    output_citations = _count_rows(
        pl.scan_parquet(
            f"s3://{relationships_output}", storage_options=_polars_s3_storage_options()
        ).filter(pl.col("relationship_type") == "CITES")
    )
    if output_citations != valid_citation_count:
        raise RuntimeError("Curated output did not preserve all valid citations in this partition.")
    return {
        "partition_id": partition_id,
        "input_relationship_rows": input_relationship_rows,
        "relationship_type_counts": relationship_type_counts,
        "curated_relationship_type_counts": curated_relationship_type_counts,
        "node_rows": output_node_rows,
        "relationship_rows": output_relationship_rows,
        "citation_relationships_retained": output_citations,
        "external_citations": external_citation_count,
        "unexpected_missing_endpoints": issue_rows,
        "unexpected_relationships": sum(issue_types.values()),
        "unexpected_relationships_by_type": issue_types,
        "node_bytes": filesystem.get_file_info(nodes_output).size,
        "relationship_bytes": filesystem.get_file_info(relationships_output).size,
        "issue_bytes": filesystem.get_file_info(issues_output).size if issue_rows else 0,
        "duration_seconds": time.monotonic() - started,
        "ray_node_id": ray_api.get_runtime_context().get_node_id(),
        "polars_threads": pl.thread_pool_size(),
    }


def _input_file_details(
    filesystem: SnapshotFileSystem, files: list[str]
) -> list[dict[str, str | int]]:
    details: list[dict[str, str | int]] = []
    for path in sorted(files):
        with filesystem.open_input_file(path) as source:
            row_count = cast(int, pa_parquet_api.ParquetFile(source).metadata.num_rows)
        details.append(
            {
                "uri": f"s3://{path}",
                "rows": row_count,
                "bytes": filesystem.get_file_info(path).size,
            }
        )
    return details


@ray_api.remote(num_cpus=2, max_retries=0)
def _find_missing_citation_targets(
    partition_id: int,
    input_files: list[str],
    node_identity_index: Any,  # noqa: ANN401 # Compact Arrow index is shared through Ray.
) -> dict[str, Any]:
    """Find citation targets absent from the source node set in one input partition."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    import polars as pl

    pl_api: Any = pl
    if pl.thread_pool_size() != 2:
        raise RuntimeError(f"Expected two Polars threads, got {pl.thread_pool_size()}.")
    source_uris = [f"s3://{path}" for path in input_files]
    source = pl.scan_parquet(source_uris, storage_options=_polars_s3_storage_options())
    relationships = source.filter(pl.col("record_type") == "relationship")
    citations = relationships.filter(pl.col("relationship_type") == "CITES")
    type_rows = (
        relationships.group_by("relationship_type").len().collect(engine="streaming").to_dicts()
    )
    citation_count = int(citations.select(pl.len()).collect(engine="streaming").item())
    nodes = pl_api.from_arrow(node_identity_index).lazy().select("node_id")
    missing_targets = cast(
        Any,
        citations.join(nodes, left_on="target_id", right_on="node_id", how="anti")
        .select("target_id", "source_work_id", "source_path", "source_field")
        .collect(engine="streaming")
        .to_arrow(),
    )
    null_count = sum(column.null_count for column in missing_targets.columns)
    if null_count:
        raise ValueError("Citation candidate provenance contains null fields.")
    return {
        "partition_id": partition_id,
        "candidate_rows": missing_targets,
        "citation_count": citation_count,
        "relationship_type_counts": {
            str(row["relationship_type"]): int(row["len"]) for row in type_rows
        },
        "ray_node_id": ray_api.get_runtime_context().get_node_id(),
        "polars_threads": pl.thread_pool_size(),
    }


@ray_api.remote(num_cpus=2, max_retries=0)
def _write_stub_partition(
    partition_id: int,
    candidate_files: list[str],
    output_file: str,
) -> dict[str, int | float | str]:
    """Deduplicate one target-hash partition and write schema-compatible stub records."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    import polars as pl

    started = time.monotonic()
    if pl.thread_pool_size() != 2:
        raise RuntimeError(f"Expected two Polars threads, got {pl.thread_pool_size()}.")
    candidates = pl.scan_parquet(
        [f"s3://{path}" for path in candidate_files],
        storage_options=_polars_s3_storage_options(),
    ).select(CITATION_CANDIDATE_SCHEMA.names)
    stubs = build_stub_nodes(candidates)
    candidate_rows = int(candidates.select(pl.len()).collect(engine="streaming").item())
    stub_rows = int(stubs.select(pl.len()).collect(engine="streaming").item())
    unique_ids = int(stubs.select(pl.col("id").n_unique()).collect(engine="streaming").item())
    if stub_rows != unique_ids:
        raise RuntimeError("Stub partition contains duplicate Paper IDs.")
    placeholder_properties = (
        stubs.select(pl.col("properties_json").unique())
        .collect(engine="streaming")
        .get_column("properties_json")
        .to_list()
    )
    if placeholder_properties != [PLACEHOLDER_PROPERTIES]:
        raise RuntimeError("Stub nodes do not have the required placeholder metadata flags.")
    filesystem = s3_filesystem()
    sink_parquet_with_schema(stubs, filesystem, output_file)
    return {
        "partition_id": partition_id,
        "candidate_rows": candidate_rows,
        "stub_rows": stub_rows,
        "output_bytes": filesystem.get_file_info(output_file).size,
        "duration_seconds": time.monotonic() - started,
        "ray_node_id": ray_api.get_runtime_context().get_node_id(),
        "polars_threads": pl.thread_pool_size(),
    }


def _combine_counts(task_metrics: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for metric in task_metrics:
        for item, value in cast(dict[str, int], metric[key]).items():
            counts[item] = counts.get(item, 0) + value
    return counts


def _task_counts(metrics: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in metrics:
        node_id = str(item["ray_node_id"])
        result[node_id] = result.get(node_id, 0) + 1
    return result


def curate_graph_with_stubs(
    deduplicated_uri: str,
    input_evidence_id: str,
    expected_works: int | None = None,
    expected_citation_relationships: int | None = None,
    partition_count: int = DEFAULT_PARTITION_COUNT,
) -> str:
    """Publish versioned graph records with one reference-only Paper per missing target."""
    if partition_count < 1:
        raise ValueError("Partition count must be at least one.")
    started = time.monotonic()
    filesystem = s3_filesystem()
    bucket, key = _s3_path(deduplicated_uri)
    input_path = f"{bucket}/{key.rstrip('/')}"
    input_files = _parquet_files(filesystem, input_path)
    source_partitions = _partitioned_files(input_files)
    if (
        not input_files
        or sum(map(len, source_partitions.values())) != len(input_files)
        or any(not 0 <= part < DEFAULT_PARTITION_COUNT for part in source_partitions)
    ):
        raise ValueError("Input must contain readable 32-way hash-partitioned Parquet files.")

    node_rows = cast(
        list[dict[str, Any]],
        ray_data_api.read_parquet(input_path, filesystem=filesystem)
        .select_columns(["record_type", "entity_type", "id"])
        .map_batches(select_node_identities, batch_size=8192, batch_format="pyarrow")
        .take_all(),
    )
    existing_ids = sorted(
        {
            cast(str, row["node_id"])
            for row in node_rows
            if isinstance(row.get("node_id"), str) and row["node_id"]
        }
    )
    if len(existing_ids) != len(node_rows):
        raise ValueError("Input nodes contain missing or duplicate identities.")
    original_paper_count = sum(row["entity_type"] == "Paper" for row in node_rows)
    if expected_works is not None and original_paper_count != expected_works:
        raise RuntimeError(f"Expected {expected_works} Works, found {original_paper_count}.")
    node_index = pa_api.table({"node_id": pa_api.array(existing_ids, type=pa_api.string())})
    node_index_ref = ray_api.put(node_index)

    discovery_started = time.monotonic()
    discovery_refs = [
        _find_missing_citation_targets.remote(part_id, paths, node_index_ref)
        for part_id, paths in sorted(source_partitions.items())
    ]
    discovery_metrics = cast(list[dict[str, Any]], ray_api.get(discovery_refs))
    discovery_seconds = time.monotonic() - discovery_started
    candidate_tables: list[Any] = [item["candidate_rows"] for item in discovery_metrics]
    candidate_row_count = sum(table.num_rows for table in candidate_tables)
    candidate_bytes = sum(table.nbytes for table in candidate_tables)
    citation_counts = sum(int(item["citation_count"]) for item in discovery_metrics)
    relationship_type_counts = _combine_counts(discovery_metrics, "relationship_type_counts")
    if (
        expected_citation_relationships is not None
        and citation_counts != expected_citation_relationships
    ):
        raise RuntimeError(
            f"Expected {expected_citation_relationships} citation relationships, found {citation_counts}."
        )

    run_id = uuid.uuid4().hex
    candidate_root = f"{bucket}/openalex/staging/step-3.3.6-candidates/{run_id}"
    output_root = f"{bucket}/openalex/curated/step-3.3.6/{run_id}"
    candidate_write_seconds = 0.0
    if candidate_row_count:
        partitioned_candidates = ray_data_api.from_arrow(candidate_tables).map_batches(
            assign_target_partition,
            fn_kwargs={"partition_count": partition_count},
            batch_size=8192,
            batch_format="pyarrow",
        )
        candidate_write_started = time.monotonic()
        partitioned_candidates.write_parquet(
            candidate_root,
            filesystem=filesystem,
            partition_cols=["partition_id"],
        )
        candidate_write_seconds = time.monotonic() - candidate_write_started
        candidate_buckets = _read_partitioned_files(filesystem, candidate_root)
    else:
        candidate_buckets = {}

    stub_started = time.monotonic()
    stub_refs = [
        _write_stub_partition.remote(
            part_id,
            paths,
            f"{output_root}/nodes/stubs/partition_id={part_id}/part-00000.parquet",
        )
        for part_id, paths in sorted(candidate_buckets.items())
    ]
    stub_metrics = cast(list[dict[str, int | float | str]], ray_api.get(stub_refs))
    stub_seconds = time.monotonic() - stub_started
    stub_count = sum(int(item["stub_rows"]) for item in stub_metrics)
    candidate_partition_rows = sum(int(item["candidate_rows"]) for item in stub_metrics)
    if candidate_partition_rows != candidate_row_count:
        raise RuntimeError("Hash partitioning did not preserve all missing citation candidates.")

    stub_files = _parquet_files(filesystem, f"{output_root}/nodes/stubs")
    stub_ids: list[dict[str, Any]] = (
        cast(
            list[dict[str, Any]],
            ray_data_api.read_parquet(f"{output_root}/nodes/stubs", filesystem=filesystem)
            .select_columns(["id"])
            .take_all(),
        )
        if stub_files
        else []
    )
    stub_id_values = [cast(str, row["id"]) for row in stub_ids]
    if len(stub_id_values) != stub_count or len(set(stub_id_values)) != stub_count:
        raise RuntimeError("Curated stub output is not globally unique by Paper ID.")
    if set(existing_ids).intersection(stub_id_values):
        raise RuntimeError("A citation placeholder duplicates an existing graph node.")
    complete_index = pa_api.table(
        {"node_id": pa_api.array(sorted([*existing_ids, *stub_id_values]), type=pa_api.string())}
    )
    complete_index_ref = ray_api.put(complete_index)

    validation_started = time.monotonic()
    validation_refs = [
        _validate_relationship_partition.remote(
            part_id,
            paths,
            complete_index_ref,
            f"{output_root}/nodes/source/partition_id={part_id}/part-00000.parquet",
            f"{output_root}/relationships/partition_id={part_id}/part-00000.parquet",
            f"{output_root}/quality/unexpected-endpoints/partition_id={part_id}/part-00000.parquet",
        )
        for part_id, paths in sorted(source_partitions.items())
    ]
    validation_metrics = cast(list[dict[str, Any]], ray_api.get(validation_refs))
    validation_seconds = time.monotonic() - validation_started

    def total(metrics: list[dict[str, Any]], field: str) -> int:
        return sum(int(item[field]) for item in metrics)

    input_details = _input_file_details(filesystem, input_files)
    input_rows = sum(int(item["rows"]) for item in input_details)
    input_node_rows = len(node_rows)
    input_relationship_rows = total(validation_metrics, "input_relationship_rows")
    validation_input_type_counts = _combine_counts(validation_metrics, "relationship_type_counts")
    curated_relationship_type_counts = _combine_counts(
        validation_metrics, "curated_relationship_type_counts"
    )
    curated_relationship_rows = total(validation_metrics, "relationship_rows")
    citations_retained = total(validation_metrics, "citation_relationships_retained")
    unexpected_endpoints = total(validation_metrics, "unexpected_missing_endpoints")
    unexpected_relationships = total(validation_metrics, "unexpected_relationships")
    external_citations = total(validation_metrics, "external_citations")
    source_node_rows = total(validation_metrics, "node_rows")
    if source_node_rows != input_node_rows:
        raise RuntimeError("Not all original node records were preserved.")
    if validation_input_type_counts != relationship_type_counts:
        raise RuntimeError("Relationship discovery and validation counts disagree.")
    if citations_retained != citation_counts or external_citations:
        raise RuntimeError("Not all captured citations were preserved as complete graph edges.")
    if (
        curated_relationship_rows + external_citations + unexpected_relationships
        != input_relationship_rows
    ):
        raise RuntimeError("Relationship endpoint accounting did not reconcile to the input.")
    if curated_relationship_type_counts != relationship_type_counts:
        raise RuntimeError("Curated relationship types or their counts differ from the input.")
    if (
        expected_citation_relationships is not None
        and citations_retained != expected_citation_relationships
    ):
        raise RuntimeError("Curated citation count differs from the accepted input count.")

    stub_bytes = sum(int(item["output_bytes"]) for item in stub_metrics)
    source_node_bytes = total(validation_metrics, "node_bytes")
    relationship_bytes = total(validation_metrics, "relationship_bytes")
    manifest = {
        "dataset_version": f"openalex-e21-citation-stubs-{run_id}",
        "created_at": datetime.now(UTC).isoformat(),
        "input_uri": deduplicated_uri,
        "input_evidence_id": input_evidence_id,
        "input_files": input_details,
        "candidate_staging_uri": f"s3://{candidate_root}" if candidate_row_count else None,
        "output_uri": f"s3://{output_root}",
        "outputs": {
            "source_nodes": f"s3://{output_root}/nodes/source",
            "placeholder_nodes": f"s3://{output_root}/nodes/stubs",
            "relationships": f"s3://{output_root}/relationships",
            "unexpected_endpoints": f"s3://{output_root}/quality/unexpected-endpoints",
        },
        "schema": [
            {"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in RECORD_SCHEMA
        ],
        "integrity": {
            "input_records": input_rows,
            "input_work_nodes": original_paper_count,
            "input_node_records": input_node_rows,
            "placeholder_node_records": stub_count,
            "unique_missing_citation_targets": stub_count,
            "curated_node_records": source_node_rows + stub_count,
            "input_relationship_records": input_relationship_rows,
            "curated_relationship_records": curated_relationship_rows,
            "citation_relationships": citation_counts,
            "citation_relationships_retained": citations_retained,
            "external_citation_targets_remaining": external_citations,
            "input_relationship_type_counts": relationship_type_counts,
            "curated_relationship_type_counts": curated_relationship_type_counts,
            "unexpected_missing_endpoints": unexpected_endpoints,
            "unexpected_relationships": unexpected_relationships,
            "unexpected_relationships_by_type": _combine_counts(
                validation_metrics, "unexpected_relationships_by_type"
            ),
            "original_nodes_preserved": source_node_rows == input_node_rows,
            "all_citations_preserved": citation_counts == citations_retained,
            "stub_ids_globally_unique": len(set(stub_id_values)) == stub_count,
            "stub_ids_do_not_replace_existing_nodes": not bool(
                set(existing_ids).intersection(stub_id_values)
            ),
        },
        "measurements": {
            "duration_seconds": time.monotonic() - started,
            "citation_target_discovery_seconds": discovery_seconds,
            "candidate_partition_write_seconds": candidate_write_seconds,
            "stub_write_seconds": stub_seconds,
            "endpoint_validation_seconds": validation_seconds,
            "original_node_index_bytes": node_index.nbytes,
            "complete_node_index_bytes": complete_index.nbytes,
            "candidate_arrow_bytes_on_driver": candidate_bytes,
            "source_node_bytes": source_node_bytes,
            "placeholder_node_bytes": stub_bytes,
            "relationship_bytes": relationship_bytes,
            "placeholder_partition_sizes": [int(item["stub_rows"]) for item in stub_metrics],
            "worker_task_counts": {
                "citation_target_discovery": _task_counts(discovery_metrics),
                "placeholder_write": _task_counts(stub_metrics),
                "endpoint_validation": _task_counts(validation_metrics),
            },
            "ray_version": ray_api.__version__,
            "pyarrow_version": pa_api.__version__,
        },
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, indent=2).encode()
    manifest_path = f"{output_root}/manifest.json"
    with filesystem.open_output_stream(manifest_path) as sink:
        sink.write(manifest_bytes)
    return f"s3://{manifest_path}#{hashlib.sha256(manifest_bytes).hexdigest()}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deduplicated", required=True, help="Existing deduplicated s3:// dataset")
    parser.add_argument("--input-evidence-id", required=True)
    parser.add_argument("--expected-works", type=int)
    parser.add_argument("--expected-citation-relationships", type=int)
    parser.add_argument("--partition-count", type=int, default=DEFAULT_PARTITION_COUNT)
    args = parser.parse_args(argv)
    settings = load_settings()
    ray_api.init(address=str(settings.ray.address))
    try:
        print(
            curate_graph_with_stubs(
                args.deduplicated,
                args.input_evidence_id,
                args.expected_works,
                args.expected_citation_relationships,
                args.partition_count,
            )
        )
    finally:
        ray_api.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
