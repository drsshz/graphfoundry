"""Validate graph relationship endpoints and publish a curated Parquet version."""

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
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
import ray

from graphfoundry.config import load_settings
from graphfoundry.datasets.openalex import SnapshotFileInfo, SnapshotFileSystem, s3_filesystem
from graphfoundry.datasets.preprocessing import (
    DEFAULT_PARTITION_COUNT,
    RECORD_SCHEMA,
    sink_parquet_with_schema,
)

ray_data_api: Any = ray.data
ray_api: Any = ray
pa_api: Any = pa
pa_compute_api: Any = pc
pa_fs_api: Any = pa_fs
pa_parquet_api: Any = pq

INTEGRITY_ISSUE_SCHEMA: Any = pa_api.schema(
    [
        *RECORD_SCHEMA,
        pa_api.field("missing_endpoint", pa_api.string()),
        pa_api.field("missing_node_id", pa_api.string()),
    ]
)


def select_node_ids(batch: Any) -> Any:  # noqa: ANN401 # Ray supplies an Arrow batch at runtime.
    """Keep the compact node identity column in each distributed Ray batch."""
    is_node = pa_compute_api.equal(batch.column("record_type"), "node")
    return batch.filter(is_node).select(["id"]).rename_columns(["node_id"])


def classify_relationships(
    relationships: Any,  # noqa: ANN401 # Polars LazyFrames are a dynamic processing boundary.
    node_identity_index: Any,  # noqa: ANN401 # Polars LazyFrames are a dynamic processing boundary.
) -> tuple[Any, Any, Any]:  # noqa: ANN401 # Return lazy query plans without materialization.
    """Return valid edges, expected external citations, and unexpected endpoint gaps."""
    import polars as pl

    pl_api: Any = pl
    nodes = node_identity_index.select(pl_api.col("node_id").alias("_node_id"))
    source_valid = relationships.join(nodes, left_on="source_id", right_on="_node_id", how="semi")
    valid = source_valid.join(nodes, left_on="target_id", right_on="_node_id", how="semi")
    missing_target = relationships.join(nodes, left_on="target_id", right_on="_node_id", how="anti")
    external_citations = missing_target.filter(pl_api.col("relationship_type") == "CITES").join(
        nodes, left_on="source_id", right_on="_node_id", how="semi"
    )
    missing_source = relationships.join(
        nodes, left_on="source_id", right_on="_node_id", how="anti"
    ).with_columns(
        pl_api.lit("source").alias("missing_endpoint"),
        pl_api.col("source_id").alias("missing_node_id"),
    )
    unexpected_target = pl_api.concat(
        [
            missing_target.filter(pl_api.col("relationship_type") != "CITES"),
            missing_target.filter(pl_api.col("relationship_type") == "CITES").join(
                nodes, left_on="source_id", right_on="_node_id", how="anti"
            ),
        ],
        how="vertical",
    ).with_columns(
        pl_api.lit("target").alias("missing_endpoint"),
        pl_api.col("target_id").alias("missing_node_id"),
    )
    issues = pl_api.concat([missing_source, unexpected_target], how="vertical").select(
        [*RECORD_SCHEMA.names, "missing_endpoint", "missing_node_id"]
    )
    return valid, external_citations, issues


def _count_rows(frame: Any) -> int:  # noqa: ANN401 # Polars LazyFrame boundary.
    import polars as pl

    pl_api: Any = pl
    value = frame.select(pl_api.len().alias("rows")).collect(engine="streaming").item()
    return int(value)


def _input_manifest(
    filesystem: SnapshotFileSystem, bucket: str, dataset_key: str
) -> tuple[str | None, bytes | None, dict[str, Any]]:
    run_prefix = str(PurePosixPath(dataset_key.rstrip("/")).parent)
    path = f"{bucket}/{run_prefix}/manifest.json"
    try:
        with filesystem.open_input_file(path) as source:
            payload = source.read()
    except FileNotFoundError:
        return None, None, {}
    manifest = cast(dict[str, Any], json.loads(payload))
    output_uri = manifest.get("output_uri")
    expected_uri = f"s3://{bucket}/{dataset_key.rstrip('/')}"
    if not isinstance(output_uri, str) or output_uri.rstrip("/") != expected_uri:
        raise ValueError("Input must be a deduplicated dataset with its matching manifest.")
    return f"s3://{path}", payload, manifest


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


def _file_row_count(filesystem: SnapshotFileSystem, path: str) -> int:
    with filesystem.open_input_file(path) as source:
        return cast(int, pa_parquet_api.ParquetFile(source).metadata.num_rows)


def _file_schema(filesystem: SnapshotFileSystem, path: str) -> Any:  # noqa: ANN401 # PyArrow schema.
    with filesystem.open_input_file(path) as source:
        return pa_parquet_api.ParquetFile(source).schema_arrow


def _sink_integrity_issues(
    frame: Any,  # noqa: ANN401 # Polars LazyFrame boundary.
    filesystem: SnapshotFileSystem,
    output_file: str,
) -> None:
    """Stream the reason-coded issue rows using their extended Arrow schema."""
    with tempfile.TemporaryDirectory(prefix="graphfoundry-integrity-") as temporary_directory:
        temporary_file = Path(temporary_directory) / "curated.parquet"
        frame.sink_parquet(temporary_file, engine="streaming")
        with filesystem.open_output_stream(output_file) as sink:
            writer: Any = pa_parquet_api.ParquetWriter(
                sink, INTEGRITY_ISSUE_SCHEMA, compression="zstd"
            )
            for batch in pa_parquet_api.ParquetFile(temporary_file).iter_batches(batch_size=8192):
                writer.write_table(pa_api.Table.from_batches([batch]).cast(INTEGRITY_ISSUE_SCHEMA))
            writer.close()


@ray_api.remote(num_cpus=2, max_retries=0)
def _validate_partition(
    partition_id: int,
    input_files: list[str],
    node_identity_index: Any,  # noqa: ANN401 # Compact Arrow index is distributed by Ray.
    nodes_output: str,
    relationships_output: str,
    issues_output: str,
) -> dict[str, int | float | str | None]:
    """Validate one existing hash partition and stream its curated Parquet outputs."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    import polars as pl

    started = time.monotonic()
    pl_api: Any = pl
    if pl_api.thread_pool_size() != 2:
        raise RuntimeError(f"Expected two Polars threads, got {pl_api.thread_pool_size()}.")
    filesystem = s3_filesystem()
    source_uris = [f"s3://{path}" for path in input_files]
    source = pl_api.scan_parquet(source_uris, storage_options=_polars_s3_storage_options())
    node_records = source.filter(pl_api.col("record_type") == "node").select(RECORD_SCHEMA.names)
    relationship_records = source.filter(pl_api.col("record_type") == "relationship").select(
        RECORD_SCHEMA.names
    )
    node_index = pl_api.from_arrow(node_identity_index).lazy()
    valid, external_citations, issues = classify_relationships(relationship_records, node_index)

    node_count = _count_rows(node_records)
    external_citation_count = _count_rows(external_citations)
    issue_counts = (
        issues.select(
            pl_api.len().alias("missing_endpoint_count"),
            pl_api.col("record_key").n_unique().alias("relationship_count"),
            (pl_api.col("missing_endpoint") == "source").sum().alias("source_count"),
            (pl_api.col("missing_endpoint") == "target").sum().alias("target_count"),
            pl_api.col("record_key")
            .filter(pl_api.col("relationship_type") == "CITES")
            .n_unique()
            .alias("citation_relationship_count"),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    unexpected_count = int(issue_counts["missing_endpoint_count"] or 0)
    valid_citation_count = _count_rows(valid.filter(pl_api.col("relationship_type") == "CITES"))

    sink_parquet_with_schema(node_records, filesystem, nodes_output)
    sink_parquet_with_schema(valid, filesystem, relationships_output)
    if unexpected_count:
        _sink_integrity_issues(issues, filesystem, issues_output)

    output_node_schema = _file_schema(filesystem, nodes_output)
    output_relationship_schema = _file_schema(filesystem, relationships_output)
    if not output_node_schema.equals(RECORD_SCHEMA) or not output_relationship_schema.equals(
        RECORD_SCHEMA
    ):
        raise RuntimeError("Curated Parquet output schema differs from the graph record schema.")
    output_node_rows = _file_row_count(filesystem, nodes_output)
    if output_node_rows != node_count:
        raise RuntimeError("Curated output did not preserve every input node record.")
    with filesystem.open_input_file(relationships_output) as source_file:
        output_relationship_rows = cast(
            int, pa_parquet_api.ParquetFile(source_file).metadata.num_rows
        )
    retained_citations = _count_rows(
        pl_api.scan_parquet(
            f"s3://{relationships_output}", storage_options=_polars_s3_storage_options()
        ).filter(pl_api.col("relationship_type") == "CITES")
    )
    if retained_citations != valid_citation_count:
        raise RuntimeError("Curated output did not retain every internal citation relationship.")

    info = filesystem.get_file_info(nodes_output)
    node_bytes = info.size
    relationship_bytes = filesystem.get_file_info(relationships_output).size
    issue_bytes = filesystem.get_file_info(issues_output).size if unexpected_count else 0
    total_input_rows = sum(_file_row_count(filesystem, path) for path in input_files)
    return {
        "partition_id": partition_id,
        "input_rows": total_input_rows,
        "node_rows": output_node_rows,
        "relationship_rows": output_relationship_rows,
        "input_internal_citations": valid_citation_count,
        "internal_citations_retained": retained_citations,
        "external_citations_excluded": external_citation_count,
        "unexpected_missing_endpoints": unexpected_count,
        "unexpected_relationships": int(issue_counts["relationship_count"] or 0),
        "unexpected_source_endpoints": int(issue_counts["source_count"] or 0),
        "unexpected_target_endpoints": int(issue_counts["target_count"] or 0),
        "unexpected_citation_relationships": int(issue_counts["citation_relationship_count"] or 0),
        "node_bytes": node_bytes,
        "relationship_bytes": relationship_bytes,
        "issue_bytes": issue_bytes,
        "duration_seconds": time.monotonic() - started,
        "ray_node_id": ray_api.get_runtime_context().get_node_id(),
        "polars_threads": pl_api.thread_pool_size(),
    }


def curate_graph(
    deduplicated_uri: str,
    expected_internal_citations: int | None = None,
    input_evidence_id: str | None = None,
) -> str:
    """Validate a deduplicated graph and publish versioned curated Parquet plus evidence."""
    started = time.monotonic()
    filesystem = s3_filesystem()
    bucket, key = _s3_path(deduplicated_uri)
    input_manifest_uri, input_manifest_bytes, input_manifest = _input_manifest(
        filesystem, bucket, key
    )
    input_path = f"{bucket}/{key.rstrip('/')}"
    input_files = _parquet_files(filesystem, input_path)
    partitions = _partitioned_files(input_files)
    if (
        not input_files
        or sum(len(paths) for paths in partitions.values()) != len(input_files)
        or any(not 0 <= partition_id < DEFAULT_PARTITION_COUNT for partition_id in partitions)
    ):
        raise ValueError("Deduplicated input must contain readable partitioned Parquet files.")

    node_records = ray_data_api.read_parquet(
        input_path,
        filesystem=filesystem,
        columns=["record_type", "id"],
    ).map_batches(select_node_ids, batch_size=8192, batch_format="pyarrow")
    node_id_rows = cast(list[dict[str, Any]], node_records.take_all())
    node_values = [
        cast(str, row["node_id"])
        for row in node_id_rows
        if isinstance(row.get("node_id"), str) and row["node_id"]
    ]
    unique_node_values = sorted(set(node_values))
    identity_index = pa_api.table(
        {"node_id": pa_api.array(unique_node_values, type=pa_api.string())}
    )
    identity_index_ref = ray_api.put(identity_index)

    run_id = uuid.uuid4().hex
    output_root = f"{bucket}/openalex/curated/step-3.3.5/{run_id}"
    tasks = [
        _validate_partition.remote(
            partition_id,
            paths,
            identity_index_ref,
            f"{output_root}/nodes/partition_id={partition_id}/part-00000.parquet",
            f"{output_root}/relationships/partition_id={partition_id}/part-00000.parquet",
            f"{output_root}/quality/unexpected-endpoints/partition_id={partition_id}/part-00000.parquet",
        )
        for partition_id, paths in sorted(partitions.items())
    ]
    task_metrics = cast(list[dict[str, int | float | str | None]], ray_api.get(tasks))
    input_file_details = [
        {
            "uri": f"s3://{path}",
            "rows": _file_row_count(filesystem, path),
            "bytes": filesystem.get_file_info(path).size,
        }
        for path in sorted(input_files)
    ]

    def total(field: str) -> int:
        return sum(int(cast(int, item[field])) for item in task_metrics)

    input_internal_citations = total("input_internal_citations")
    internal_citations = total("internal_citations_retained")
    external_citations = total("external_citations_excluded")
    if input_internal_citations != internal_citations:
        raise RuntimeError("Not every internal citation was retained in the curated output.")
    if (
        expected_internal_citations is not None
        and internal_citations != expected_internal_citations
    ):
        raise RuntimeError(
            f"Expected {expected_internal_citations} internal citations, retained {internal_citations}."
        )
    input_rows = total("input_rows")
    input_node_rows = len(node_id_rows)
    curated_node_rows = total("node_rows")
    relationship_rows = total("relationship_rows")
    input_relationship_rows = input_rows - input_node_rows
    unexpected_relationships = total("unexpected_relationships")
    if curated_node_rows != input_node_rows:
        raise RuntimeError("Curated graph did not preserve all deduplicated node records.")
    if relationship_rows + external_citations + unexpected_relationships != input_relationship_rows:
        raise RuntimeError("Relationship integrity accounting did not reconcile to the input.")

    manifest = {
        "dataset_version": f"openalex-e21-curated-{run_id}",
        "created_at": datetime.now(UTC).isoformat(),
        "input_uri": deduplicated_uri,
        "input_manifest_uri": input_manifest_uri,
        "input_manifest_sha256": (
            hashlib.sha256(input_manifest_bytes).hexdigest() if input_manifest_bytes else None
        ),
        "input_evidence_id": input_evidence_id,
        "input_files": input_file_details,
        "input_source_uri": input_manifest.get("source_uri"),
        "output_uri": f"s3://{output_root}",
        "outputs": {
            "nodes": f"s3://{output_root}/nodes",
            "relationships": f"s3://{output_root}/relationships",
            "unexpected_endpoints": f"s3://{output_root}/quality/unexpected-endpoints",
        },
        "schema": [
            {"name": field.name, "type": str(field.type), "nullable": field.nullable}
            for field in RECORD_SCHEMA
        ],
        "integrity": {
            "input_records": input_rows,
            "input_node_records": input_node_rows,
            "node_identity_count": len(unique_node_values),
            "node_identity_rows_without_id": input_node_rows - len(node_values),
            "duplicate_node_identity_rows": len(node_values) - len(unique_node_values),
            "curated_node_records": curated_node_rows,
            "input_relationship_records": input_relationship_rows,
            "curated_relationship_records": relationship_rows,
            "input_internal_citations": input_internal_citations,
            "internal_citations_retained": internal_citations,
            "external_citations_excluded": external_citations,
            "unexpected_missing_endpoints": total("unexpected_missing_endpoints"),
            "unexpected_relationships": unexpected_relationships,
            "unexpected_source_endpoints": total("unexpected_source_endpoints"),
            "unexpected_target_endpoints": total("unexpected_target_endpoints"),
            "unexpected_citation_relationships": total("unexpected_citation_relationships"),
            "all_nodes_preserved": curated_node_rows == input_node_rows,
            "all_internal_citations_retained": input_internal_citations == internal_citations
            and (
                expected_internal_citations is None
                or internal_citations == expected_internal_citations
            ),
        },
        "measurements": {
            "duration_seconds": time.monotonic() - started,
            "node_index_bytes": identity_index.nbytes,
            "output_node_bytes": total("node_bytes"),
            "output_relationship_bytes": total("relationship_bytes"),
            "unexpected_endpoint_bytes": total("issue_bytes"),
            "ray_node_ids": sorted({str(item["ray_node_id"]) for item in task_metrics}),
            "worker_task_counts": {
                node_id: sum(item["ray_node_id"] == node_id for item in task_metrics)
                for node_id in sorted({str(item["ray_node_id"]) for item in task_metrics})
            },
            "partition_tasks": task_metrics,
        },
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ray_version": ray_api.__version__,
        "pyarrow_version": pa_api.__version__,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, indent=2).encode()
    manifest_path = f"{output_root}/manifest.json"
    with filesystem.open_output_stream(manifest_path) as sink:
        sink.write(manifest_bytes)
    return f"s3://{manifest_path}#{hashlib.sha256(manifest_bytes).hexdigest()}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deduplicated", required=True, help="Existing deduplicated s3:// dataset")
    parser.add_argument("--expected-internal-citations", type=int)
    parser.add_argument("--input-evidence-id")
    args = parser.parse_args(argv)
    settings = load_settings()
    ray_api.init(address=str(settings.ray.address))
    try:
        print(
            curate_graph(
                args.deduplicated,
                args.expected_internal_citations,
                args.input_evidence_id,
            )
        )
    finally:
        ray_api.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
