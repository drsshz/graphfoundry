"""Stream OpenAlex JSONL snapshots into partitioned graph-record Parquet."""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa
import pyarrow.fs as pa_fs
import pyarrow.parquet as pq
import ray

from graphfoundry.config import load_settings
from graphfoundry.datasets.openalex import (
    SnapshotFileInfo,
    SnapshotFileSystem,
    manifest_path,
    s3_filesystem,
)

if TYPE_CHECKING:
    import polars as pl

INPUT_BATCH_SIZE = 16
OUTPUT_BATCH_ROWS = 512
DEFAULT_PARTITION_COUNT = 32
pa_api: Any = pa
pa_fs_api: Any = pa_fs
pa_parquet_api: Any = pq
ray_data_api: Any = ray.data
RECORD_SCHEMA: Any = pa_api.schema(
    [
        ("record_type", pa.string()),
        ("record_key", pa.string()),
        ("entity_type", pa.string()),
        ("relationship_type", pa.string()),
        ("id", pa.string()),
        ("source_id", pa.string()),
        ("target_id", pa.string()),
        ("source_work_id", pa.string()),
        ("source_path", pa.string()),
        ("source_field", pa.string()),
        ("properties_json", pa.string()),
    ]
)


def _items(value: object) -> Iterator[Mapping[str, Any]]:
    if isinstance(value, list):
        for item in cast(list[object], value):
            if isinstance(item, Mapping):
                yield cast(Mapping[str, Any], item)


def _identifier(value: object) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, Mapping):
        identifier = cast(Mapping[str, object], value).get("id")
        if isinstance(identifier, str):
            return identifier.strip() or None
    return None


def _properties_json(properties: Mapping[str, object]) -> str:
    return json.dumps(properties, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _parse_work(line: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON in OpenAlex snapshot line.") from None
    if not isinstance(payload, Mapping):
        raise ValueError("OpenAlex snapshot line must contain a JSON object.")
    work = cast(Mapping[str, Any], payload)
    work_id = work.get("id")
    if not isinstance(work_id, str) or not work_id.startswith("https://openalex.org/W"):
        raise ValueError("OpenAlex snapshot line has an invalid Work ID.")
    return work


def _work_records(work: Mapping[str, Any], source_path: str) -> Iterator[dict[str, object]]:
    """Yield source graph records for one Work without building a per-Work list."""
    work_id = cast(str, work["id"])

    def node(
        entity_type: str, identifier: str, properties: Mapping[str, object]
    ) -> dict[str, object]:
        return {
            "record_type": "node",
            "record_key": f"node:{entity_type}:{identifier}",
            "entity_type": entity_type,
            "relationship_type": None,
            "id": identifier,
            "source_id": None,
            "target_id": None,
            "source_work_id": work_id,
            "source_path": source_path,
            "source_field": None,
            "properties_json": _properties_json(properties),
        }

    def relationship(
        relationship_type: str,
        source_id: str,
        target_id: str,
        source_field: str,
        properties: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        return {
            "record_type": "relationship",
            "record_key": (f"relationship:{relationship_type}:{work_id}:{source_id}:{target_id}"),
            "entity_type": None,
            "relationship_type": relationship_type,
            "id": None,
            "source_id": source_id,
            "target_id": target_id,
            "source_work_id": work_id,
            "source_path": source_path,
            "source_field": source_field,
            "properties_json": _properties_json(properties or {}),
        }

    yield node(
        "Paper",
        work_id,
        {
            "doi": work.get("doi"),
            "title": work.get("title"),
            "publication_year": work.get("publication_year"),
            "publication_date": work.get("publication_date"),
            "type": work.get("type"),
            "updated_date": work.get("updated_date"),
            "openalex_cited_by_count": work.get("cited_by_count"),
        },
    )

    for authorship in _items(work.get("authorships")):
        author = authorship.get("author")
        author_id = _identifier(author)
        if author_id is None:
            continue
        institutions = list(_items(authorship.get("institutions")))
        institution_ids = sorted(
            {identifier for item in institutions if (identifier := _identifier(item))}
        )
        position = authorship.get("author_position")
        authorship_id = hashlib.sha256(
            json.dumps(
                [work_id, author_id, position, institution_ids],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        author_data = author if isinstance(author, Mapping) else {}
        yield node(
            "Author",
            author_id,
            {"display_name": author_data.get("display_name"), "orcid": author_data.get("orcid")},
        )
        yield node(
            "Authorship",
            authorship_id,
            {
                "paper_id": work_id,
                "author_id": author_id,
                "author_position": position,
                "is_corresponding": authorship.get("is_corresponding"),
                "institution_ids": institution_ids,
            },
        )
        yield relationship("HAS_AUTHORSHIP", work_id, authorship_id, "authorships")
        yield relationship("BY_AUTHOR", authorship_id, author_id, "authorships")

        for institution in institutions:
            institution_id = _identifier(institution)
            if institution_id is None:
                continue
            yield node(
                "Institution",
                institution_id,
                {
                    "display_name": institution.get("display_name"),
                    "ror": institution.get("ror"),
                    "country_code": institution.get("country_code"),
                },
            )
            yield relationship(
                "AFFILIATED_WITH",
                authorship_id,
                institution_id,
                "authorships.institutions",
            )
            country_code = institution.get("country_code")
            if isinstance(country_code, str) and country_code:
                yield node("Country", country_code, {"code": country_code})
                yield relationship(
                    "IN_COUNTRY", institution_id, country_code, "institutions.country_code"
                )

    for topic in _items(work.get("topics")):
        topic_id = _identifier(topic)
        if topic_id:
            yield node(
                "Topic",
                topic_id,
                {
                    key: topic.get(key)
                    for key in (
                        "display_name",
                        "score",
                        "subfield",
                        "field",
                        "domain",
                        "primary_topic",
                    )
                },
            )
            yield relationship(
                "HAS_TOPIC", work_id, topic_id, "topics", {"score": topic.get("score")}
            )

    location = work.get("primary_location")
    source = location.get("source") if isinstance(location, Mapping) else None
    venue_id = _identifier(source)
    if venue_id:
        venue = cast(Mapping[str, Any], source)
        yield node(
            "Venue",
            venue_id,
            {
                "display_name": venue.get("display_name"),
                "type": venue.get("type"),
                "issn_l": venue.get("issn_l"),
            },
        )
        yield relationship("PUBLISHED_IN", work_id, venue_id, "primary_location.source")

    funders: dict[str, Mapping[str, Any]] = {}
    for funder in _items(work.get("funders")):
        funder_id = _identifier(funder)
        if funder_id:
            funders[funder_id] = funder
    for award in _items(work.get("awards")):
        funder_id = _identifier(award.get("funder_id"))
        if funder_id:
            funders.setdefault(funder_id, {"id": funder_id})
    for funder_id, funder in funders.items():
        yield node(
            "Funder",
            funder_id,
            {
                "display_name": funder.get("display_name"),
                "country_code": funder.get("country_code"),
            },
        )
        yield relationship("FUNDED_BY", work_id, funder_id, "funders/awards")

    references = work.get("referenced_works")
    if isinstance(references, list):
        for reference in cast(list[object], references):
            if isinstance(reference, str) and reference:
                yield relationship("CITES", work_id, reference, "referenced_works")


def extract_batches(batch: pa.Table) -> Iterator[pa.Table]:
    """Parse an Arrow text batch and yield graph records in bounded Arrow tables."""
    lines = cast(list[str], batch.column("text").to_pylist())
    paths = (
        cast(list[str], batch.column("path").to_pylist())
        if "path" in batch.column_names
        else [""] * len(lines)
    )
    pending: list[dict[str, object]] = []
    for line, path in zip(lines, paths, strict=True):
        work = _parse_work(line)
        for record in _work_records(work, path):
            pending.append(record)
            if len(pending) == OUTPUT_BATCH_ROWS:
                yield pa.Table.from_pylist(pending, schema=RECORD_SCHEMA)
                pending = []
    if pending:
        yield pa.Table.from_pylist(pending, schema=RECORD_SCHEMA)


def _snapshot_paths(
    filesystem: SnapshotFileSystem, source_manifest_uri: str
) -> tuple[str, list[str]]:
    bucket, key = manifest_path(source_manifest_uri)
    with filesystem.open_input_file(f"{bucket}/{key}") as source:
        manifest = json.loads(source.read())
    if not isinstance(manifest, Mapping):
        raise ValueError("OpenAlex acquisition manifest must be a JSON object.")
    snapshots = manifest.get("raw_snapshots")
    if not isinstance(snapshots, Mapping):
        raise ValueError("OpenAlex acquisition manifest has no raw snapshots.")
    paths: list[str] = []
    for name in ("focal", "citation_context"):
        snapshot = snapshots.get(name)
        if not isinstance(snapshot, Mapping) or not isinstance(snapshot.get("path"), str):
            raise ValueError("OpenAlex acquisition manifest has an invalid snapshot path.")
        paths.append(cast(str, snapshot["path"]))
    return bucket, paths


def run_extraction(source_manifest_uri: str) -> str:
    """Write one lazy, partitioned extraction dataset under a new staging prefix."""
    filesystem = s3_filesystem()
    bucket, paths = _snapshot_paths(filesystem, source_manifest_uri)
    staging_path = f"{bucket}/openalex/staging/step-3.3.1/{uuid.uuid4().hex}"
    raw = ray.data.read_text(
        paths,
        filesystem=filesystem,
        include_paths=True,
    )
    records = raw.map_batches(
        extract_batches,
        batch_size=INPUT_BATCH_SIZE,
        batch_format="pyarrow",
    )
    records.write_parquet(
        staging_path,
        filesystem=filesystem,
        partition_cols=["record_type"],
    )
    return f"s3://{staging_path}"


def _s3_path(value: str) -> tuple[str, str]:
    if not value.startswith("s3://"):
        raise ValueError("Staging dataset path must use s3://bucket/key.")
    bucket, separator, key = value[5:].partition("/")
    if not separator or not bucket or not key:
        raise ValueError("Staging dataset path must include a bucket and key.")
    return bucket, key


def partition_for_key(record_key: str, partition_count: int) -> int:
    """Map a key to a stable partition independent of Python's hash seed."""
    if partition_count < 1:
        raise ValueError("Partition count must be at least one.")
    digest = hashlib.sha256(record_key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % partition_count


def assign_hash_partition(
    batch: Any,  # noqa: ANN401 # Ray's PyArrow callback has no useful static batch type.
    partition_count: int,
) -> Any:  # noqa: ANN401 # Preserve the native PyArrow batch at the Ray boundary.
    keys = cast(list[str], batch.column("record_key").to_pylist())
    return batch.append_column(
        "partition_id",
        pa_api.array(
            [partition_for_key(key, partition_count) for key in keys], type=pa_api.int32()
        ),
    )


def deduplicate_lazy_frame(source: pl.LazyFrame) -> pl.LazyFrame:
    """Return the canonical complete row for each key using a lazy query."""
    import polars as pl

    columns = sorted(RECORD_SCHEMA.names)
    arrow_schema = pl.Struct({name: pl.String for name in RECORD_SCHEMA.names})
    return (
        source.select(columns)
        .with_columns(pl.struct(columns).struct.json_encode().alias("_canonical"))
        .group_by("record_key")
        .agg(pl.col("_canonical").min())
        .select("_canonical")
        .with_columns(pl.col("_canonical").str.json_decode(dtype=arrow_schema).alias("_record"))
        .unnest("_record")
        .select(RECORD_SCHEMA.names)
    )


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


def sink_parquet_with_schema(
    frame: pl.LazyFrame,
    filesystem: SnapshotFileSystem,
    output_file: str,
) -> None:
    """Stream Polars output to local disk, then copy bounded Arrow batches to S3."""
    with tempfile.TemporaryDirectory(prefix="graphfoundry-dedup-") as temporary_directory:
        temporary_file = Path(temporary_directory) / "deduplicated.parquet"
        frame.sink_parquet(temporary_file, engine="streaming")
        with filesystem.open_output_stream(output_file) as sink:
            writer: Any = pa_parquet_api.ParquetWriter(
                sink,
                RECORD_SCHEMA,
                compression="zstd",
            )
            for batch in pa_parquet_api.ParquetFile(temporary_file).iter_batches(batch_size=8192):
                table = pa_api.Table.from_batches([batch]).cast(RECORD_SCHEMA)
                writer.write_table(table)
            writer.close()


def _parquet_files(filesystem: SnapshotFileSystem, path: str) -> list[str]:
    selector = pa_fs_api.FileSelector(path, recursive=True, allow_not_found=True)
    infos = cast(list[SnapshotFileInfo], filesystem.get_file_info(selector))
    return [
        info.path
        for info in infos
        if info.type == pa_fs_api.FileType.File and info.path.endswith(".parquet")
    ]


def _partitioned_files(files: list[str], partition_count: int) -> dict[int, list[str]]:
    result: dict[int, list[str]] = {}
    for path in files:
        for part in PurePosixPath(path).parts:
            if part.startswith("partition_id="):
                partition_id = int(part.partition("=")[2])
                if 0 <= partition_id < partition_count:
                    result.setdefault(partition_id, []).append(path)
                break
    return result


@ray.remote(num_cpus=2, max_retries=0)
def _deduplicate_partition(
    partition_id: int, input_files: list[str], output_file: str
) -> dict[str, int | float | str]:
    """Deduplicate one bounded hash partition and write one Parquet file."""
    os.environ["POLARS_MAX_THREADS"] = "2"
    filesystem = s3_filesystem()
    metrics = _deduplicate_files(filesystem, input_files, output_file)
    metrics["partition_id"] = partition_id
    metrics["ray_node_id"] = ray.get_runtime_context().get_node_id()
    return metrics


def _deduplicate_files(
    filesystem: SnapshotFileSystem, input_files: list[str], output_file: str
) -> dict[str, int | float | str]:
    """Lazily deduplicate one partition and stream its Parquet result to S3."""
    started = time.monotonic()
    os.environ["POLARS_MAX_THREADS"] = "2"
    import polars as pl

    thread_count = pl.thread_pool_size()
    if thread_count != 2:
        raise RuntimeError(f"Expected Polars to use two threads, got {thread_count}.")
    source_uris = [f"s3://{path}" for path in input_files]
    source_rows = sum(_file_row_count(filesystem, path) for path in input_files)
    lazy = pl.scan_parquet(source_uris, storage_options=_polars_s3_storage_options())
    deduplicated = deduplicate_lazy_frame(lazy)
    sink_parquet_with_schema(deduplicated, filesystem, output_file)
    output_info = filesystem.get_file_info(output_file)
    with filesystem.open_input_file(output_file) as source:
        output_rows = cast(int, pa_parquet_api.ParquetFile(source).metadata.num_rows)
    return {
        "input_rows": source_rows,
        "unique_rows": output_rows,
        "duplicate_rows": source_rows - output_rows,
        "output_file": output_file,
        "output_bytes": output_info.size,
        "duration_seconds": time.monotonic() - started,
        "polars_threads": thread_count,
        "engine": "streaming",
    }


def _file_row_count(filesystem: SnapshotFileSystem, path: str) -> int:
    with filesystem.open_input_file(path) as source:
        return cast(int, pa_parquet_api.ParquetFile(source).metadata.num_rows)


def deduplicate_staging(staging_uri: str, partition_count: int = DEFAULT_PARTITION_COUNT) -> str:
    """Hash partition, deduplicate partitions independently, then publish a manifest."""
    run_started = time.monotonic()
    if partition_count < 1:
        raise ValueError("Partition count must be at least one.")
    filesystem = s3_filesystem()
    bucket, key = _s3_path(staging_uri)
    run_id = uuid.uuid4().hex
    run_path = f"{bucket}/openalex/staging/step-3.3.3/{run_id}"

    partition_start = time.monotonic()
    source: Any = ray_data_api.read_parquet(f"{bucket}/{key}", filesystem=filesystem)
    partitioned = source.map_batches(
        assign_hash_partition,
        fn_kwargs={"partition_count": partition_count},
        batch_format="pyarrow",
        batch_size=2048,
    )
    partition_path = f"{run_path}/partitioned"
    partitioned.write_parquet(
        partition_path,
        filesystem=filesystem,
        partition_cols=["partition_id"],
    )
    partitioning_seconds = time.monotonic() - partition_start

    partition_files = _partitioned_files(
        _parquet_files(filesystem, partition_path), partition_count
    )
    partition_rows = {
        partition_id: sum(_file_row_count(filesystem, path) for path in files)
        for partition_id, files in partition_files.items()
    }
    partition_sizes = {
        partition_id: sum(filesystem.get_file_info(path).size for path in files)
        for partition_id, files in partition_files.items()
    }
    deduplication_start = time.monotonic()
    tasks = [
        _deduplicate_partition.remote(
            partition_id,
            files,
            f"{run_path}/deduplicated/partition_id={partition_id}/part-00000.parquet",
        )
        for partition_id, files in sorted(partition_files.items())
    ]
    task_metrics = ray.get(tasks)
    deduplication_seconds = time.monotonic() - deduplication_start
    end_to_end_seconds = time.monotonic() - run_started
    input_rows = sum(int(item["input_rows"]) for item in task_metrics)
    unique_rows = sum(int(item["unique_rows"]) for item in task_metrics)
    output_bytes = sum(int(item["output_bytes"]) for item in task_metrics)
    manifest = {
        "source_uri": staging_uri,
        "output_uri": f"s3://{run_path}/deduplicated",
        "partition_count": partition_count,
        "nonempty_partitions": len(partition_files),
        "input_rows": input_rows,
        "unique_rows": unique_rows,
        "duplicate_rows": input_rows - unique_rows,
        "partitioning_seconds": partitioning_seconds,
        "deduplication_seconds": deduplication_seconds,
        "end_to_end_seconds": end_to_end_seconds,
        "throughput_records_per_second": input_rows / end_to_end_seconds,
        "output_bytes": output_bytes,
        "partition_rows": partition_rows,
        "partition_bytes": partition_sizes,
        "largest_partition_rows": max(partition_rows.values(), default=0),
        "partition_tasks": task_metrics,
    }
    manifest_uri = f"{run_path}/manifest.json"
    with filesystem.open_output_stream(manifest_uri) as sink:
        sink.write(json.dumps(manifest, sort_keys=True, indent=2).encode())
    return f"s3://{manifest_uri}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract OpenAlex graph records to staging Parquet."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-manifest")
    source.add_argument("--deduplicate-staging")
    parser.add_argument("--partitions", type=int, default=DEFAULT_PARTITION_COUNT)
    args = parser.parse_args()
    settings = load_settings()
    ray.init(address=str(settings.ray.address))
    try:
        result = (
            run_extraction(args.source_manifest)
            if args.source_manifest
            else deduplicate_staging(args.deduplicate_staging, args.partitions)
        )
        print(result)
    finally:
        ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
