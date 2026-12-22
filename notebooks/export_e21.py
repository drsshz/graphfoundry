"""Read-only export of existing OpenAlex artifacts for local notebook use.

Run this file through `docker compose exec` so it uses the private SeaweedFS
endpoint from the running application container. It never writes to S3.
"""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol, cast

import pyarrow.fs as pa_fs

from graphfoundry.datasets.openalex import s3_filesystem

E21_MANIFEST = (
    "graphfoundry-datasets/openalex/acquisitions/"
    "0d9388b4ce6ee976307f2c8aff3609a09709d61c96dff921f249b37e5fc88e90/"
    "manifest-373dcbe9466946b0c85feb9c2e817899f33f43b664010b5c6b2320f5f2c6575d.json"
)
STAGING_PREFIX = (
    "graphfoundry-datasets/openalex/staging/step-3.3.3/75ee53071b13488588d3eb1f7ec0a8cf"
)
CURATED_PREFIX = (
    "graphfoundry-datasets/openalex/curated/step-3.3.5/ed95d9b545354bd29821da65e714157a"
)
STUB_PREFIX = "graphfoundry-datasets/openalex/curated/step-3.3.6/3ba11f3451454577bd7755d7adb097f4"
BENCHMARK_RUNS = {
    "one_worker.json": "a0209b85afeb4d28bff15b97ba64f2df",
    "two_workers.json": "75ee53071b13488588d3eb1f7ec0a8cf",
}


class ExportFileInfo(Protocol):
    path: str
    type: object


class ExportFilesystem(Protocol):
    def get_file_info(self, path: object) -> Sequence[ExportFileInfo]: ...

    def open_input_file(self, path: str) -> BinaryIO: ...


class FileSelectorFactory(Protocol):
    def __call__(self, path: str, *, recursive: bool = ...) -> object: ...


class FileTypeValues(Protocol):
    File: object


def copy_object(filesystem: ExportFilesystem, source: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with filesystem.open_input_file(source) as stream, destination.open("wb") as output:
        shutil.copyfileobj(stream, output, length=1024 * 1024)


def copy_parquet_tree(filesystem: ExportFilesystem, source_prefix: str, destination: Path) -> int:
    # PyArrow's filesystem extension does not expose stubs for these runtime objects.
    selector_factory = cast(FileSelectorFactory, pa_fs.FileSelector)  # pyright: ignore[reportUnknownMemberType]
    selector = selector_factory(source_prefix, recursive=True)
    infos = filesystem.get_file_info(selector)
    file_type_values = cast(FileTypeValues, pa_fs.FileType)  # pyright: ignore[reportUnknownMemberType]
    files = [
        info
        for info in infos
        if info.type == file_type_values.File and info.path.endswith(".parquet")
    ]
    for info in files:
        relative = PurePosixPath(info.path).relative_to(source_prefix)
        copy_object(filesystem, info.path, destination.joinpath(*relative.parts))
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    filesystem = cast(ExportFilesystem, s3_filesystem())

    manifest_path = output / "raw" / "manifest.json"
    copy_object(filesystem, E21_MANIFEST, manifest_path)
    manifest = json.loads(manifest_path.read_text())
    for role, details in manifest["raw_snapshots"].items():
        copy_object(filesystem, details["path"], output / "raw" / f"{role}.jsonl")

    before_prefix = f"{STAGING_PREFIX}/partitioned"
    after_prefix = f"{STAGING_PREFIX}/deduplicated"
    before_count = copy_parquet_tree(filesystem, before_prefix, output / "graph" / "before")
    after_count = copy_parquet_tree(filesystem, after_prefix, output / "graph" / "after")

    for filename, run_id in BENCHMARK_RUNS.items():
        source = f"graphfoundry-datasets/openalex/staging/step-3.3.3/{run_id}/manifest.json"
        copy_object(filesystem, source, output / "benchmarks" / filename)

    integrity_manifest = f"{CURATED_PREFIX}/manifest.json"
    copy_object(filesystem, integrity_manifest, output / "graph" / "integrity" / "manifest.json")
    curated_nodes = copy_parquet_tree(
        filesystem, f"{CURATED_PREFIX}/nodes", output / "graph" / "curated" / "nodes"
    )
    curated_relationships = copy_parquet_tree(
        filesystem,
        f"{CURATED_PREFIX}/relationships",
        output / "graph" / "curated" / "relationships",
    )

    stub_manifest = f"{STUB_PREFIX}/manifest.json"
    copy_object(filesystem, stub_manifest, output / "graph" / "citation-stubs" / "manifest.json")
    source_nodes = copy_parquet_tree(
        filesystem,
        f"{STUB_PREFIX}/nodes/source",
        output / "graph" / "citation-stubs" / "nodes" / "source",
    )
    placeholder_nodes = copy_parquet_tree(
        filesystem,
        f"{STUB_PREFIX}/nodes/stubs",
        output / "graph" / "citation-stubs" / "nodes" / "stubs",
    )
    stub_relationships = copy_parquet_tree(
        filesystem,
        f"{STUB_PREFIX}/relationships",
        output / "graph" / "citation-stubs" / "relationships",
    )

    print(
        json.dumps(
            {
                "exported_to": str(output),
                "raw_works": sum(
                    int(item["record_count"]) for item in manifest["raw_snapshots"].values()
                ),
                "before_dedup_parquet_files": before_count,
                "after_dedup_parquet_files": after_count,
                "curated_node_parquet_files": curated_nodes,
                "curated_relationship_parquet_files": curated_relationships,
                "integrity_manifest": integrity_manifest,
                "citation_stub_source_node_files": source_nodes,
                "citation_stub_node_files": placeholder_nodes,
                "citation_stub_relationship_files": stub_relationships,
                "citation_stub_manifest": stub_manifest,
                "benchmark_manifests": len(BENCHMARK_RUNS),
                "read_only": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
