"""Bounded OpenAlex acquisition into immutable SeaweedFS JSONL snapshots."""

# pyright: reportMissingTypeStubs=false

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any, BinaryIO, Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from pyarrow import fs

from graphfoundry.config import SettingsLoadError, load_settings
from graphfoundry.datasets.citations import (
    citation_graph_metrics,
    isolated_context_ids,
    select_coverage_repairs,
    select_direct_context,
    select_multihop_context,
    select_shared_direct_context,
)

API_ROOT = "https://api.openalex.org"
PAGE_SIZE = 100
MAX_FOCAL_WORKS = 5_000
MAX_CONTEXT_WORKS = 5_000
WORK_FIELDS = (
    "id,doi,title,publication_year,publication_date,type,updated_date,"
    "authorships,topics,primary_location,locations,funders,awards,"
    "referenced_works,cited_by_count,is_authors_truncated"
)
API_TIMEOUT_SECONDS = 30
MAX_RETRIES = 3
MAX_RETRY_DELAY_SECONDS = 30
REQUEST_INTERVAL_SECONDS = 1.0

fs_api: Any = fs


class SnapshotFileSystem(Protocol):
    """Small typed surface used by immutable snapshot operations."""

    def get_file_info(self, path: object) -> SnapshotFileInfo: ...

    def open_input_file(self, path: str) -> BinaryIO: ...

    def open_output_stream(self, path: str) -> BinaryIO: ...

    def create_dir(self, path: str, recursive: bool = ...) -> None: ...


class SnapshotFileInfo(Protocol):
    type: object
    path: str
    size: int


class AcquisitionError(RuntimeError):
    """A sanitized acquisition or snapshot integrity error."""


def canonical_jsonl(records: Iterable[Mapping[str, Any]]) -> bytes:
    """Serialize unique records deterministically, one source record per line."""
    by_id: dict[str, Mapping[str, Any]] = {}
    for record in records:
        work_id = record.get("id")
        if isinstance(work_id, str) and work_id:
            previous = by_id.get(work_id)
            by_id[work_id] = _prefer_record(previous, record) if previous is not None else record
    lines = [
        json.dumps(by_id[work_id], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for work_id in sorted(by_id)
    ]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _prefer_record(previous: Mapping[str, Any], candidate: Mapping[str, Any]) -> Mapping[str, Any]:
    """Resolve duplicate IDs deterministically, preferring the later source update."""
    previous_date = str(previous.get("updated_date", ""))
    candidate_date = str(candidate.get("updated_date", ""))
    if candidate_date != previous_date:
        return candidate if candidate_date > previous_date else previous
    return max(
        (previous, candidate),
        key=lambda record: json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
    )


def _items(value: Any) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _identifier(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        candidate = value.get("id")
        return candidate if isinstance(candidate, str) else None
    return None


def summarize_records(
    focal_records: Sequence[Mapping[str, Any]],
    context_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Count source entities, relationships, missing fields and captured citation links."""
    all_records = [*focal_records, *context_records]
    acquired_ids = {record["id"] for record in all_records if isinstance(record.get("id"), str)}
    authors: set[str] = set()
    institutions: set[str] = set()
    topics: set[str] = set()
    venues: set[str] = set()
    funders: set[str] = set()
    work_types: dict[str, int] = {}
    focal_work_types: dict[str, int] = {}
    context_work_types: dict[str, int] = {}
    institution_countries: set[tuple[str, str]] = set()
    relationship_counts = {
        "HAS_AUTHORSHIP": 0,
        "BY_AUTHOR": 0,
        "AFFILIATED_WITH": 0,
        "HAS_TOPIC": 0,
        "PUBLISHED_IN": 0,
        "FUNDED_BY": 0,
        "IN_COUNTRY": 0,
        "CITES": 0,
    }
    papers_with_multiple_authors = 0
    total_citations = 0
    connected_citations = 0
    focal_connected_citations = 0
    focal_with_connected_citation = 0
    missing_fields = {
        "title": 0,
        "publication_year": 0,
        "authorships": 0,
        "topics": 0,
        "primary_location_source": 0,
        "funders": 0,
        "referenced_works": 0,
    }

    def collect(record: Mapping[str, Any], *, is_focal: bool) -> None:
        nonlocal total_citations, connected_citations
        nonlocal focal_connected_citations, focal_with_connected_citation
        nonlocal papers_with_multiple_authors

        for field in ("title", "publication_year"):
            if record.get(field) in (None, ""):
                missing_fields[field] += 1
        work_type = record.get("type")
        if isinstance(work_type, str) and work_type:
            work_types[work_type] = work_types.get(work_type, 0) + 1
            type_counts = focal_work_types if is_focal else context_work_types
            type_counts[work_type] = type_counts.get(work_type, 0) + 1
        authorships = _items(record.get("authorships"))
        topics_list = _items(record.get("topics"))
        funders_list = _items(record.get("funders"))
        location = record.get("primary_location")
        source = location.get("source") if isinstance(location, Mapping) else None
        if not authorships:
            missing_fields["authorships"] += 1
        if not topics_list:
            missing_fields["topics"] += 1
        if not isinstance(source, Mapping) or not source.get("id"):
            missing_fields["primary_location_source"] += 1
        if not funders_list:
            missing_fields["funders"] += 1

        relationship_counts["HAS_AUTHORSHIP"] += len(authorships)
        paper_author_ids: set[str] = set()
        for authorship in authorships:
            author = authorship.get("author")
            author_id = _identifier(author)
            if author_id:
                authors.add(author_id)
                paper_author_ids.add(author_id)
                relationship_counts["BY_AUTHOR"] += 1
            affiliation_ids: set[str] = set()
            for institution in _items(authorship.get("institutions")):
                institution_id = _identifier(institution)
                if not institution_id:
                    continue
                affiliation_ids.add(institution_id)
                institutions.add(institution_id)
                country_code = institution.get("country_code")
                if isinstance(country_code, str) and country_code:
                    institution_countries.add((institution_id, country_code))
            relationship_counts["AFFILIATED_WITH"] += len(affiliation_ids)
        if len(paper_author_ids) > 1:
            papers_with_multiple_authors += 1

        paper_topic_ids = {topic_id for topic in topics_list if (topic_id := _identifier(topic))}
        topics.update(paper_topic_ids)
        relationship_counts["HAS_TOPIC"] += len(paper_topic_ids)
        if isinstance(source, Mapping) and (venue_id := _identifier(source)):
            venues.add(venue_id)
            relationship_counts["PUBLISHED_IN"] += 1
        paper_funder_ids: set[str] = set()
        for funder in funders_list:
            if funder_id := _identifier(funder):
                funders.add(funder_id)
                paper_funder_ids.add(funder_id)
        awards = _items(record.get("awards"))
        for award in awards:
            funder_id = _identifier(award.get("funder_id"))
            if funder_id:
                funders.add(funder_id)
                paper_funder_ids.add(funder_id)
        relationship_counts["FUNDED_BY"] += len(paper_funder_ids)

        references = record.get("referenced_works")
        reference_ids = references if isinstance(references, list) else []
        if not reference_ids:
            missing_fields["referenced_works"] += 1
        total_citations += len(reference_ids)
        captured = sum(
            1
            for reference_id in reference_ids
            if isinstance(reference_id, str) and reference_id in acquired_ids
        )
        connected_citations += captured
        relationship_counts["CITES"] = connected_citations
        if is_focal:
            focal_connected_citations += captured
            if captured:
                focal_with_connected_citation += 1

    for record in focal_records:
        collect(record, is_focal=True)
    for record in context_records:
        collect(record, is_focal=False)

    return {
        "unique_authors": len(authors),
        "unique_institutions": len(institutions),
        "unique_topics": len(topics),
        "unique_venues": len(venues),
        "unique_funders": len(funders),
        "work_type_counts": dict(sorted(work_types.items())),
        "work_type_counts_by_set": {
            "focal": dict(sorted(focal_work_types.items())),
            "citation_context": dict(sorted(context_work_types.items())),
        },
        "relationship_counts": {
            **relationship_counts,
            "IN_COUNTRY": len(institution_countries),
        },
        "papers_with_multiple_authors": papers_with_multiple_authors,
        "citation_relationships": {
            "references_reported_by_acquired_works": total_citations,
            "references_within_acquired_work_set": connected_citations,
            "focal_references_within_acquired_work_set": focal_connected_citations,
            "focal_works_with_at_least_one_captured_citation": focal_with_connected_citation,
        },
        "missing_fields": missing_fields,
    }


class OpenAlexClient:
    """Small authenticated client with bounded rate and retry behavior."""

    def __init__(self, api_key: str, max_cost_usd: float, max_requests: int | None = None) -> None:
        self.api_key = api_key
        self.max_cost_usd = max_cost_usd
        self.max_requests = max_requests
        self.request_count = 0
        self.request_cost_usd = 0.0
        self.remaining_usd: float | None = None
        self.endpoint_costs_usd: dict[str, float] = {}
        self.last_request_at = 0.0
        self.page_metadata: list[dict[str, Any]] = []

    def get_json(self, path: str, params: Mapping[str, str] | None = None) -> tuple[Any, Any]:
        query = urlencode(params or {})
        url = f"{API_ROOT}{path}" + (f"?{query}" if query else "")
        for attempt in range(MAX_RETRIES):
            if self.max_requests is not None and self.request_count >= self.max_requests:
                raise AcquisitionError("OpenAlex request limit reached before another request.")
            self._wait_for_request_slot(path)
            self.request_count += 1
            request = Request(
                url,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "GraphFoundry/0.1",
                },
            )
            try:
                with urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
                    body = response.read()
                    headers = response.headers
                self._record_usage(headers)
                try:
                    return json.loads(body), {"body": body, "headers": headers}
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise AcquisitionError("OpenAlex returned invalid JSON.") from error
            except HTTPError as error:
                self._record_usage(error.headers)
                if error.code == 429:
                    reason = self._rate_limit_reason(error)
                    if reason == "daily_budget":
                        raise AcquisitionError("OpenAlex daily API budget is exhausted.") from None
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(self._retry_delay(error.headers, attempt))
                        continue
                elif error.code >= 500 and attempt < MAX_RETRIES - 1:
                    time.sleep(2**attempt)
                    continue
                raise AcquisitionError(f"OpenAlex request failed with HTTP {error.code}.") from None
            except (TimeoutError, URLError, OSError):
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2**attempt)
                    continue
                raise AcquisitionError("OpenAlex request failed after bounded retries.") from None
        raise AcquisitionError("OpenAlex request failed after bounded retries.")

    def set_budget(self, budget: Mapping[str, Any]) -> None:
        remaining = budget.get("daily_remaining_usd")
        if isinstance(remaining, (int, float)):
            self.remaining_usd = float(remaining)
        costs = budget.get("endpoint_costs_usd")
        if isinstance(costs, Mapping):
            self.endpoint_costs_usd = {
                str(name): float(cost)
                for name, cost in costs.items()
                if isinstance(cost, (int, float))
            }

    def _wait_for_request_slot(self, path: str) -> None:
        endpoint = "singleton" if path.startswith("/works/") else "list"
        estimated_cost = self.endpoint_costs_usd.get(endpoint, 0.0)
        if self.request_cost_usd + estimated_cost > self.max_cost_usd:
            raise AcquisitionError(
                "Acquisition reached --max-api-cost-usd; stopping before another request."
            )
        if self.remaining_usd is not None and self.remaining_usd < estimated_cost:
            raise AcquisitionError(
                "OpenAlex reports insufficient daily API budget for the next request."
            )
        delay = REQUEST_INTERVAL_SECONDS - (time.monotonic() - self.last_request_at)
        if delay > 0:
            time.sleep(delay)
        self.last_request_at = time.monotonic()

    def _record_usage(self, headers: Any) -> None:
        cost = headers.get("X-RateLimit-Cost-USD")
        remaining = headers.get("X-RateLimit-Remaining-USD")
        try:
            if cost is not None:
                self.request_cost_usd += float(cost)
            if remaining is not None:
                self.remaining_usd = float(remaining)
        except (TypeError, ValueError):
            return

    @staticmethod
    def _retry_delay(headers: Any, attempt: int) -> float:
        try:
            delay = float(headers.get("Retry-After", 2**attempt))
        except (TypeError, ValueError):
            delay = float(2**attempt)
        return min(max(0.0, delay), MAX_RETRY_DELAY_SECONDS)

    @staticmethod
    def _rate_limit_reason(error: HTTPError) -> str | None:
        try:
            payload = json.loads(error.read())
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return payload.get("reason") if isinstance(payload, Mapping) else None


def _short_work_id(work_id: str) -> str:
    return work_id.rstrip("/").rsplit("/", 1)[-1]


def _fetch_work_pages(
    client: OpenAlexClient,
    *,
    filter_value: str,
    limit: int,
) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    cursor = "*"
    page_number = 0
    while len(records) < limit:
        page_number += 1
        params = {
            "filter": filter_value,
            "select": WORK_FIELDS,
            "per_page": str(min(PAGE_SIZE, limit - len(records))),
            "cursor": cursor,
            "sort": "publication_date:desc",
        }
        payload, response = client.get_json("/works", params)
        if not isinstance(payload, Mapping):
            raise AcquisitionError("OpenAlex Works response has an invalid shape.")
        results = payload.get("results")
        if not isinstance(results, list):
            raise AcquisitionError("OpenAlex Works response omitted results.")
        for item in results:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                continue
            previous = records.get(item["id"])
            records[item["id"]] = _prefer_record(previous, item) if previous is not None else item
        meta = payload.get("meta")
        next_cursor = meta.get("next_cursor") if isinstance(meta, Mapping) else None
        client.page_metadata.append(
            _response_metadata("focal_list", page_number, response["body"], len(results), cursor)
        )
        if not results or not isinstance(next_cursor, str) or not next_cursor:
            break
        cursor = next_cursor

    for work_id, record in list(records.items()):
        if record.get("is_authors_truncated") is True:
            payload, response = client.get_json(
                f"/works/{quote(_short_work_id(work_id))}", {"select": WORK_FIELDS}
            )
            if isinstance(payload, dict) and isinstance(payload.get("id"), str):
                records[work_id] = payload
                client.page_metadata.append(
                    _response_metadata(
                        "focal_singleton", len(client.page_metadata) + 1, response["body"], 1, None
                    )
                )
    return list(records.values())[:limit]


def _fetch_context_works(
    client: OpenAlexClient,
    focal_records: Sequence[Mapping[str, Any]],
    limit: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    focal_ids = {record["id"] for record in focal_records if isinstance(record.get("id"), str)}
    referenced_ids = {
        reference_id
        for record in focal_records
        for reference_id in record.get("referenced_works", [])
        if isinstance(reference_id, str) and reference_id not in focal_ids
    }
    selected_ids = sorted(referenced_ids)[:limit]
    return _fetch_selected_context(client, selected_ids, {})


def _fetch_selected_context(
    client: OpenAlexClient,
    selected_ids: Sequence[str],
    cached_records: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch only selected Works absent from the existing snapshot/cache."""
    works = {work_id: dict(record) for work_id, record in cached_records.items()}
    missing_ids = sorted(set(selected_ids) - set(works))
    for offset in range(0, len(missing_ids), PAGE_SIZE):
        batch = missing_ids[offset : offset + PAGE_SIZE]
        ids_filter = "|".join(_short_work_id(work_id) for work_id in batch)
        payload, response = client.get_json(
            "/works",
            {
                "filter": f"ids.openalex:{ids_filter}",
                "select": WORK_FIELDS,
                "per_page": str(PAGE_SIZE),
            },
        )
        results = payload.get("results") if isinstance(payload, Mapping) else None
        if not isinstance(results, list):
            raise AcquisitionError("OpenAlex citation-context response has an invalid shape.")
        for item in results:
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                previous = works.get(item["id"])
                works[item["id"]] = _prefer_record(previous, item) if previous is not None else item
        client.page_metadata.append(
            _response_metadata(
                "citation_context_batch",
                offset // PAGE_SIZE + 1,
                response["body"],
                len(results),
                None,
            )
        )
    for work_id, record in list(works.items()):
        if record.get("is_authors_truncated") is True:
            payload, response = client.get_json(
                f"/works/{quote(_short_work_id(work_id))}", {"select": WORK_FIELDS}
            )
            if isinstance(payload, dict) and isinstance(payload.get("id"), str):
                works[work_id] = payload
                client.page_metadata.append(
                    _response_metadata(
                        "context_singleton",
                        len(client.page_metadata) + 1,
                        response["body"],
                        1,
                        None,
                    )
                )
    unresolved_ids = sorted(set(selected_ids) - set(works))
    return [
        works[work_id] for work_id in sorted(works) if work_id in set(selected_ids)
    ], unresolved_ids


def _response_metadata(
    kind: str, page: int, body: bytes, records: int, cursor: str | None
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "kind": kind,
        "page": page,
        "retrieved_at": _now(),
        "response_bytes": len(body),
        "response_sha256": hashlib.sha256(body).hexdigest(),
        "record_count": records,
    }
    if cursor is not None:
        metadata["cursor"] = cursor
    return metadata


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _safe_rate_limit(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    rate = payload.get("rate_limit")
    if not isinstance(rate, Mapping):
        return {}
    allowed = (
        "daily_budget_usd",
        "daily_used_usd",
        "daily_remaining_usd",
        "resets_at",
        "resets_in_seconds",
        "endpoint_costs_usd",
    )
    return {key: rate[key] for key in allowed if key in rate}


def _write_immutable(filesystem: SnapshotFileSystem, path: str, content: bytes) -> None:
    expected_hash = hashlib.sha256(content).hexdigest()
    info = filesystem.get_file_info(path)
    if info.type == fs_api.FileType.File:
        with filesystem.open_input_file(path) as source:
            existing_hash = hashlib.sha256(source.read()).hexdigest()
        if existing_hash != expected_hash:
            raise AcquisitionError("Existing content-addressed object failed SHA-256 verification.")
        return
    with filesystem.open_output_stream(path) as output:
        output.write(content)
    with filesystem.open_input_file(path) as source:
        saved_hash = hashlib.sha256(source.read()).hexdigest()
    if saved_hash != expected_hash:
        raise AcquisitionError("Stored object failed SHA-256 verification.")


def s3_filesystem() -> SnapshotFileSystem:
    settings = load_settings().object_storage
    endpoint = settings.endpoint_url
    port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    return cast(
        SnapshotFileSystem,
        fs_api.S3FileSystem(
            anonymous=True,
            endpoint_override=f"{endpoint.host}:{port}",
            scheme=endpoint.scheme,
            region=settings.region,
            force_virtual_addressing=settings.force_virtual_addressing,
            allow_bucket_creation=True,
            allow_bucket_deletion=False,
        ),
    )


def manifest_path(value: str) -> tuple[str, str]:
    if not value.startswith("s3://"):
        raise AcquisitionError("Replay manifest must use s3://bucket/key.")
    bucket, separator, key = value[5:].partition("/")
    if not bucket or not separator or not key:
        raise AcquisitionError("Replay manifest must use s3://bucket/key.")
    return bucket, key


def _context_limit(metadata: object) -> int:
    if not isinstance(metadata, dict):
        return MAX_CONTEXT_WORKS
    metadata_dict = cast(dict[str, object], metadata)
    value = metadata_dict.get("citation_context_limit", MAX_CONTEXT_WORKS)
    if isinstance(value, int):
        return min(MAX_CONTEXT_WORKS, value)
    return MAX_CONTEXT_WORKS


def _unresolved_ids(metadata: object) -> set[str]:
    if not isinstance(metadata, dict):
        return set()
    metadata_dict = cast(dict[str, object], metadata)
    value = metadata_dict.get("unresolved_context_ids")
    if not isinstance(value, list):
        return set()
    return {item for item in cast(list[object], value) if isinstance(item, str)}


def _read_snapshot(
    filesystem: SnapshotFileSystem, manifest_uri: str
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], str]:
    """Read and validate a saved manifest and its JSONL objects without using the API."""
    bucket, key = manifest_path(manifest_uri)
    with filesystem.open_input_file(f"{bucket}/{key}") as source:
        manifest_bytes = source.read()
    expected_manifest_hash = key.rsplit("manifest-", 1)[-1].removesuffix(".json")
    if len(expected_manifest_hash) != 64 or any(
        character not in "0123456789abcdef" for character in expected_manifest_hash
    ):
        raise AcquisitionError(
            "Replay manifest URI must use its SHA-256 content-addressed filename."
        )
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != expected_manifest_hash:
        raise AcquisitionError("Stored acquisition manifest failed SHA-256 verification.")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AcquisitionError("Stored acquisition manifest is invalid JSON.") from error
    if not isinstance(manifest, dict):
        raise AcquisitionError("Stored acquisition manifest has an invalid shape.")
    manifest = cast(dict[str, Any], manifest)
    snapshots = manifest.get("raw_snapshots")
    if not isinstance(snapshots, dict):
        raise AcquisitionError("Stored acquisition manifest omitted raw snapshots.")
    restored: dict[str, list[dict[str, Any]]] = {}
    for name in ("focal", "citation_context"):
        item = snapshots.get(name)
        if not isinstance(item, dict):
            raise AcquisitionError("Stored acquisition manifest omitted a raw snapshot.")
        path = item.get("path")
        expected_hash = item.get("sha256")
        if not isinstance(path, str) or not isinstance(expected_hash, str):
            raise AcquisitionError("Stored raw snapshot metadata is invalid.")
        with filesystem.open_input_file(path) as source:
            content = source.read()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise AcquisitionError("Stored JSONL snapshot failed SHA-256 verification.")
        if not isinstance(item.get("bytes"), int) or len(content) != item["bytes"]:
            raise AcquisitionError("Stored JSONL snapshot size does not match the manifest.")
        records: list[dict[str, Any]] = []
        for line in content.splitlines():
            decoded = json.loads(line)
            if not isinstance(decoded, dict):
                raise AcquisitionError("Stored JSONL snapshot contains a non-object record.")
            records.append(decoded)
        if not isinstance(item.get("record_count"), int) or len(records) != item["record_count"]:
            raise AcquisitionError("Stored JSONL record count does not match the manifest.")
        restored[name] = records
    return manifest, restored, manifest_hash


def replay_snapshot(filesystem: SnapshotFileSystem, manifest_uri: str) -> dict[str, Any]:
    """Verify a saved acquisition and report its raw-record measurements."""
    manifest, restored, manifest_hash = _read_snapshot(filesystem, manifest_uri)
    snapshots = manifest["raw_snapshots"]
    metrics = summarize_records(restored["focal"], restored["citation_context"])
    return {
        "dataset_id": manifest.get("dataset_id"),
        "manifest_uri": manifest_uri,
        "manifest_sha256": manifest_hash,
        "duration_seconds": manifest.get("duration_seconds"),
        "record_counts": manifest.get("record_counts"),
        "api_usage": manifest.get("api_usage"),
        "focal_work_count": len(restored["focal"]),
        "citation_context_work_count": len(restored["citation_context"]),
        "raw_dataset_bytes": sum(
            snapshots[name]["bytes"] for name in ("focal", "citation_context")
        ),
        "snapshots": {
            name: {
                "sha256": snapshots[name]["sha256"],
                "bytes": snapshots[name]["bytes"],
                "record_count": snapshots[name]["record_count"],
            }
            for name in ("focal", "citation_context")
        },
        "citation_connectivity": citation_graph_metrics(
            restored["focal"], restored["citation_context"]
        ),
        **metrics,
    }


def analyze_citation_snapshot(filesystem: SnapshotFileSystem, manifest_uri: str) -> dict[str, Any]:
    """Measure citation coverage and preview the 95% greedy context selection offline."""
    manifest, restored, manifest_hash = _read_snapshot(filesystem, manifest_uri)
    limit = _context_limit(manifest.get("acquisition"))
    selection = select_direct_context(restored["focal"], context_limit=limit)
    return {
        "base_dataset_id": manifest.get("dataset_id"),
        "base_manifest_uri": manifest_uri,
        "base_manifest_sha256": manifest_hash,
        "offline": True,
        "citation_connectivity_before": citation_graph_metrics(
            restored["focal"], restored["citation_context"]
        ),
        "greedy_context_selection": {
            key: value for key, value in selection.items() if key != "selected_ids"
        },
    }


def improve_citation_capture(
    filesystem: SnapshotFileSystem,
    base_manifest_uri: str,
    *,
    api_key: str,
    max_api_cost_usd: float,
    target_coverage: float = 0.95,
) -> dict[str, Any]:
    """Publish a new citation-focused version while reusing immutable source records."""
    base_manifest, restored, base_manifest_hash = _read_snapshot(filesystem, base_manifest_uri)
    focal = restored["focal"]
    old_context = restored["citation_context"]
    base_acquisition = base_manifest.get("acquisition")
    base_selection = base_manifest.get("selection")
    known_unresolved = _unresolved_ids(base_acquisition) | _unresolved_ids(base_selection)
    context_limit = _context_limit(base_acquisition)
    before = citation_graph_metrics(focal, old_context)
    plan = select_direct_context(
        focal,
        context_limit=context_limit,
        target_coverage=target_coverage,
        excluded_target_ids=known_unresolved,
    )
    selected_ids = list(plan["selected_ids"])
    old_context_by_id = {
        record["id"]: record for record in old_context if isinstance(record.get("id"), str)
    }

    client = OpenAlexClient(api_key, max_api_cost_usd)
    started_at = _now()
    started = time.monotonic()
    budget_before: dict[str, Any] = {}
    budget_after: dict[str, Any] = {}
    if selected_ids:
        before_payload, _ = client.get_json("/rate-limit")
        budget_before = _safe_rate_limit(before_payload)
        client.set_budget(budget_before)

    primary_records, unresolved = _fetch_selected_context(client, selected_ids, old_context_by_id)
    primary_by_id = {record["id"]: record for record in primary_records}
    primary_metrics = citation_graph_metrics(focal, primary_records)
    selected_set = set(selected_ids)

    coverage_repair_ids: list[str] = []
    for _ in range(3):
        if primary_metrics["eligible_focal_coverage"] >= target_coverage:
            break
        repairs = select_coverage_repairs(
            focal,
            primary_records,
            target_coverage=target_coverage,
            excluded_target_ids=selected_set | set(unresolved) | known_unresolved,
        )
        if not repairs:
            break
        coverage_repair_ids.extend(repairs)
        selected_ids.extend(repairs)
        selected_set.update(repairs)
        repaired_records, unresolved_repairs = _fetch_selected_context(
            client, repairs, {**old_context_by_id, **primary_by_id}
        )
        primary_by_id.update({record["id"]: record for record in repaired_records})
        unresolved = sorted(set(unresolved) | set(unresolved_repairs))
        primary_records = [
            primary_by_id[work_id] for work_id in sorted(selected_set) if work_id in primary_by_id
        ]
        primary_metrics = citation_graph_metrics(focal, primary_records)

    remaining = context_limit - len(selected_set)
    secondary_ids: list[str] = []
    if remaining > 0 and primary_metrics["eligible_focal_coverage"] >= target_coverage:
        secondary_ids = select_multihop_context(
            focal,
            primary_records,
            already_selected_ids=selected_set,
            limit=remaining,
            excluded_target_ids=known_unresolved,
        )
        selected_ids.extend(secondary_ids)
        selected_set.update(secondary_ids)
        remaining = context_limit - len(selected_set)

    shared_ids = select_shared_direct_context(
        focal,
        already_selected_ids=selected_set,
        limit=remaining,
        excluded_target_ids=known_unresolved,
    )
    selected_ids.extend(shared_ids)
    selected_set.update(shared_ids)

    new_context_records, unresolved_after = _fetch_selected_context(
        client,
        selected_ids,
        {**old_context_by_id, **primary_by_id},
    )
    unresolved = sorted(set(unresolved) | set(unresolved_after))
    context_by_id = {record["id"]: record for record in new_context_records}
    requested_ids = set(selected_ids)
    repairs = select_coverage_repairs(
        focal,
        list(context_by_id.values()),
        target_coverage=target_coverage,
        excluded_target_ids=set(coverage_repair_ids) | set(unresolved) | known_unresolved,
    )
    evicted_isolated_ids = isolated_context_ids(focal, list(context_by_id.values()))[: len(repairs)]
    late_repair_ids = repairs[: len(evicted_isolated_ids)]
    coverage_repair_ids.extend(late_repair_ids)
    for work_id in evicted_isolated_ids:
        context_by_id.pop(work_id, None)
    if late_repair_ids:
        requested_ids.update(late_repair_ids)
        repaired_records, unresolved_repairs = _fetch_selected_context(
            client,
            late_repair_ids,
            {**old_context_by_id, **context_by_id},
        )
        context_by_id.update({record["id"]: record for record in repaired_records})
        unresolved = sorted(set(unresolved) | set(unresolved_repairs))
        absent_repairs = set(late_repair_ids) - {record["id"] for record in repaired_records}
        for evicted_id in evicted_isolated_ids[: len(absent_repairs)]:
            if evicted_id in old_context_by_id:
                context_by_id[evicted_id] = old_context_by_id[evicted_id]
    replacement_slots = context_limit - len(context_by_id)
    if replacement_slots > 0:
        replacements = select_shared_direct_context(
            focal,
            already_selected_ids=set(context_by_id) | set(unresolved),
            limit=replacement_slots,
            excluded_target_ids=known_unresolved,
        )
        if replacements:
            selected_ids.extend(replacements)
            requested_ids.update(replacements)
            shared_ids.extend(replacements)
            replacement_records, unresolved_replacements = _fetch_selected_context(
                client,
                replacements,
                {**old_context_by_id, **context_by_id},
            )
            context_by_id.update({record["id"]: record for record in replacement_records})
            unresolved = sorted(set(unresolved) | set(unresolved_replacements))
    selected_set = set(context_by_id)
    final_context = [context_by_id[work_id] for work_id in sorted(context_by_id)]
    after = citation_graph_metrics(focal, final_context)
    if client.request_count:
        after_payload, _ = client.get_json("/rate-limit")
        budget_after = _safe_rate_limit(after_payload)
    duration_seconds = time.monotonic() - started

    focal_snapshot = base_manifest["raw_snapshots"]["focal"]
    context_jsonl = canonical_jsonl(final_context)
    context_hash = hashlib.sha256(context_jsonl).hexdigest()
    _, base_key = manifest_path(base_manifest_uri)
    bucket = base_manifest_uri[5:].split("/", 1)[0]
    prefix = base_key.rsplit("/", 2)[0]
    dataset_id = hashlib.sha256(
        json.dumps(
            {
                "base_manifest_sha256": base_manifest_hash,
                "selection_method": "greedy_max_focal_coverage_then_multihop_and_shared",
                "selected_context_ids": sorted(selected_set),
                "unresolved_context_ids": unresolved,
                "context_sha256": context_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    base_path = f"{bucket}/{prefix}/{dataset_id}"
    context_snapshot = {
        "path": f"{base_path}/citation-context-works-{context_hash}.jsonl",
        "sha256": context_hash,
        "bytes": len(context_jsonl),
        "record_count": len(final_context),
    }
    filesystem.create_dir(bucket, recursive=True)
    _write_immutable(filesystem, str(context_snapshot["path"]), context_jsonl)

    manifest: dict[str, Any] = {
        "schema_version": "openalex-citation-recapture-v1",
        "dataset_id": dataset_id,
        "source_dataset_id": base_manifest.get("dataset_id"),
        "source_manifest_uri": base_manifest_uri,
        "source_manifest_sha256": base_manifest_hash,
        "started_at": started_at,
        "completed_at": _now(),
        "duration_seconds": round(duration_seconds, 3),
        "license": "CC0-1.0",
        "selection": {
            "algorithm": "greedy_max_coverage_v1",
            "target_eligible_focal_coverage": target_coverage,
            "context_limit": context_limit,
            "direct_context_ids": plan["selected_ids"],
            "multihop_context_ids": secondary_ids,
            "shared_direct_context_ids": shared_ids,
            "coverage_repair_ids": coverage_repair_ids,
            "evicted_isolated_context_ids": evicted_isolated_ids,
            "selected_context_ids": sorted(selected_set),
            "attempted_context_ids": sorted(requested_ids),
            "direct_context_count": len(plan["selected_ids"]),
            "multihop_context_count": len(secondary_ids),
            "shared_direct_context_count": len(shared_ids),
            "coverage_repair_count": len(coverage_repair_ids),
            "reused_context_records": sum(work_id in old_context_by_id for work_id in selected_set),
            "requested_missing_context_records": sum(
                work_id not in old_context_by_id for work_id in selected_set
            ),
            "unresolved_context_ids": unresolved,
            "excluded_prior_unresolved_context_ids": sorted(known_unresolved),
            "selection_bias": (
                "Prioritizes records cited by many uncovered focal Works, then records that add "
                "two-hop focal paths, then highly shared direct citations; this favors citation "
                "connectivity and is not a representative sample of all references."
            ),
        },
        "source_response_pages": client.page_metadata,
        "source_response_bytes": sum(item["response_bytes"] for item in client.page_metadata),
        "api_usage": {
            "request_count": client.request_count,
            "request_cost_usd_from_response_headers": round(client.request_cost_usd, 8),
            "daily_budget_before": budget_before,
            "daily_budget_after": budget_after,
            "runner_max_cost_usd": max_api_cost_usd,
        },
        "raw_snapshots": {
            "focal": focal_snapshot,
            "citation_context": context_snapshot,
        },
        "record_counts": {
            "focal_works": len(focal),
            "citation_context_works": len(final_context),
            "selected_context_ids": len(selected_set),
            "unique_works": len(focal) + len(final_context),
            "unresolved_context_ids": len(unresolved),
        },
        "citation_connectivity": {"before": before, "after": after},
        "metrics": summarize_records(focal, final_context),
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_object_path = f"{base_path}/manifest-{manifest_hash}.json"
    _write_immutable(filesystem, manifest_object_path, manifest_bytes)
    manifest_uri = f"s3://{bucket}/{prefix}/{dataset_id}/manifest-{manifest_hash}.json"
    verified = replay_snapshot(filesystem, manifest_uri)
    return {
        **verified,
        "source_dataset_id": base_manifest.get("dataset_id"),
        "source_manifest_uri": base_manifest_uri,
        "duration_seconds": round(duration_seconds, 3),
        "source_response_bytes": manifest["source_response_bytes"],
        "api_usage": manifest["api_usage"],
        "citation_connectivity": manifest["citation_connectivity"],
        "selection": {
            key: value for key, value in manifest["selection"].items() if not key.endswith("_ids")
        },
    }


def _normalize_topic_id(topic_id: str) -> str:
    normalized = _short_work_id(topic_id.strip())
    if not normalized.startswith("T") or not normalized[1:].isdigit():
        raise AcquisitionError("Topic IDs must be OpenAlex T-prefixed numeric IDs.")
    return normalized


def _parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Acquire or replay bounded OpenAlex raw snapshots."
    )
    parser.add_argument("--topic-id", action="append", default=[])
    parser.add_argument("--from-year", type=int)
    parser.add_argument("--to-year", type=int)
    parser.add_argument("--focal-limit", type=int, default=100)
    parser.add_argument("--context-limit", type=int, default=5_000)
    parser.add_argument("--max-api-cost-usd", type=float, default=0.25)
    parser.add_argument("--bucket", default="graphfoundry-datasets")
    parser.add_argument("--prefix", default="openalex/acquisitions")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--replay-manifest")
    commands.add_argument("--analyze-citation-manifest")
    commands.add_argument("--improve-citation-manifest")
    parser.add_argument("--target-eligible-coverage", type=float, default=0.95)
    return parser.parse_args(arguments)


def acquire(arguments: Sequence[str] | None = None) -> dict[str, Any]:
    args = _parse_args(arguments)
    if args.analyze_citation_manifest:
        return analyze_citation_snapshot(s3_filesystem(), args.analyze_citation_manifest)
    if args.improve_citation_manifest:
        if not 0.0 < args.target_eligible_coverage <= 1.0:
            raise AcquisitionError("--target-eligible-coverage must be in (0, 1].")
        if args.max_api_cost_usd <= 0:
            raise AcquisitionError("--max-api-cost-usd must be greater than zero.")
        settings = load_settings()
        if settings.openalex_api_key is None:
            raise AcquisitionError("Set GF_OPENALEX_API_KEY before citation recapture.")
        return improve_citation_capture(
            s3_filesystem(),
            args.improve_citation_manifest,
            api_key=settings.openalex_api_key.get_secret_value(),
            max_api_cost_usd=args.max_api_cost_usd,
            target_coverage=args.target_eligible_coverage,
        )
    if args.replay_manifest:
        return replay_snapshot(s3_filesystem(), args.replay_manifest)

    settings = load_settings()
    if settings.openalex_api_key is None:
        raise AcquisitionError("Set GF_OPENALEX_API_KEY before live OpenAlex acquisition.")
    if not 1 <= args.focal_limit <= MAX_FOCAL_WORKS:
        raise AcquisitionError(f"--focal-limit must be between 1 and {MAX_FOCAL_WORKS}.")
    if not 0 <= args.context_limit <= MAX_CONTEXT_WORKS:
        raise AcquisitionError(f"--context-limit must be between 0 and {MAX_CONTEXT_WORKS}.")
    if not args.topic_id or args.from_year is None or args.to_year is None:
        raise AcquisitionError("Live acquisition requires --topic-id, --from-year and --to-year.")
    if args.from_year > args.to_year:
        raise AcquisitionError("--from-year must not exceed --to-year.")
    if args.max_api_cost_usd <= 0:
        raise AcquisitionError("--max-api-cost-usd must be greater than zero.")

    filesystem = s3_filesystem()
    topics = sorted({_normalize_topic_id(topic_id) for topic_id in args.topic_id})
    filter_value = (
        f"topics.id:{'|'.join(topics)},from_publication_date:{args.from_year}-01-01,"
        f"to_publication_date:{args.to_year}-12-31"
    )
    client = OpenAlexClient(settings.openalex_api_key.get_secret_value(), args.max_api_cost_usd)
    started_at = _now()
    started = time.monotonic()
    before_payload, _ = client.get_json("/rate-limit")
    budget_before = _safe_rate_limit(before_payload)
    client.set_budget(budget_before)
    focal = _fetch_work_pages(client, filter_value=filter_value, limit=args.focal_limit)
    context, missing_context_ids = _fetch_context_works(client, focal, args.context_limit)
    after_payload, _ = client.get_json("/rate-limit")
    budget_after = _safe_rate_limit(after_payload)
    duration_seconds = time.monotonic() - started

    focal_jsonl = canonical_jsonl(focal)
    context_jsonl = canonical_jsonl(context)
    focal_hash = hashlib.sha256(focal_jsonl).hexdigest()
    context_hash = hashlib.sha256(context_jsonl).hexdigest()
    acquisition = {
        "source": "OpenAlex",
        "license": "CC0-1.0",
        "endpoint": f"{API_ROOT}/works",
        "filter": filter_value,
        "topic_ids": topics,
        "from_year": args.from_year,
        "to_year": args.to_year,
        "sort": "publication_date:desc",
        "focal_limit": args.focal_limit,
        "citation_context_limit": args.context_limit,
        "context_policy": "sorted unique direct referenced_works IDs not already focal; no recursion",
        "selection_manifest_ids": sorted(
            record["id"] for record in focal if isinstance(record.get("id"), str)
        ),
        "citation_context_ids": sorted(
            record["id"] for record in context if isinstance(record.get("id"), str)
        ),
        "unresolved_context_ids": missing_context_ids,
    }
    dataset_id = hashlib.sha256(
        json.dumps(
            {
                "acquisition": acquisition,
                "focal_sha256": focal_hash,
                "context_sha256": context_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    base = f"{args.bucket}/{args.prefix}/{dataset_id}"
    raw_snapshots = {
        "focal": {
            "path": f"{base}/focal-works-{focal_hash}.jsonl",
            "sha256": focal_hash,
            "bytes": len(focal_jsonl),
            "record_count": len(focal),
        },
        "citation_context": {
            "path": f"{base}/citation-context-works-{context_hash}.jsonl",
            "sha256": context_hash,
            "bytes": len(context_jsonl),
            "record_count": len(context),
        },
    }
    filesystem.create_dir(args.bucket, recursive=True)
    _write_immutable(filesystem, raw_snapshots["focal"]["path"], focal_jsonl)
    _write_immutable(filesystem, raw_snapshots["citation_context"]["path"], context_jsonl)
    manifest: dict[str, Any] = {
        "schema_version": "openalex-acquisition-v1",
        "dataset_id": dataset_id,
        "acquisition": acquisition,
        "started_at": started_at,
        "completed_at": _now(),
        "duration_seconds": round(duration_seconds, 3),
        "source_response_pages": client.page_metadata,
        "source_response_bytes": sum(item["response_bytes"] for item in client.page_metadata),
        "raw_snapshots": raw_snapshots,
        "record_counts": {
            "focal_works": len(focal),
            "citation_context_works": len(context),
            "unique_works": len(focal) + len(context),
            "duplicate_focal_records_removed": max(
                0,
                sum(
                    item["record_count"]
                    for item in client.page_metadata
                    if item["kind"] == "focal_list"
                )
                - len(focal),
            ),
            "duplicate_context_records_removed": max(
                0,
                sum(
                    item["record_count"]
                    for item in client.page_metadata
                    if item["kind"] == "citation_context_batch"
                )
                - len(context),
            ),
        },
        "api_usage": {
            "request_count": client.request_count,
            "request_cost_usd_from_response_headers": round(client.request_cost_usd, 8),
            "daily_budget_before": budget_before,
            "daily_budget_after": budget_after,
            "runner_max_cost_usd": args.max_api_cost_usd,
        },
        "metrics": summarize_records(focal, context),
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_object_path = f"{base}/manifest-{manifest_hash}.json"
    _write_immutable(filesystem, manifest_object_path, manifest_bytes)
    manifest_uri = f"s3://{args.bucket}/{args.prefix}/{dataset_id}/manifest-{manifest_hash}.json"
    verified = replay_snapshot(filesystem, manifest_uri)
    return {
        **verified,
        "source_response_bytes": manifest["source_response_bytes"],
        "duration_seconds": round(duration_seconds, 3),
        "api_usage": manifest["api_usage"],
        **manifest["metrics"],
    }


def main() -> int:
    try:
        result = acquire()
    except (AcquisitionError, SettingsLoadError) as error:
        print(f"OpenAlex acquisition failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
