"""Pure acceptance checks for bounded OpenAlex snapshot serialization and metrics."""

# trunk-ignore-all(bandit/B101): Assertions verify deterministic snapshot and relationship metrics.

from __future__ import annotations

import json

import pytest

from graphfoundry.config import load_settings
from graphfoundry.datasets.openalex import (
    AcquisitionError,
    OpenAlexClient,
    canonical_jsonl,
    summarize_records,
)


def test_canonical_jsonl_deduplicates_and_is_order_independent() -> None:
    records = [
        {"id": "https://openalex.org/W2", "title": "Second", "updated_date": "2026-01-01"},
        {"id": "https://openalex.org/W1", "title": "Old", "updated_date": "2025-01-01"},
        {"id": "https://openalex.org/W1", "title": "New", "updated_date": "2026-01-01"},
    ]

    first = canonical_jsonl(records)
    second = canonical_jsonl(reversed(records))
    decoded = [json.loads(line) for line in first.splitlines()]

    assert first == second
    assert [record["id"] for record in decoded] == [
        "https://openalex.org/W1",
        "https://openalex.org/W2",
    ]
    assert decoded[0]["title"] == "New"


def test_relationship_metrics_count_only_captured_source_citations() -> None:
    focal = [
        {
            "id": "https://openalex.org/W1",
            "title": "Paper one",
            "publication_year": 2024,
            "type": "article",
            "authorships": [
                {
                    "author": {"id": "https://openalex.org/A1"},
                    "institutions": [{"id": "https://openalex.org/I1", "country_code": "US"}],
                }
            ],
            "topics": [{"id": "https://openalex.org/T1"}],
            "primary_location": {"source": {"id": "https://openalex.org/S1"}},
            "funders": [{"id": "https://openalex.org/F1"}],
            "referenced_works": ["https://openalex.org/W2", "https://openalex.org/W3"],
        }
    ]
    context = [
        {
            "id": "https://openalex.org/W2",
            "title": None,
            "publication_year": None,
            "type": "preprint",
            "referenced_works": [],
        }
    ]

    result = summarize_records(focal, context)

    assert result["unique_authors"] == 1
    assert result["unique_institutions"] == 1
    assert result["unique_topics"] == 1
    assert result["unique_venues"] == 1
    assert result["unique_funders"] == 1
    assert result["work_type_counts"] == {"article": 1, "preprint": 1}
    assert result["relationship_counts"] == {
        "HAS_AUTHORSHIP": 1,
        "BY_AUTHOR": 1,
        "AFFILIATED_WITH": 1,
        "HAS_TOPIC": 1,
        "PUBLISHED_IN": 1,
        "FUNDED_BY": 1,
        "IN_COUNTRY": 1,
        "CITES": 1,
    }
    assert result["citation_relationships"] == {
        "references_reported_by_acquired_works": 2,
        "references_within_acquired_work_set": 1,
        "focal_references_within_acquired_work_set": 1,
        "focal_works_with_at_least_one_captured_citation": 1,
    }
    assert result["missing_fields"]["title"] == 1
    assert result["missing_fields"]["funders"] == 1


def test_api_key_setting_is_secret_and_reads_the_required_environment_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GF_OPENALEX_API_KEY", "sample-secret")

    api_key = load_settings().openalex_api_key

    assert api_key is not None
    assert api_key.get_secret_value() == "sample-secret"
    assert "sample-secret" not in repr(api_key)


def test_openalex_client_stops_at_explicit_request_limit() -> None:
    client = OpenAlexClient("sample-secret", max_cost_usd=1.0, max_requests=1)
    client.request_count = 1

    with pytest.raises(AcquisitionError, match="request limit reached"):
        client.get_json("/works/W1")
