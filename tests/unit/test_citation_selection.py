"""Behavioral checks for citation coverage and graph reachability metrics."""

# trunk-ignore-all(bandit/B101): Assertions verify graph and selection behavior.

from __future__ import annotations

from graphfoundry.datasets.citations import (
    citation_graph_metrics,
    isolated_context_ids,
    select_coverage_repairs,
    select_direct_context,
    select_multihop_context,
)


def test_metrics_distinguish_missing_references_from_uncaptured_references() -> None:
    focal: list[dict[str, object]] = [
        {"id": "f1", "referenced_works": ["c1", "outside"]},
        {"id": "f2", "referenced_works": []},
        {"id": "f3", "referenced_works": ["outside-2"]},
    ]
    context: list[dict[str, object]] = [{"id": "c1", "referenced_works": ["f2"]}]

    metrics = citation_graph_metrics(focal, context)

    assert metrics["focal_works_without_known_references"] == 1
    assert metrics["eligible_focal_works"] == 2
    assert metrics["focal_works_with_captured_outgoing_citation"] == 1
    assert metrics["focal_works_with_references_outside_captured_graph_only"] == 1
    assert metrics["unique_focal_reference_ids_outside_captured_graph"] == 2
    assert metrics["overall_focal_coverage"] == 1 / 3
    assert metrics["eligible_focal_coverage"] == 0.5
    assert metrics["citation_edges"] == 2
    assert metrics["graph"] == {
        "nodes": 4,
        "weakly_connected_components": 2,
        "largest_weak_component_nodes": 3,
        "isolated_nodes": 1,
        "directed_two_hop_paths": 1,
        "focal_works_with_two_hop_path": 1,
    }


def test_greedy_direct_selection_covers_more_focal_works_first() -> None:
    focal: list[dict[str, object]] = [
        {"id": "f1", "referenced_works": ["a", "b"]},
        {"id": "f2", "referenced_works": ["a"]},
        {"id": "f3", "referenced_works": ["b", "c"]},
    ]

    selection = select_direct_context(focal, context_limit=2)

    assert selection["selected_ids"] == ["a", "b"]
    assert selection["planned_direct_coverage"] == 3
    assert selection["target_coverage_met_with_primary_allocation"] is False


def test_direct_selection_skips_previously_unresolved_work_ids() -> None:
    focal: list[dict[str, object]] = [{"id": "f1", "referenced_works": ["unresolved", "available"]}]

    selection = select_direct_context(
        focal,
        context_limit=1,
        excluded_target_ids={"unresolved"},
    )

    assert selection["selected_ids"] == ["available"]


def test_multihop_selection_adds_recorded_second_hop_target() -> None:
    focal: list[dict[str, object]] = [{"id": "f1", "referenced_works": ["c1"]}]
    context: list[dict[str, object]] = [{"id": "c1", "referenced_works": ["c2"]}]

    selected = select_multihop_context(
        focal,
        context,
        already_selected_ids={"c1"},
        limit=1,
    )

    assert selected == ["c2"]


def test_coverage_repairs_target_only_uncovered_eligible_focal_works() -> None:
    focal: list[dict[str, object]] = [
        {"id": "f1", "referenced_works": ["c1", "outside-1"]},
        {"id": "f2", "referenced_works": ["outside-2"]},
    ]
    context: list[dict[str, object]] = [
        {"id": "c1", "referenced_works": []},
        {"id": "isolated", "referenced_works": []},
    ]

    selected = select_coverage_repairs(focal, context, target_coverage=1.0)

    assert selected == ["outside-2"]
    assert isolated_context_ids(focal, context) == ["isolated"]
