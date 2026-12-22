"""Offline citation graph measurements and bounded context selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from math import ceil
from typing import TypedDict, cast

Record = Mapping[str, object]


class GraphStats(TypedDict):
    nodes: int
    weakly_connected_components: int
    largest_weak_component_nodes: int
    isolated_nodes: int
    directed_two_hop_paths: int
    focal_works_with_two_hop_path: int


class CitationMetrics(TypedDict):
    focal_works: int
    focal_works_without_known_references: int
    eligible_focal_works: int
    focal_works_with_captured_outgoing_citation: int
    focal_works_with_references_outside_captured_graph_only: int
    unique_focal_reference_ids_outside_captured_graph: int
    overall_focal_coverage: float
    eligible_focal_coverage: float
    citation_edges: int
    focal_citation_edges: int
    shared_focal_citation_targets: int
    captured_shared_focal_citation_edges: int
    graph: GraphStats


class DirectContextSelection(TypedDict):
    selected_ids: list[str]
    selected_context_count: int
    available_direct_reference_candidates: int
    eligible_focal_works: int
    planned_direct_coverage: int
    target_focal_works: int
    target_coverage_met_with_primary_allocation: bool
    context_limit: int


def _references(record: Record) -> set[str]:
    value = record.get("referenced_works")
    if not isinstance(value, list):
        return set()
    return {item for item in cast(list[object], value) if isinstance(item, str) and item}


def _work_id(record: Record) -> str | None:
    value = record.get("id")
    return value if isinstance(value, str) and value else None


def _work_ids(records: Sequence[Record]) -> set[str]:
    return {work_id for record in records if (work_id := _work_id(record))}


def _covered_sources(coverage_by_target: Mapping[str, set[str]], targets: set[str]) -> set[str]:
    covered: set[str] = set()
    for target in targets:
        covered.update(coverage_by_target.get(target, set()))
    return covered


def citation_graph_metrics(
    focal_records: Sequence[Record],
    context_records: Sequence[Record],
) -> CitationMetrics:
    """Measure outgoing citation coverage and the captured directed/weak graph."""
    focal_ids = {work_id for record in focal_records if (work_id := _work_id(record))}
    records = [*focal_records, *context_records]
    records_by_id = {work_id: record for record in records if (work_id := _work_id(record))}
    node_ids = set(records_by_id)
    eligible_focal: set[str] = set()
    focal_with_captured_edge: set[str] = set()
    focal_without_known_references: set[str] = set()
    focal_with_no_captured_reference: set[str] = set()
    focal_references_outside_graph: set[str] = set()
    all_focal_reference_ids: set[str] = set()
    focal_reference_counts: dict[str, int] = defaultdict(int)
    edges: set[tuple[str, str]] = set()

    for source_id in focal_ids:
        source_record = records_by_id[source_id]
        references = _references(source_record)
        if not references:
            focal_without_known_references.add(source_id)
            continue
        eligible_focal.add(source_id)
        all_focal_reference_ids.update(references)
        for target_id in references:
            focal_reference_counts[target_id] += 1
            if target_id in node_ids:
                edges.add((source_id, target_id))
                focal_with_captured_edge.add(source_id)
            else:
                focal_references_outside_graph.add(target_id)
        if source_id not in focal_with_captured_edge:
            focal_with_no_captured_reference.add(source_id)

    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    weak_adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for source_id, record in records_by_id.items():
        for target_id in _references(record) & node_ids:
            edges.add((source_id, target_id))
            adjacency[source_id].add(target_id)
            weak_adjacency[source_id].add(target_id)
            weak_adjacency[target_id].add(source_id)

    isolated_nodes = sum(not neighbours for neighbours in weak_adjacency.values())
    seen: set[str] = set()
    component_sizes: list[int] = []
    for node_id in node_ids:
        if node_id in seen:
            continue
        stack = [node_id]
        seen.add(node_id)
        size = 0
        while stack:
            current = stack.pop()
            size += 1
            for neighbour in weak_adjacency[current] - seen:
                seen.add(neighbour)
                stack.append(neighbour)
        component_sizes.append(size)

    two_hop_path_count = 0
    focal_with_two_hop_path: set[str] = set()
    for source_id in focal_ids:
        source_has_two_hop_path = False
        for middle_id in adjacency[source_id]:
            target_count = len(adjacency[middle_id])
            if target_count:
                two_hop_path_count += target_count
                source_has_two_hop_path = True
        if source_has_two_hop_path:
            focal_with_two_hop_path.add(source_id)

    total_focal = len(focal_ids)
    eligible_count = len(eligible_focal)
    captured_count = len(focal_with_captured_edge)
    return {
        "focal_works": total_focal,
        "focal_works_without_known_references": len(focal_without_known_references),
        "eligible_focal_works": eligible_count,
        "focal_works_with_captured_outgoing_citation": captured_count,
        "focal_works_with_references_outside_captured_graph_only": len(
            focal_with_no_captured_reference
        ),
        "unique_focal_reference_ids_outside_captured_graph": len(
            all_focal_reference_ids - node_ids
        ),
        "overall_focal_coverage": captured_count / total_focal if total_focal else 0.0,
        "eligible_focal_coverage": (captured_count / eligible_count if eligible_count else 0.0),
        "citation_edges": len(edges),
        "focal_citation_edges": sum(1 for source_id, _ in edges if source_id in focal_ids),
        "shared_focal_citation_targets": sum(
            count > 1 for count in focal_reference_counts.values()
        ),
        "captured_shared_focal_citation_edges": sum(
            count
            for target_id, count in focal_reference_counts.items()
            if target_id in node_ids and count > 1
        ),
        "graph": {
            "nodes": len(node_ids),
            "weakly_connected_components": len(component_sizes),
            "largest_weak_component_nodes": max(component_sizes, default=0),
            "isolated_nodes": isolated_nodes,
            "directed_two_hop_paths": two_hop_path_count,
            "focal_works_with_two_hop_path": len(focal_with_two_hop_path),
        },
    }


def _greedy_cover(
    coverage_by_target: Mapping[str, set[str]],
    eligible_focal_ids: set[str],
    *,
    already_selected: set[str],
    limit: int,
    target_coverage: float,
) -> list[str]:
    """Greedily choose targets covering the most currently uncovered focal Works."""
    selected = set(already_selected)
    covered = _covered_sources(coverage_by_target, selected)
    result: list[str] = []
    target_count = ceil(len(eligible_focal_ids) * target_coverage)
    while len(result) < limit and len(covered) < target_count:
        candidates = [
            (target_id, source_ids)
            for target_id, source_ids in coverage_by_target.items()
            if target_id not in selected
        ]
        if not candidates:
            break
        target_id, source_ids = min(
            candidates,
            key=lambda item: (
                -len(item[1] - covered),
                -len(item[1]),
                item[0],
            ),
        )
        if not source_ids - covered:
            break
        selected.add(target_id)
        result.append(target_id)
        covered.update(source_ids)
    return result


def select_direct_context(
    focal_records: Sequence[Record],
    *,
    context_limit: int,
    target_coverage: float = 0.95,
    already_selected_ids: set[str] | None = None,
    excluded_target_ids: set[str] | None = None,
) -> DirectContextSelection:
    """Prioritize cited Works that cover distinct focal Works, then shared citations."""
    focal_ids = _work_ids(focal_records)
    selected = set(already_selected_ids or ())
    excluded = excluded_target_ids or set()
    eligible_focal_ids = {
        work_id for record in focal_records if (work_id := _work_id(record)) and _references(record)
    }
    coverage_by_target: dict[str, set[str]] = defaultdict(set)
    for record in focal_records:
        source_id = _work_id(record)
        if source_id is None:
            continue
        for target_id in _references(record) - excluded:
            coverage_by_target[target_id].add(source_id)

    selected.update(focal_ids)
    primary_limit = min(context_limit, max(1, int(context_limit * 0.8)))
    selected = _greedy_cover(
        coverage_by_target,
        eligible_focal_ids,
        already_selected=selected,
        limit=primary_limit,
        target_coverage=target_coverage,
    )
    covered_sources = _covered_sources(coverage_by_target, set(selected) | focal_ids)
    target_met = len(covered_sources) >= ceil(len(eligible_focal_ids) * target_coverage)
    if not target_met and len(selected) < context_limit:
        selected.extend(
            _greedy_cover(
                coverage_by_target,
                eligible_focal_ids,
                already_selected=set(selected) | focal_ids,
                limit=context_limit - len(selected),
                target_coverage=target_coverage,
            )
        )
        covered_sources = _covered_sources(coverage_by_target, set(selected) | focal_ids)

    return {
        "selected_ids": selected,
        "selected_context_count": len(selected),
        "available_direct_reference_candidates": len(coverage_by_target),
        "eligible_focal_works": len(eligible_focal_ids),
        "planned_direct_coverage": len(covered_sources),
        "target_focal_works": ceil(len(eligible_focal_ids) * target_coverage),
        "target_coverage_met_with_primary_allocation": target_met,
        "context_limit": context_limit,
    }


def select_multihop_context(
    focal_records: Sequence[Record],
    selected_context_records: Sequence[Record],
    *,
    already_selected_ids: set[str],
    limit: int,
    excluded_target_ids: set[str] | None = None,
) -> list[str]:
    """Select second-hop Works that add two-hop paths for the most focal Works."""
    if limit <= 0:
        return []
    records = [*focal_records, *selected_context_records]
    records_by_id = {work_id: record for record in records if (work_id := _work_id(record))}
    known_ids = set(records_by_id)
    focal_ids = _work_ids(focal_records)
    current_two_hop = citation_graph_metrics(focal_records, selected_context_records)["graph"]
    if current_two_hop["focal_works_with_two_hop_path"] >= len(focal_ids):
        uncovered: set[str] = set()
    else:
        covered_sources: set[str] = set()
        for record in focal_records:
            source_id = _work_id(record)
            if source_id is None:
                continue
            for first_hop in _references(record) & known_ids:
                if _references(records_by_id[first_hop]) & known_ids:
                    covered_sources.add(source_id)
                    break
        uncovered = focal_ids - covered_sources

    coverage_by_target: dict[str, set[str]] = defaultdict(set)
    excluded = excluded_target_ids or set()
    for source_id in uncovered:
        source_record = records_by_id[source_id]
        for first_hop in _references(source_record) & known_ids:
            for target_id in _references(records_by_id[first_hop]) - known_ids - excluded:
                coverage_by_target[target_id].add(source_id)
    return _greedy_cover(
        coverage_by_target,
        uncovered,
        already_selected=already_selected_ids,
        limit=limit,
        target_coverage=1.0,
    )


def select_shared_direct_context(
    focal_records: Sequence[Record],
    *,
    already_selected_ids: set[str],
    limit: int,
    excluded_target_ids: set[str] | None = None,
) -> list[str]:
    """Fill spare slots with direct references shared by the most focal Works."""
    if limit <= 0:
        return []
    focal_ids = _work_ids(focal_records)
    counts: dict[str, int] = defaultdict(int)
    for record in focal_records:
        for target_id in _references(record) - focal_ids:
            counts[target_id] += 1
    excluded = excluded_target_ids or set()
    candidates = sorted(
        (
            target_id
            for target_id in counts
            if target_id not in already_selected_ids and target_id not in excluded
        ),
        key=lambda target_id: (-counts[target_id], target_id),
    )
    return candidates[:limit]


def select_coverage_repairs(
    focal_records: Sequence[Record],
    context_records: Sequence[Record],
    *,
    target_coverage: float,
    excluded_target_ids: set[str] | None = None,
) -> list[str]:
    """Choose missing direct references for uncovered eligible focal Works."""
    focal_ids = _work_ids(focal_records)
    context_ids = _work_ids(context_records)
    known_ids = focal_ids | context_ids
    eligible = {
        work_id for record in focal_records if (work_id := _work_id(record)) and _references(record)
    }
    covered = {
        work_id
        for record in focal_records
        if (work_id := _work_id(record)) and _references(record) & known_ids
    }
    needed = max(0, ceil(len(eligible) * target_coverage) - len(covered))
    if needed == 0:
        return []
    uncovered = eligible - covered
    coverage_by_target: dict[str, set[str]] = defaultdict(set)
    for record in focal_records:
        source_id = _work_id(record)
        if source_id is None or source_id not in uncovered:
            continue
        for target_id in _references(record) - known_ids - (excluded_target_ids or set()):
            coverage_by_target[target_id].add(source_id)
    return _greedy_cover(
        coverage_by_target,
        uncovered,
        already_selected=known_ids,
        limit=needed,
        target_coverage=needed / len(uncovered) if uncovered else 1.0,
    )


def isolated_context_ids(
    focal_records: Sequence[Record],
    context_records: Sequence[Record],
) -> list[str]:
    """Return context records with no captured incoming or outgoing citation edges."""
    records = [*focal_records, *context_records]
    known_ids = _work_ids(records)
    referenced_ids = {
        target_id for record in records for target_id in _references(record) & known_ids
    }
    return sorted(
        work_id
        for record in context_records
        if (work_id := _work_id(record))
        and work_id not in referenced_ids
        and not (_references(record) & known_ids)
    )
