"""Real Ray Core integration tests for the private Compose cluster."""

# trunk-ignore-all(bandit/B101): Pytest assertions verify real cluster behavior.

from __future__ import annotations

import os
import subprocess  # trunk-ignore(bandit/B404): Fixed local CLI; no shell or user input.
import urllib.request
from collections.abc import Iterator

import pytest

from graphfoundry.backends.ray import RayCoreRuntime
from graphfoundry.cluster.contracts import (
    NodePlacement,
    NodeRole,
    PlacementGroupRequest,
    ResourceRequest,
    TaskOperation,
    TaskRequest,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def runtime() -> Iterator[RayCoreRuntime]:
    client = RayCoreRuntime()
    client.connect(os.environ.get("GF_RAY_ADDRESS", "127.0.0.1:6379"))
    yield client
    client.disconnect()


def test_cluster_has_expected_live_head_and_workers(runtime: RayCoreRuntime) -> None:
    expected_workers = int(os.environ.get("GF_EXPECTED_WORKERS", "2"))
    snapshot = runtime.snapshot()
    heads = [node for node in snapshot.alive_nodes if node.role is NodeRole.HEAD]

    assert len(heads) == 1
    assert len(snapshot.alive_workers) == expected_workers
    assert len({node.node_id for node in snapshot.alive_nodes}) == expected_workers + 1


def test_object_reference_round_trip(runtime: RayCoreRuntime) -> None:
    value = ("graphfoundry", 13, (2, 3, 5))
    reference = runtime.put(value)

    assert runtime.get(reference, timeout=10) == value


def test_distributed_tasks_use_two_workers_and_match_local_result(
    runtime: RayCoreRuntime,
) -> None:
    workers = runtime.snapshot().alive_workers
    assert len(workers) >= 2
    operands = (2, 3, 5, 7)
    references = [
        runtime.submit(
            TaskRequest(
                operation=TaskOperation.SUM_INTEGERS,
                operands=operands,
                resources=ResourceRequest(cpus=1),
                node_placement=NodePlacement(node_id=worker.node_id),
            )
        )
        for worker in workers[:2]
    ]
    results = [runtime.get(reference, timeout=30) for reference in references]

    assert {result.node_id for result in results} == {worker.node_id for worker in workers[:2]}
    assert {result.value for result in results} == {sum(operands)}


def test_stateful_actors_run_on_distinct_workers(runtime: RayCoreRuntime) -> None:
    workers = runtime.snapshot().alive_workers
    assert len(workers) >= 2
    actors = [
        runtime.create_counter(
            initial_value=4,
            resources=ResourceRequest(cpus=1),
            placement=NodePlacement(node_id=worker.node_id),
        )
        for worker in workers[:2]
    ]
    try:
        states = [runtime.increment_counter(actor, 3) for actor in actors]
        assert {state.node_id for state in states} == {worker.node_id for worker in workers[:2]}
        assert [state.value for state in states] == [7, 7]
        assert [runtime.counter_snapshot(actor).value for actor in actors] == [7, 7]
    finally:
        for actor in actors:
            runtime.stop_counter(actor)


def test_feasible_and_infeasible_placement_groups_are_bounded(
    runtime: RayCoreRuntime,
) -> None:
    feasible = runtime.create_placement_group(
        PlacementGroupRequest(bundles=(ResourceRequest(cpus=1),))
    )
    infeasible = runtime.create_placement_group(
        PlacementGroupRequest(bundles=(ResourceRequest(cpus=999),))
    )
    try:
        assert runtime.wait_placement_group(feasible, timeout=30)
        result = runtime.get(
            runtime.submit(
                TaskRequest(
                    operation=TaskOperation.SUM_INTEGERS,
                    operands=(10, 20),
                    resources=ResourceRequest(cpus=1),
                    placement_group=feasible,
                    bundle_index=0,
                )
            ),
            timeout=30,
        )
        assert result.value == 30
        assert not runtime.wait_placement_group(infeasible, timeout=2)
    finally:
        runtime.remove_placement_group(feasible)
        runtime.remove_placement_group(infeasible)


def test_cluster_inventory_command_reports_readable_names_and_node_ids(
    runtime: RayCoreRuntime,
) -> None:
    # trunk-ignore(bandit/B603,bandit/B607): Fixed installed CLI; no shell, user input, or PATH-derived arguments.
    completed = subprocess.run(
        ["graphfoundry-cluster-inventory", "--address", "127.0.0.1:6379"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = completed.stdout

    for column in ("NAME", "HOSTNAME", "IP", "ROLE", "RESOURCES", "NODE_ID"):
        assert column in output
    assert f"{len(runtime.snapshot().alive_nodes)} alive node(s)" in output
    for node in runtime.snapshot().alive_nodes:
        assert node.name in output
        assert node.node_id in output


def test_dashboard_is_accessible_without_project_authentication(runtime: RayCoreRuntime) -> None:
    url = "http://ray-head:8265/api/v0/nodes"
    # trunk-ignore(bandit/B310): Fixed internal dashboard endpoint; no user-controlled URL.
    with urllib.request.urlopen(url, timeout=5) as response:
        assert response.status == 200
        dashboard_body = response.read().decode("utf-8")
    for node in runtime.snapshot().alive_nodes:
        assert node.name in dashboard_body
        assert node.node_id in dashboard_body
