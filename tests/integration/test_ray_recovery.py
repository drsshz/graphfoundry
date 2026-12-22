"""Opt-in fault injection proving Ray task retry and actor restart semantics."""

# trunk-ignore-all(bandit/B101): Pytest assertions verify distributed recovery behavior.

# Ray 2.61's remote decorator/State API stubs are incomplete in this integration module.
# Production code remains under strict Pyright checking.
# pyright: reportUnknownParameterType=false
# pyright: reportGeneralTypeIssues=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnnecessaryComparison=false
# pyright: reportFunctionMemberAccess=false
# pyright: reportArgumentType=false
# pyright: reportAssignmentType=false

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import ray
from ray.exceptions import RayActorError
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from ray_faults import (
    AttemptRecorder,
    CrashableCounter,
    kill_worker_container_on_first_attempt,
)

pytestmark = [pytest.mark.integration, pytest.mark.fault]


@pytest.fixture(scope="module", autouse=True)
def connect_existing_cluster() -> Iterator[None]:
    if not ray.is_initialized():
        ray.init(
            address=os.environ.get("GF_RAY_ADDRESS", "127.0.0.1:6379"),
            log_to_driver=False,
            runtime_env={"working_dir": str(Path(__file__).resolve().parent)},
        )
    yield
    ray.shutdown()


def _require_fault_opt_in() -> None:
    if os.environ.get("GF_ENABLE_FAULT_TESTS") != "1":
        pytest.skip("set GF_ENABLE_FAULT_TESTS=1 to intentionally restart Ray worker containers")


def _worker_ids() -> set[str]:
    return {
        node["NodeID"]
        for node in ray.nodes()
        if node["Alive"] and not node.get("Resources", {}).get("node:__internal_head__")
    }


def _wait_for_replacement(previous: set[str], deadline_seconds: float = 120) -> set[str]:
    deadline = time.monotonic() + deadline_seconds
    while time.monotonic() < deadline:
        alive = _worker_ids()
        if len(alive) >= 2 and alive - previous:
            return alive
        time.sleep(2)
    raise AssertionError(
        "two alive workers including a replacement did not register before deadline"
    )


def _wait_for_node_removal(node_id: str, deadline_seconds: float = 120) -> None:
    deadline = time.monotonic() + deadline_seconds
    while time.monotonic() < deadline:
        if node_id not in _worker_ids():
            return
        time.sleep(2)
    raise AssertionError(f"terminated node {node_id} remained alive beyond the deadline")


def test_task_retries_after_controlled_worker_container_termination() -> None:
    _require_fault_opt_in()
    before = _worker_ids()
    nodes = ray.nodes()
    head = next(
        node
        for node in nodes
        if node["Alive"] and node.get("Resources", {}).get("node:__internal_head__")
    )
    recorder = AttemptRecorder.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=head["NodeID"], soft=False)
    ).remote()
    try:
        result = ray.get(kill_worker_container_on_first_attempt.remote(recorder), timeout=180)
        attempts = ray.get(recorder.nodes.remote(), timeout=10)
        assert len(attempts) == 2
        assert attempts[0] in before
        assert result == attempts[1]
        assert result != attempts[0]
        _wait_for_replacement(before)
        _wait_for_node_removal(attempts[0])
    finally:
        ray.kill(recorder, no_restart=True)


def test_stateful_actor_restarts_after_worker_termination_without_state_recovery() -> None:
    _require_fault_opt_in()
    before = _worker_ids()
    assert len(before) >= 2
    initial_node = sorted(before)[0]
    actor = CrashableCounter.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=initial_node, soft=True)
    ).remote()
    try:
        initial_value, hosted_node = ray.get(actor.increment.remote(5), timeout=30)
        assert initial_value == 5
        with contextlib.suppress(RayActorError):
            ray.get(actor.terminate_worker.remote(), timeout=30)

        deadline = time.monotonic() + 120
        recovered: tuple[int, str] | None = None
        while time.monotonic() < deadline:
            try:
                candidate = ray.get(actor.snapshot.remote(), timeout=5)
            except RayActorError:
                time.sleep(2)
                continue
            if candidate[1] != hosted_node:
                recovered = candidate
                break
            time.sleep(2)

        assert recovered is not None
        assert recovered[0] == 0
        assert recovered[1] not in {hosted_node}
        assert len(_wait_for_replacement(before)) >= 2
        _wait_for_node_removal(hosted_node)
    finally:
        ray.kill(actor, no_restart=True)
