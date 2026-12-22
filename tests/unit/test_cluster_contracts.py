"""Backend-neutral runtime contract and inventory tests."""

# trunk-ignore-all(bandit/B101): Pytest assertions verify public runtime contracts.

# The fake adapter intentionally carries opaque handles without exposing them publicly.
# pyright: reportPrivateUsage=false

import ast
from pathlib import Path
from typing import TypeVar, cast

from graphfoundry.cluster.contracts import (
    ClusterSnapshot,
    NodeInfo,
    NodeRole,
    NodeStatus,
    ObjectReference,
    TaskOperation,
    TaskRequest,
    TaskResult,
)
from graphfoundry.cluster.inventory import render_inventory

T = TypeVar("T")


class FakeRuntime:
    """Tiny in-process adapter used without importing or starting Ray."""

    def submit(self, request: TaskRequest) -> ObjectReference[TaskResult]:
        value = sum(request.operands) if request.operation is TaskOperation.SUM_INTEGERS else None
        return ObjectReference(
            _handle=TaskResult(
                operation=request.operation,
                node_id="fake-node",
                node_name="fake-worker",
                value=value,
            )
        )

    def get(self, reference: ObjectReference[T], timeout: float | None = None) -> T:
        del timeout
        return cast(T, reference._handle)


def test_backend_neutral_cluster_package_does_not_import_ray() -> None:
    cluster_dir = Path(__file__).parents[2] / "src" / "graphfoundry" / "cluster"
    for path in cluster_dir.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports_ray = any(
            (isinstance(node, ast.Import) and any(alias.name == "ray" for alias in node.names))
            or (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and node.module.split(".", maxsplit=1)[0] == "ray"
            )
            for node in ast.walk(tree)
        )
        assert not imports_ray, f"backend-neutral module imports Ray: {path.name}"


def test_fake_runtime_executes_a_typed_task_without_ray() -> None:
    runtime = FakeRuntime()
    reference = runtime.submit(
        TaskRequest(operation=TaskOperation.SUM_INTEGERS, operands=(1, 2, 3, 4))
    )

    assert runtime.get(reference).value == 10


def test_empty_cluster_inventory_has_a_header_and_zero_count() -> None:
    output = render_inventory(ClusterSnapshot(nodes=()))

    assert output.splitlines() == [
        "NAME  HOSTNAME  IP  ROLE  RESOURCES  NODE_ID",
        "0 alive node(s)",
    ]


def test_inventory_omits_dead_nodes_and_formats_live_resources() -> None:
    head = NodeInfo(
        node_id="head-id",
        name="graphfoundry-ray-head",
        hostname="head.local",
        address="192.0.2.1",
        role=NodeRole.HEAD,
        status=NodeStatus.ALIVE,
        resources=(("CPU", 0.0), ("object_store_memory", 268435456.0)),
    )
    dead_worker = NodeInfo(
        node_id="old-worker-id",
        name="ray-worker-old",
        hostname="old-worker",
        address="192.0.2.2",
        role=NodeRole.WORKER,
        status=NodeStatus.DEAD,
        resources=(("CPU", 2.0),),
    )

    output = render_inventory((dead_worker, head))

    assert "graphfoundry-ray-head" in output
    assert "object_store_memory=0.25GiB" in output
    assert "old-worker-id" not in output
    assert output.endswith("1 alive node(s)")
