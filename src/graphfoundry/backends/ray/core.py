"""Ray Core implementation of the narrow GraphFoundry runtime contract."""

# Ray's remote handles and State API lack complete strict Pyright stubs in 2.61.
# This adapter isolates those dynamic values; public GraphFoundry contracts stay typed.
# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from __future__ import annotations

import logging
import socket
from typing import Any, Protocol, TypeVar, cast

import ray
from ray.exceptions import GetTimeoutError
from ray.util.placement_group import PlacementGroup, placement_group, remove_placement_group
from ray.util.scheduling_strategies import (
    NodeAffinitySchedulingStrategy,
    PlacementGroupSchedulingStrategy,
)
from ray.util.state import list_nodes

from graphfoundry.cluster.contracts import (
    ActorReference,
    ActorSnapshot,
    ClusterSnapshot,
    NodeInfo,
    NodePlacement,
    NodeRole,
    NodeStatus,
    ObjectReference,
    PlacementGroupReference,
    PlacementGroupRequest,
    ResourceRequest,
    TaskOperation,
    TaskRequest,
    TaskResult,
)

T = TypeVar("T")


class _HandleCarrier(Protocol):
    @property
    def _handle(self) -> object: ...


class _RayNodeRecord(Protocol):
    node_id: str
    node_name: str | None
    node_ip: str
    is_head_node: bool
    state: str
    resources_total: dict[str, float]


@ray.remote
def _execute_probe(request: TaskRequest) -> TaskResult:
    context = ray.get_runtime_context()
    node_id = str(context.get_node_id())
    node_name = socket.gethostname()
    result = sum(request.operands) if request.operation is TaskOperation.SUM_INTEGERS else None
    return TaskResult(
        operation=request.operation,
        node_id=node_id,
        node_name=node_name,
        value=result,
    )


@ray.remote
class _CounterActor:
    def __init__(self, value: int) -> None:
        self._value = value

    def increment(self, amount: int) -> ActorSnapshot:
        self._value += amount
        return self.snapshot()

    def snapshot(self) -> ActorSnapshot:
        context = ray.get_runtime_context()
        return ActorSnapshot(
            value=self._value,
            node_id=str(context.get_node_id()),
            node_name=socket.gethostname(),
        )


class RayCoreRuntime:
    """Ray-backed trusted runtime adapter; construction has no Ray side effects."""

    def __init__(self) -> None:
        self._address: str | None = None
        self._connected = False

    def connect(self, address: str) -> None:
        if not address:
            raise ValueError("an existing Ray cluster address is required")
        if ray.is_initialized():
            raise RuntimeError("Ray is already initialized in this process")
        ray.init(address=address, log_to_driver=False, logging_level=logging.ERROR)
        self._address = address
        self._connected = True

    def disconnect(self) -> None:
        if self._connected:
            ray.shutdown()
            self._connected = False
            self._address = None

    def snapshot(self) -> ClusterSnapshot:
        address = self._require_connection()
        records = cast(list[_RayNodeRecord], list_nodes(address=address, detail=True))
        nodes: list[NodeInfo] = []
        for record in records:
            role = NodeRole.HEAD if record.is_head_node else NodeRole.WORKER
            node_id = record.node_id
            fallback = f"ray-{role.value}-{node_id[:8]}"
            nodes.append(
                NodeInfo(
                    node_id=node_id,
                    name=record.node_name or fallback,
                    hostname=_resolve_hostname(record.node_ip, fallback),
                    address=record.node_ip,
                    role=role,
                    status=NodeStatus(record.state),
                    resources=tuple(sorted(record.resources_total.items())),
                )
            )
        return ClusterSnapshot(nodes=tuple(nodes))

    def put(self, value: T) -> ObjectReference[T]:
        self._require_connection()
        return ObjectReference(_handle=ray.put(value))

    def submit(self, request: TaskRequest) -> ObjectReference[TaskResult]:
        self._require_connection()
        options = _resource_options(request.resources)
        if request.node_placement is not None:
            options["scheduling_strategy"] = _node_strategy(request.node_placement)
        elif request.placement_group is not None:
            options["scheduling_strategy"] = PlacementGroupSchedulingStrategy(
                placement_group=cast(PlacementGroup, _backend_handle(request.placement_group)),
                placement_group_bundle_index=request.bundle_index,
            )
        reference = _execute_probe.options(**options).remote(request)
        return ObjectReference(_handle=reference)

    def get(self, reference: ObjectReference[T], timeout: float | None = None) -> T:
        self._require_connection()
        value = ray.get(cast(ray.ObjectRef[Any], _backend_handle(reference)), timeout=timeout)
        return cast(T, value)

    def create_counter(
        self,
        initial_value: int = 0,
        resources: ResourceRequest | None = None,
        placement: NodePlacement | None = None,
    ) -> ActorReference:
        self._require_connection()
        options = _resource_options(resources or ResourceRequest())
        if placement is not None:
            options["scheduling_strategy"] = _node_strategy(placement)
        actor = _CounterActor.options(**options).remote(initial_value)
        return ActorReference(_handle=actor)

    def increment_counter(self, actor: ActorReference, amount: int = 1) -> ActorSnapshot:
        self._require_connection()
        handle = cast(Any, _backend_handle(actor))
        return cast(ActorSnapshot, ray.get(handle.increment.remote(amount)))

    def counter_snapshot(self, actor: ActorReference) -> ActorSnapshot:
        self._require_connection()
        handle = cast(Any, _backend_handle(actor))
        return cast(ActorSnapshot, ray.get(handle.snapshot.remote()))

    def stop_counter(self, actor: ActorReference) -> None:
        self._require_connection()
        ray.kill(cast(Any, _backend_handle(actor)), no_restart=True)

    def create_placement_group(
        self,
        request: PlacementGroupRequest,
    ) -> PlacementGroupReference:
        self._require_connection()
        bundles = [_bundle_resources(bundle) for bundle in request.bundles]
        group = placement_group(bundles, strategy=request.strategy.value)
        return PlacementGroupReference(_handle=group)

    def wait_placement_group(
        self,
        placement_group_reference: PlacementGroupReference,
        timeout: float,
    ) -> bool:
        self._require_connection()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        group = cast(PlacementGroup, _backend_handle(placement_group_reference))
        try:
            ray.get(group.ready(), timeout=timeout)
        except GetTimeoutError:
            return False
        return True

    def remove_placement_group(self, placement_group_reference: PlacementGroupReference) -> None:
        self._require_connection()
        remove_placement_group(cast(PlacementGroup, _backend_handle(placement_group_reference)))

    def _require_connection(self) -> str:
        if not self._connected or self._address is None:
            raise RuntimeError("connect to an existing Ray cluster before using the runtime")
        return self._address


def _resource_options(resources: ResourceRequest) -> dict[str, Any]:
    options: dict[str, Any] = {
        "num_cpus": resources.cpus,
        "resources": dict(resources.custom_resources),
    }
    if resources.memory_bytes:
        options["memory"] = resources.memory_bytes
    return options


def _bundle_resources(resources: ResourceRequest) -> dict[str, float]:
    bundle: dict[str, float] = {"CPU": resources.cpus}
    if resources.memory_bytes:
        bundle["memory"] = float(resources.memory_bytes)
    bundle.update(resources.custom_resources)
    return bundle


def _node_strategy(placement: NodePlacement) -> NodeAffinitySchedulingStrategy:
    return NodeAffinitySchedulingStrategy(node_id=placement.node_id, soft=placement.soft)


def _backend_handle(reference: _HandleCarrier) -> object:
    return reference._handle  # pyright: ignore[reportPrivateUsage]


def _resolve_hostname(address: str, fallback: str) -> str:
    try:
        return socket.gethostbyaddr(address)[0].rstrip(".")
    except OSError:
        return fallback
