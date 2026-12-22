"""Typed, backend-neutral contracts for trusted distributed workloads."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol, TypeVar

T = TypeVar("T")


class NodeRole(StrEnum):
    """Role of a node in the cluster."""

    HEAD = "head"
    WORKER = "worker"


class NodeStatus(StrEnum):
    """Observed node lifecycle state."""

    ALIVE = "ALIVE"
    DEAD = "DEAD"


class TaskOperation(StrEnum):
    """Small allowlist of framework-neutral runtime probe operations."""

    NODE_IDENTITY = "node_identity"
    SUM_INTEGERS = "sum_integers"


class PlacementStrategy(StrEnum):
    """Supported placement group packing policies."""

    PACK = "PACK"
    SPREAD = "SPREAD"
    STRICT_PACK = "STRICT_PACK"
    STRICT_SPREAD = "STRICT_SPREAD"


@dataclass(frozen=True, slots=True)
class NodeInfo:
    """A sanitized node record independent of any Ray data type."""

    node_id: str
    name: str
    hostname: str
    address: str
    role: NodeRole
    status: NodeStatus
    resources: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class ClusterSnapshot:
    """Point-in-time cluster membership and logical resources."""

    nodes: tuple[NodeInfo, ...]

    @property
    def alive_nodes(self) -> tuple[NodeInfo, ...]:
        """Return nodes currently reported as alive."""

        return tuple(node for node in self.nodes if node.status is NodeStatus.ALIVE)

    @property
    def alive_workers(self) -> tuple[NodeInfo, ...]:
        """Return currently alive workers."""

        return tuple(node for node in self.alive_nodes if node.role is NodeRole.WORKER)


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    """A small logical resource request for a trusted runtime operation."""

    cpus: float = 1.0
    memory_bytes: int = 0
    custom_resources: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.cpus) or self.cpus < 0:
            raise ValueError("cpus must be a finite non-negative number")
        if self.memory_bytes < 0:
            raise ValueError("memory_bytes must be non-negative")
        names: set[str] = set()
        for name, quantity in self.custom_resources:
            if not name or name in names:
                raise ValueError("custom resource names must be non-empty and unique")
            if not math.isfinite(quantity) or quantity <= 0:
                raise ValueError("custom resource quantities must be finite and positive")
            names.add(name)


@dataclass(frozen=True, slots=True)
class NodePlacement:
    """Optional node preference for a trusted scheduling probe."""

    node_id: str
    soft: bool = False

    def __post_init__(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must not be empty")


@dataclass(frozen=True, slots=True)
class PlacementGroupRequest:
    """Logical resource bundles and strategy for a placement group."""

    bundles: tuple[ResourceRequest, ...]
    strategy: PlacementStrategy = PlacementStrategy.PACK

    def __post_init__(self) -> None:
        if not self.bundles:
            raise ValueError("a placement group must contain at least one bundle")


@dataclass(frozen=True, slots=True)
class ObjectReference[T]:
    """Opaque reference to a backend-managed object-store value."""

    _handle: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ActorReference:
    """Opaque handle to a backend-managed stateful counter actor."""

    _handle: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class PlacementGroupReference:
    """Opaque handle to a backend-managed placement group."""

    _handle: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Allowlisted runtime probe request; never accepts executable callables."""

    operation: TaskOperation
    operands: tuple[int, ...] = ()
    resources: ResourceRequest = ResourceRequest()
    node_placement: NodePlacement | None = None
    placement_group: PlacementGroupReference | None = None
    bundle_index: int = -1

    def __post_init__(self) -> None:
        if self.operation is TaskOperation.NODE_IDENTITY and self.operands:
            raise ValueError("node identity requests do not accept operands")
        if self.node_placement is not None and self.placement_group is not None:
            raise ValueError("node affinity and placement group cannot be combined")
        if self.bundle_index < -1:
            raise ValueError("bundle_index must be -1 or a non-negative index")
        if self.placement_group is None and self.bundle_index != -1:
            raise ValueError("bundle_index requires a placement group")


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Result and observed placement of an allowlisted task."""

    operation: TaskOperation
    node_id: str
    node_name: str
    value: int | None


@dataclass(frozen=True, slots=True)
class ActorSnapshot:
    """In-memory counter state and the node currently hosting its actor."""

    value: int
    node_id: str
    node_name: str


class DistributedRuntime(Protocol):
    """Narrow runtime API used by trusted GraphFoundry composition roots."""

    def connect(self, address: str) -> None:
        """Connect to an existing cluster; never start a local cluster implicitly."""
        ...

    def disconnect(self) -> None:
        """Disconnect this driver from its cluster."""
        ...

    def snapshot(self) -> ClusterSnapshot:
        """Read current and historical node membership and resources."""
        ...

    def put(self, value: T) -> ObjectReference[T]:
        """Place a serializable value in the backend object store."""
        ...

    def submit(self, request: TaskRequest) -> ObjectReference[TaskResult]:
        """Submit an allowlisted task with declared placement and resources."""
        ...

    def get(self, reference: ObjectReference[T], timeout: float | None = None) -> T:
        """Resolve an object reference with an optional bounded timeout."""
        ...

    def create_counter(
        self,
        initial_value: int = 0,
        resources: ResourceRequest = ResourceRequest(),
        placement: NodePlacement | None = None,
    ) -> ActorReference:
        """Create a process-local stateful counter actor."""
        ...

    def increment_counter(self, actor: ActorReference, amount: int = 1) -> ActorSnapshot:
        """Increment a stateful actor and return its current host identity."""
        ...

    def counter_snapshot(self, actor: ActorReference) -> ActorSnapshot:
        """Read state from a stateful counter actor."""
        ...

    def stop_counter(self, actor: ActorReference) -> None:
        """Stop a counter actor and release its resources."""
        ...

    def create_placement_group(
        self,
        request: PlacementGroupRequest,
    ) -> PlacementGroupReference:
        """Request a group of resources from the cluster scheduler."""
        ...

    def wait_placement_group(
        self,
        placement_group: PlacementGroupReference,
        timeout: float,
    ) -> bool:
        """Wait at most timeout seconds for group readiness."""
        ...

    def remove_placement_group(self, placement_group: PlacementGroupReference) -> None:
        """Remove a placement group and release its reserved resources."""
        ...
