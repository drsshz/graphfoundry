"""Backend-neutral rendering for human-readable cluster inventory."""

from collections.abc import Sequence

from graphfoundry.cluster.contracts import ClusterSnapshot, NodeInfo, NodeRole, NodeStatus


def _format_resources(resources: tuple[tuple[str, float], ...]) -> str:
    visible = sorted(
        (name, value) for name, value in resources if not name.startswith("node:") and value > 0
    )
    parts: list[str] = []
    for name, value in visible:
        if name in {"memory", "object_store_memory"}:
            parts.append(f"{name}={value / 1024**3:.2f}GiB")
        else:
            parts.append(f"{name}={value:g}")
    return ", ".join(parts)


def render_inventory(nodes: Sequence[NodeInfo] | ClusterSnapshot) -> str:
    """Render live nodes, including a valid header when the cluster has no live nodes."""
    if isinstance(nodes, ClusterSnapshot):
        live_nodes = nodes.alive_nodes
    else:
        live_nodes = tuple(node for node in nodes if node.status is NodeStatus.ALIVE)

    headers = ("NAME", "HOSTNAME", "IP", "ROLE", "RESOURCES", "NODE_ID")
    rows = [
        (
            node.name or f"ray-{node.role.value}-{node.node_id[:8]}",
            node.hostname,
            node.address,
            node.role.value,
            _format_resources(node.resources),
            node.node_id,
        )
        for node in live_nodes
    ]
    widths = [
        max([len(header), *(len(row[index]) for row in rows)])
        for index, header in enumerate(headers)
    ]
    lines = ["  ".join(header.ljust(widths[index]) for index, header in enumerate(headers))]
    for row in sorted(rows, key=lambda item: (item[3] != NodeRole.HEAD.value, item[0])):
        lines.append("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
    lines.append(f"{len(live_nodes)} alive node(s)")
    return "\n".join(lines)
