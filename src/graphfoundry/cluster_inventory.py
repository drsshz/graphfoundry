"""Print Ray node names, Docker-resolved hostnames, resources, and native IDs."""

import argparse
import sys
from collections.abc import Sequence

from graphfoundry.backends.ray import RayCoreRuntime
from graphfoundry.cluster.contracts import NodeInfo
from graphfoundry.cluster.inventory import render_inventory


def inventory(address: str) -> tuple[NodeInfo, ...]:
    """Connect to an existing cluster and return its node inventory."""
    runtime = RayCoreRuntime()
    runtime.connect(address)
    try:
        return runtime.snapshot().nodes
    finally:
        runtime.disconnect()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the human-readable cluster inventory command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--address",
        default="auto",
        help="Ray GCS address. Defaults to auto for use inside a Ray node.",
    )
    args = parser.parse_args(argv)
    try:
        nodes = inventory(args.address)
    except Exception as exc:  # noqa: BLE001
        print(f"Unable to read Ray cluster inventory: {type(exc).__name__}", file=sys.stderr)
        return 1

    print(render_inventory(nodes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
