"""Ray remote helpers imported by worker fault-injection tests."""

# Ray 2.61's remote decorator/actor stubs are incomplete for these test-only fixtures.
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

import os
import signal
import time
from pathlib import Path

import ray


def _terminate_ray_start_process() -> None:
    """Stop this node's supervised Ray process so init exits the worker container."""
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            arguments = [
                part.decode(errors="ignore") for part in path.read_bytes().split(bytes([0])) if part
            ]
        except OSError:
            continue
        if (
            len(arguments) >= 4
            and arguments[1].endswith("/ray")
            and arguments[2:4] == ["start", "--address=ray-head:6379"]
        ):
            os.kill(int(path.parent.name), signal.SIGKILL)
            while True:
                time.sleep(60)
    raise RuntimeError("could not find this worker's supervised Ray start process")


@ray.remote(num_cpus=0, max_restarts=0)
class AttemptRecorder:
    def __init__(self) -> None:
        self._nodes: list[str] = []

    def record(self, node_id: str) -> int:
        self._nodes.append(node_id)
        return len(self._nodes)

    def nodes(self) -> list[str]:
        return list(self._nodes)


@ray.remote(num_cpus=1, max_retries=1, retry_exceptions=False)
def kill_worker_container_on_first_attempt(recorder: AttemptRecorder) -> str:
    node_id = str(ray.get_runtime_context().get_node_id())
    attempt = ray.get(recorder.record.remote(node_id))
    if attempt == 1:
        _terminate_ray_start_process()
    return node_id


@ray.remote(num_cpus=1, max_restarts=1, max_task_retries=0)
class CrashableCounter:
    def __init__(self) -> None:
        self._value = 0

    def snapshot(self) -> tuple[int, str]:
        return self._value, str(ray.get_runtime_context().get_node_id())

    def increment(self, amount: int) -> tuple[int, str]:
        self._value += amount
        return self.snapshot()

    def terminate_worker(self) -> None:
        _terminate_ray_start_process()
