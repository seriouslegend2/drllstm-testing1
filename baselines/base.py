"""Scheduler interface used by the P1 benchmark harness.

All baselines and the DRL adapter implement this so ``bench/compare.py`` can
treat them uniformly.

Design notes
------------
- ``assign`` is **online**: one task at a time, the scheduler returns a
  node_id. This matches how the DRL agent operates and keeps the comparison
  fair.
- Batch planners (GA, potential-game) buffer tasks internally and release
  assignments in chunks; they still honour the online contract externally.
- ``reset`` is called once per run with a deterministic seed so that a
  scheduler's internal RNG does not drift across sweeps.
- ``on_complete`` is a feedback hook (latency, miss, etc.) invoked by the
  simulator when the task finishes. Stateless baselines ignore it; DRL uses
  it to emit training signal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from fog_node.fog_node import FogNode
    from utils.task import Task


@dataclass
class NodeSnapshot:
    """Read-only view of a node's simulator state passed to ``assign``."""

    node_id: int
    cpu_clock_speed: float
    distance: float
    bandwidth: float
    link_failure_rate: float
    node_failure_rate: float
    busy_until: float  # simulator clock at which node next becomes idle
    queue_depth: int  # number of tasks ahead in its FCFS queue
    assignments_so_far: int  # total tasks routed here this run
    active: bool = True  # P3: False if node is currently churned-out


@dataclass
class CompletionRecord:
    """Passed back to ``on_complete`` once a task finishes."""

    task_id: int
    node_id: int
    arrival_time: float
    start_time: float
    completion_time: float
    wait_time: float
    service_time: float
    missed_deadline: bool


class Scheduler(ABC):
    """Base class every baseline / DRL wrapper inherits from."""

    #: Human-readable tag used in result tables / plots.
    name: str = "scheduler"

    def reset(self, nodes: "List[FogNode]", seed: int) -> None:  # noqa: D401
        """Reset all internal state for a fresh run. Default is no-op."""
        return None

    @abstractmethod
    def assign(
        self,
        task: "Task",
        nodes: "List[FogNode]",
        snapshots: List[NodeSnapshot],
        sim_time: float,
    ) -> int:
        """Return the ``node_id`` this task should go to."""
        raise NotImplementedError

    def on_complete(self, record: CompletionRecord) -> None:
        """Optional feedback hook. Baselines usually ignore this."""
        return None
