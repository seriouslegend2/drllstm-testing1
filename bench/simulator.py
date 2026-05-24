"""Discrete-event fog-scheduling simulator.

P1: FCFS per-node queues, deterministic service time.
P3: Optional dynamic node churn driven by :class:`fog_head.node_pool.NodePool`.

Model
-----
* 1 queue per node, FCFS. ``busy_until[n]`` is the simulator clock at which
  node ``n`` finishes its current head-of-line task.
* Tasks arrive at ``task.arrival_time``; the simulator sorts them once and
  processes them in arrival order.
* For each arrival, the scheduler returns a ``node_id``. Wait time is
  ``max(0, busy_until[n] - arrival)``, service time is
  ``transmission + processing + propagation``.
* A task ``missed_deadline`` if it has a populated ``deadline`` attribute
  and ``completion > deadline``.

Churn (P3)
~~~~~~~~~~
If a :class:`NodePool` is passed, the simulator ticks it before each
arrival. Nodes can activate / deactivate over time. When a node deactivates
while tasks are still pending, those tasks are migrated to the nearest
still-active node (lowest-latency re-assignment). The active mask is
exposed to schedulers via :attr:`NodeSnapshot.active` and
:meth:`DRLAgent.set_active_mask`.
"""

from __future__ import annotations

import copy
import heapq
from dataclasses import dataclass, field
from typing import List, Optional

from baselines.base import CompletionRecord, NodeSnapshot, Scheduler
from config import SPEED_OF_LIGHT
from fog_node.fog_node import FogNode
from fog_head.node_pool import NodePool
from models.delay_model import (
    calculate_processing_time,
    calculate_transmission_time,
)
from models.priority_model import calculate_deadline
from utils.task import Task


def _service_time(task: Task, node: FogNode) -> float:
    return (
        calculate_transmission_time(task, node)
        + calculate_processing_time(task, node)
        + node.distance / SPEED_OF_LIGHT
    )


@dataclass
class RunResult:
    scheduler: str
    records: List[CompletionRecord] = field(default_factory=list)
    assignments: List[int] = field(default_factory=list)  # parallel to tasks
    churn_events: List[object] = field(default_factory=list)  # ChurnEvent list
    migrations: int = 0


class Simulator:
    """Replay a fixed task stream through a scheduler on a fresh node set."""

    def __init__(
        self,
        nodes_template: List[FogNode],
        pool_factory: Optional[callable] = None,
    ) -> None:
        # Deep-copy so each run starts from a clean topology.
        self._template = copy.deepcopy(nodes_template)
        # Optional factory(): -> NodePool; lets each run get an independent,
        # deterministically-seeded churn process.
        self._pool_factory = pool_factory

    def _fresh_nodes(self) -> List[FogNode]:
        return copy.deepcopy(self._template)

    def run(
        self,
        scheduler: Scheduler,
        tasks: List[Task],
        seed: int = 0,
    ) -> RunResult:
        nodes = self._fresh_nodes()
        n = len(nodes)
        busy_until = [0.0] * n
        assignments_so_far = [0] * n
        # Per-node pending queue used only to report queue_depth in
        # snapshots. Each entry is a (completion_time, task) pair, kept as
        # a heap so migration on churn remains cheap.
        pending: list[list[tuple[float, Task]]] = [[] for _ in range(n)]

        pool: Optional[NodePool] = self._pool_factory() if self._pool_factory else None
        active = pool.active_mask if pool else None

        scheduler.reset(nodes, seed)
        sorted_tasks = sorted(tasks, key=lambda t: t.arrival_time)

        # Populate deadlines relative to the median-speed node so
        # ``missed_deadline`` is a meaningful metric. We do it here so the
        # same deadline value is visible to every scheduler in the sweep.
        ref_node = sorted(nodes, key=lambda m: m.fog_cpu_clock_speed)[n // 2]
        for t in sorted_tasks:
            if getattr(t, "deadline", None) is None:
                t.deadline = calculate_deadline(
                    t,
                    ref_node,
                    t.critical,
                    arrival_time_in_head=t.arrival_time,
                    waiting_time_in_head=0,
                )

        result = RunResult(scheduler=scheduler.name)

        for task in sorted_tasks:
            now = float(task.arrival_time)
            # Drain completed tasks from each node's pending heap.
            for q in pending:
                while q and q[0][0] <= now:
                    heapq.heappop(q)

            # Advance churn process and handle task migrations.
            if pool is not None:
                events = pool.tick(now)
                result.churn_events.extend(events)
                active = pool.active_mask
                for ev in events:
                    if ev.kind == "departure":
                        migrated = self._migrate_from(
                            ev.node_id, nodes, active, pending, busy_until, now
                        )
                        ev.migrated_tasks = migrated
                        result.migrations += migrated

            # Hand the current mask to the DRL agent (no-op for baselines).
            if hasattr(scheduler, "agent") and scheduler.agent is not None:
                scheduler.agent.set_active_mask(active)

            snapshots = [
                NodeSnapshot(
                    node_id=i,
                    cpu_clock_speed=nodes[i].fog_cpu_clock_speed,
                    distance=nodes[i].distance,
                    bandwidth=nodes[i].bandwidth,
                    link_failure_rate=nodes[i].link_failure_rate,
                    node_failure_rate=nodes[i].node_failure_rate,
                    busy_until=busy_until[i],
                    queue_depth=len(pending[i]),
                    assignments_so_far=assignments_so_far[i],
                    active=bool(active[i]) if active is not None else True,
                )
                for i in range(n)
            ]

            node_id = scheduler.assign(task, nodes, snapshots, now)
            if not (0 <= node_id < n):
                raise ValueError(
                    f"Scheduler {scheduler.name} returned invalid node_id={node_id}"
                )
            if active is not None and not active[node_id]:
                # Scheduler violated the mask -- re-route to nearest active.
                node_id = self._nearest_active(node_id, nodes, active)

            node = nodes[node_id]
            start = max(busy_until[node_id], now)
            service = _service_time(task, node)
            completion = start + service
            busy_until[node_id] = completion
            assignments_so_far[node_id] += 1
            heapq.heappush(pending[node_id], (completion, task))

            missed = bool(
                getattr(task, "deadline", None) is not None
                and completion > task.deadline  # type: ignore[operator]
            )

            record = CompletionRecord(
                task_id=task.task_id,
                node_id=node_id,
                arrival_time=now,
                start_time=start,
                completion_time=completion,
                wait_time=start - now,
                service_time=service,
                missed_deadline=missed,
            )
            result.records.append(record)
            result.assignments.append(node_id)
            scheduler.on_complete(record)

        return result

    # ------------------------------------------------------------------
    # P3 helpers
    # ------------------------------------------------------------------
    def _nearest_active(self, origin: int, nodes: List[FogNode], active) -> int:
        """Closest-by-distance active node to ``origin``. Deterministic."""
        cands = [
            (abs(nodes[i].distance - nodes[origin].distance), i)
            for i in range(len(nodes))
            if active[i]
        ]
        if not cands:
            raise RuntimeError("No active nodes -- invariant violated")
        cands.sort()
        return cands[0][1]

    def _migrate_from(
        self,
        origin: int,
        nodes: List[FogNode],
        active,
        pending: list[list[tuple[float, Task]]],
        busy_until: list[float],
        now: float,
    ) -> int:
        """Move outstanding tasks from ``origin`` onto surviving nodes.

        Returns the number of migrated tasks.
        """
        if not pending[origin]:
            busy_until[origin] = 0.0
            return 0
        tasks_to_migrate = [t for _, t in pending[origin]]
        pending[origin].clear()
        busy_until[origin] = 0.0
        target = self._nearest_active(origin, nodes, active)
        for task in tasks_to_migrate:
            start = max(busy_until[target], now)
            service = _service_time(task, nodes[target])
            completion = start + service
            busy_until[target] = completion
            heapq.heappush(pending[target], (completion, task))
        return len(tasks_to_migrate)
