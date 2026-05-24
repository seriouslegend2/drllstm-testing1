"""Greedy-latency scheduler (a.k.a. Shortest-Queue + fastest-service).

For each task, compute the **expected completion time** on every node:

    eta(node) = max(busy_until, arrival_time) + service_time(task, node)

Pick the node with the minimum ETA. Known in the literature as Earliest-
Completion-Time (ECT) or Min-Min; strong myopic baseline and the target any
learned scheduler has to clearly beat to be worth publishing.
"""

from __future__ import annotations

from typing import List

from baselines.base import NodeSnapshot, Scheduler
from models.delay_model import calculate_processing_time, calculate_transmission_time
from config import SPEED_OF_LIGHT


def _service_time(task, node) -> float:
    """Per-task service time at ``node`` excluding queue wait.

    Matches what the simulator charges when the node actually executes the
    task, so the greedy forecast is consistent with reality.
    """
    return (
        calculate_transmission_time(task, node)
        + calculate_processing_time(task, node)
        + node.distance / SPEED_OF_LIGHT
    )


class GreedyLatencyScheduler(Scheduler):
    name = "greedy_latency"

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        best_id = -1
        best_eta = float("inf")
        for node, snap in zip(nodes, snapshots):
            if not snap.active:
                continue
            start = max(snap.busy_until, sim_time)
            eta = start + _service_time(task, node)
            if eta < best_eta:
                best_eta = eta
                best_id = snap.node_id
        return best_id if best_id >= 0 else 0
