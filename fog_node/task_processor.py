"""Per-node local task processor.

This module is currently **not invoked by the training hot path** — `main.py`
pushes tasks through `FogHead.process_task` which only calls
`FogNode.add_task`. `process_tasks` is provided so future phases (e.g. P3
dynamic node churn, P6 MARL) can drain node queues in a physically realistic
way.

Historical bug (pre-P0): `calculate_total_delay(task)` was called without its
required ``fog_node`` argument, which would have raised ``TypeError`` the moment
this code path was exercised. Fixed here by threading the owning FogNode
through ``process_queue``.
"""

from models.delay_model import calculate_total_delay
from models.reliability_model import calculate_total_reliability


class TaskProcessor:
    def process_queue(self, queue, fog_node):
        while task := queue.get_next_task():
            delay = calculate_total_delay(task, fog_node)
            reliability = calculate_total_reliability(task, fog_node)
            if reliability < 0.9:  # Example threshold
                queue.add_task(task)  # Retry or move to backup
            _ = delay  # placeholder; extend in P3/P6
