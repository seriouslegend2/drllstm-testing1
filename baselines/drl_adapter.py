"""Adapter that exposes ``fog_head.lstm_drl_agent.DRLAgent`` as a
``baselines.base.Scheduler``.

The existing DRL agent is tightly coupled to the FogHead orchestrator: it
computes its own state space, shapes rewards, stores transitions, and
trains. To compare it fairly against non-learning baselines we expose the
same input/output interface as the other schedulers and let the agent
continue doing its internal bookkeeping.

This adapter is **read-only with respect to the agent's internal logic** --
no hyperparameters are changed here. P2 will refactor reward shaping; this
file stays as a thin wrapper.
"""

from __future__ import annotations

from typing import List

from baselines.base import CompletionRecord, NodeSnapshot, Scheduler
from fog_head.lstm_drl_agent import DRLAgent
from models.delay_model import calculate_total_delay
from models.reliability_model import calculate_total_reliability
from models.workload_model import calculate_workload


class DRLScheduler(Scheduler):
    name = "drl_lstm"

    def __init__(
        self,
        run_dir: str | None = None,
        use_lstm: bool = True,
        use_art: bool = True,
        name: str | None = None,
    ) -> None:
        self._run_dir = run_dir
        self._use_lstm = use_lstm
        self._use_art = use_art
        # Allow callers (e.g. recovery_sweep) to label each ablation cell
        # uniquely so result CSVs distinguish them.
        if name is not None:
            self.name = name
        self.agent: DRLAgent | None = None

    def reset(self, nodes, seed: int) -> None:
        # Fresh agent per run so weights do not leak across seeds.
        self.agent = DRLAgent(
            run_dir=self._run_dir,
            use_lstm=self._use_lstm,
            use_art=self._use_art,
        )

    def _state_space(
        self,
        task,
        nodes,
        snapshots: List[NodeSnapshot] | None = None,
        sim_time: float = 0.0,
    ) -> list[tuple[float, float, float]]:
        """Per-node state = (expected completion-from-now, reliability, workload).

        The first coordinate used to be ``calculate_total_delay`` which
        estimates queueing time as ``queue_length / service_rate``. In
        practice that formula was an order of magnitude smaller than the
        simulator's ``busy_until`` pileup, so the DRL agent could not
        distinguish loaded from idle nodes and its Q-values stayed near
        flat (diagnosed on runs/sweep_v1..v4). We now feed the **real**
        expected completion time ``max(0, busy_until - now) +
        service_time(task, node)`` derived from the simulator snapshot.
        """
        from bench.simulator import _service_time  # lazy to avoid circular

        state: list[tuple[float, float, float]] = []
        for idx, node in enumerate(nodes):
            task.fog_cpu_clock_speed = node.fog_cpu_clock_speed
            task.distance = node.distance
            task.queue_length = node.queue_length
            task.link_failure_rate = node.link_failure_rate
            task.node_failure_rate = node.node_failure_rate

            if snapshots is not None:
                snap = snapshots[idx]
                wait = max(0.0, snap.busy_until - sim_time)
                delay_signal = wait + _service_time(task, node)
            else:
                delay_signal = calculate_total_delay(task, node)

            state.append(
                (
                    float(delay_signal),
                    float(calculate_total_reliability(task, node)),
                    float(calculate_workload(task, node)),
                )
            )
        return state

    def assign(
        self, task, nodes, snapshots: List[NodeSnapshot], sim_time: float
    ) -> int:
        assert self.agent is not None, "reset() must be called first"
        # Reflect the simulator's live queue depth into each node's
        # ``queue_length`` attribute for any downstream model that still
        # reads it (e.g. reliability_model). The primary latency signal
        # comes from ``snapshot.busy_until`` in ``_state_space``.
        saved = [n.queue_length for n in nodes]
        try:
            for n, snap in zip(nodes, snapshots):
                n.queue_length = snap.queue_depth
            state_space = self._state_space(task, nodes, snapshots, sim_time)
            chosen_node = self.agent.schedule_task(state_space, nodes, task)
            return chosen_node.node_id
        finally:
            for n, q in zip(nodes, saved):
                n.queue_length = q

    def on_complete(self, record: CompletionRecord) -> None:
        # DRL already trains via its internal ``schedule_task`` hook; we don't
        # feed extra reward here to avoid double-counting. Future P2 reward
        # redesign may use this hook.
        return None
