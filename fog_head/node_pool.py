"""Dynamic node-pool with Poisson arrival / departure (P3).

Fog computing topologies in practice are **non-stationary**: nodes come
online (edge gateways booting), go offline (battery death, mobility),
crash, or rejoin. The static 10-node topology used in P0-P2 is a
simplification. This module extends the simulator to support churn.

Model
-----
* Start with ``initial_active`` nodes drawn from a pool of
  ``max_nodes`` templates.
* Every simulated second we sample ``arrival_count ~ Poisson(lambda_arr)``
  and ``departure_count ~ Poisson(lambda_dep)``. Arrivals activate an
  inactive template; departures deactivate a currently-active node
  (uniformly at random, but critical nodes can be excluded in future
  work). This is the standard ON/OFF renewal process used in fog/IoT
  literature (e.g. Mohan et al. 2022, arXiv:2205.13773).
* Tasks in a deactivated node's queue are **migrated** to the nearest
  active node (deterministic, lowest-delay tiebreak) -- the system is not
  allowed to drop tasks silently.

Scheduler contract
------------------
At each ``assign`` call the simulator computes the current active mask and
passes it to the scheduler via ``NodeSnapshot.active``. DRL is expected to
honour it via ``DRLAgent.set_active_mask``; baselines can ignore inactive
nodes via the mask field.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import List

import numpy as np

from fog_node.fog_node import FogNode


@dataclass
class ChurnEvent:
    time: float
    kind: str  # "arrival" or "departure"
    node_id: int
    migrated_tasks: int = 0


class NodePool:
    """Manages a dynamic set of fog nodes.

    Parameters
    ----------
    templates:
        Full list of available node specifications (length = ``max_nodes``).
    initial_active:
        How many nodes are online at t=0.
    lambda_arr, lambda_dep:
        Per-second rates of Poisson arrival / departure events.
    rng:
        Seeded ``random.Random`` for deterministic churn.
    """

    def __init__(
        self,
        templates: List[FogNode],
        initial_active: int,
        lambda_arr: float = 0.05,
        lambda_dep: float = 0.05,
        rng: random.Random | None = None,
    ) -> None:
        assert 0 < initial_active <= len(templates)
        self.templates = [copy.deepcopy(t) for t in templates]
        self.max_nodes = len(self.templates)
        self.lambda_arr = lambda_arr
        self.lambda_dep = lambda_dep
        self.rng = rng or random.Random()

        self._active = np.zeros(self.max_nodes, dtype=bool)
        self._active[:initial_active] = True
        self._last_tick_time = 0.0
        self.history: list[ChurnEvent] = []
        # P9: scripted-event mode (set via :meth:`from_schedule`). When
        # ``None`` the pool falls back to the Poisson process below.
        self._scripted: list[ChurnEvent] | None = None
        self._scripted_idx: int = 0

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------
    @property
    def active_mask(self) -> np.ndarray:
        return self._active.copy()

    @property
    def nodes(self) -> List[FogNode]:
        """All nodes (active and inactive). Callers must check ``active_mask``."""
        return self.templates

    def active_node_ids(self) -> list[int]:
        return [i for i, on in enumerate(self._active) if on]

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------
    def _tick_poisson(self, current_time: float) -> list[ChurnEvent]:
        """Per-second Poisson churn (default mode).

        Events that happened since the last tick are materialised and
        returned. The thin-grid approximation (one Poisson draw per
        second) is coarse but deterministic and good enough for the
        paper. A proper continuous-time Markov chain variant can be
        added later.
        """
        events: list[ChurnEvent] = []
        t = max(self._last_tick_time, 0.0)
        while t + 1.0 <= current_time:
            t += 1.0
            # Arrivals.
            n_arr = self._poisson(self.lambda_arr)
            for _ in range(n_arr):
                inactive = [i for i, on in enumerate(self._active) if not on]
                if not inactive:
                    break
                idx = self.rng.choice(inactive)
                self._active[idx] = True
                events.append(ChurnEvent(time=t, kind="arrival", node_id=idx))
            # Departures; always keep at least 1 active node so the system
            # is never fully drained.
            n_dep = self._poisson(self.lambda_dep)
            for _ in range(n_dep):
                active = [i for i, on in enumerate(self._active) if on]
                if len(active) <= 1:
                    break
                idx = self.rng.choice(active)
                self._active[idx] = False
                events.append(ChurnEvent(time=t, kind="departure", node_id=idx))
        self._last_tick_time = t
        self.history.extend(events)
        return events

    def _poisson(self, lam: float) -> int:
        # Knuth's algorithm, deterministic via ``self.rng``.
        if lam <= 0:
            return 0
        L = np.exp(-lam)
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= self.rng.random()
            if p < L:
                return k - 1

    # ------------------------------------------------------------------
    # Scripted-event mode (P9)
    # ------------------------------------------------------------------
    @classmethod
    def from_schedule(
        cls,
        templates: List[FogNode],
        initial_active: int,
        events: List[ChurnEvent],
    ) -> "NodePool":
        """Construct a pool that replays a fixed event list.

        Used by the churn-recovery experiment so every scheduler in the
        ablation grid sees the *same* topology timeline within a seed
        (eliminating churn-process variance from the comparison).

        Events must be sorted by ``time``. The resulting pool ignores
        ``lambda_arr``/``lambda_dep`` and emits exactly the supplied
        events in :meth:`tick`.
        """
        pool = cls(
            templates=templates,
            initial_active=initial_active,
            lambda_arr=0.0,
            lambda_dep=0.0,
        )
        pool._scripted = sorted(events, key=lambda e: e.time)
        pool._scripted_idx = 0
        return pool

    def tick(self, current_time: float) -> list[ChurnEvent]:  # type: ignore[override]
        """Advance churn process up to ``current_time``.

        If the pool was constructed via :meth:`from_schedule` we replay
        the recorded events; otherwise we sample Poisson per-second as
        before. Splitting the two paths keeps the scripted mode
        bit-exact for paired comparisons.
        """
        if getattr(self, "_scripted", None) is not None:
            events: list[ChurnEvent] = []
            while (
                self._scripted_idx < len(self._scripted)
                and self._scripted[self._scripted_idx].time <= current_time
            ):
                ev = self._scripted[self._scripted_idx]
                self._scripted_idx += 1
                if ev.kind == "arrival":
                    if not self._active[ev.node_id]:
                        self._active[ev.node_id] = True
                        events.append(
                            ChurnEvent(time=ev.time, kind="arrival", node_id=ev.node_id)
                        )
                elif ev.kind == "departure":
                    # Refuse to drain the pool to zero, matching the
                    # Poisson-mode invariant.
                    if self._active[ev.node_id] and int(self._active.sum()) > 1:
                        self._active[ev.node_id] = False
                        events.append(
                            ChurnEvent(
                                time=ev.time, kind="departure", node_id=ev.node_id
                            )
                        )
            self._last_tick_time = current_time
            self.history.extend(events)
            return events
        return self._tick_poisson(current_time)
