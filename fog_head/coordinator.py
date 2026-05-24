"""Multi-agent RL scaffold — interfaces only (P6).

The user's scope for this honors project is **simulation + single-agent**
LSTM-ART. Distributed multi-agent coordination (one DRL agent *per* fog
node, bidding for tasks via a market mechanism or consensus protocol) is
future work for the journal-length paper.

This module stakes out the interface surface so the P8 paper skeleton
can legitimately cite a "planned multi-agent extension" section without
hand-waving. None of the classes below are used by the hot path today;
they all raise ``NotImplementedError`` if called.

References for future work:

- Foerster et al. 2018, "Counterfactual Multi-Agent Policy Gradients"
  (COMA), AAAI 2018. https://arxiv.org/abs/1705.08926
- Rashid et al. 2018, "QMIX: Monotonic Value Function Factorisation
  for Deep Multi-Agent RL", ICML 2018. https://arxiv.org/abs/1803.11485
- Lowe et al. 2017, "Multi-Agent Actor-Critic for Mixed Cooperative-
  Competitive Environments" (MADDPG), NeurIPS 2017.
  https://arxiv.org/abs/1706.02275
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass
class Bid:
    """A per-node bid for a candidate task.

    ``cost`` is scheduler-specific: e.g. estimated makespan under
    greedy, or ``-Q(s, a)`` under a per-node DQN. Lower wins.
    """

    node_id: int
    cost: float
    metadata: dict | None = None


class NodeAgent(Protocol):
    """Contract every per-node agent must satisfy.

    Implementations live in future `fog_node/agent_*.py` modules; kept
    as a ``Protocol`` so duck-typed test doubles remain cheap.
    """

    node_id: int

    def observe(self, local_state: np.ndarray) -> None:
        """Update local belief state."""
        ...

    def bid(self, task_features: np.ndarray) -> Bid:
        """Return this node's bid for the task."""
        ...

    def learn(self, reward: float, done: bool) -> None:
        """Apply one gradient step / replay update."""
        ...


class Coordinator(ABC):
    """Head-node-level coordinator that aggregates bids and assigns tasks.

    Two concrete strategies are expected downstream:

    1. ``AuctionCoordinator`` — winner takes the task (Vickrey-style).
    2. ``QMIXCoordinator`` — centralised value-factorisation for
       cooperative training, decentralised execution.
    """

    @abstractmethod
    def collect_bids(self, task_features: np.ndarray) -> Sequence[Bid]:
        raise NotImplementedError

    @abstractmethod
    def assign(self, bids: Sequence[Bid]) -> int:
        """Return the ``node_id`` of the winning bidder."""
        raise NotImplementedError


class AuctionCoordinator(Coordinator):
    """Placeholder single-round sealed-bid auction. **Not implemented.**

    Reserved for the P6 extension where each fog node runs its own
    ``NodeAgent`` and the head serves purely as an auctioneer. Kept as a
    stub so downstream import sites don't break while the paper's
    "future work" section references it.
    """

    def __init__(self, agents: Sequence[NodeAgent]):
        self._agents = list(agents)

    def collect_bids(self, task_features: np.ndarray) -> Sequence[Bid]:
        raise NotImplementedError(
            "P6 scaffold: multi-agent bidding not yet implemented."
        )

    def assign(self, bids: Sequence[Bid]) -> int:
        raise NotImplementedError(
            "P6 scaffold: multi-agent assignment not yet implemented."
        )
