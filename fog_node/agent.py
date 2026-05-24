"""Per-node agent scaffold — interfaces only (P6).

See ``fog_head/coordinator.py`` for the companion head-side interface.
This file exists so the paper can cite a concrete module path for the
"future work: multi-agent extension" section without implying we shipped
a distributed system for the honors thesis.

Concrete agent implementations (e.g. a per-node Dueling DQN with local
ART, or an independent Q-learner with a shared mixer) are out of scope
for P6.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fog_head.coordinator import Bid, NodeAgent


@dataclass
class IndependentQAgent:
    """Placeholder independent-Q-learner stub. **Not implemented.**

    Conforms structurally to the :class:`NodeAgent` Protocol but every
    method raises. Present so future imports in a multi-agent trainer
    can be wired up before the learning code lands.
    """

    node_id: int

    def observe(self, local_state: np.ndarray) -> None:
        raise NotImplementedError("P6 scaffold: per-node observe() not implemented.")

    def bid(self, task_features: np.ndarray) -> Bid:
        raise NotImplementedError("P6 scaffold: per-node bid() not implemented.")

    def learn(self, reward: float, done: bool) -> None:
        raise NotImplementedError("P6 scaffold: per-node learn() not implemented.")


# Static check: IndependentQAgent satisfies the NodeAgent protocol surface.
_: NodeAgent = IndependentQAgent(node_id=0)  # type: ignore[assignment]
