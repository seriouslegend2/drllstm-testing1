"""Fuzzy Adaptive Resonance Theory (ART) layer.

Implements the Fuzzy ART algorithm of Carpenter, Grossberg & Rosen
(1991) with complement coding. Used by the LSTM-ART hybrid agent
(see ``docs/P4_DESIGN.md``) as an online regime detector and as a
source of a novelty signal for intrinsic motivation.

Interface (kept small on purpose):

    art = FuzzyART(input_dim=H, rho=0.85, alpha=1e-3, beta=0.3, m_max=32)
    k, novelty = art.step(h)              # learn + return prototype id
    k, novelty = art.match(h, learn=False) # read-only (for eval)
    art.prototype_count                    # active prototypes

``h`` is a 1-D ``numpy`` array of length ``input_dim``. Values do **not**
need to be in [0, 1]; they are sigmoid-squashed internally before
complement coding so the caller can pass raw LSTM hidden states.

Complement coding doubles the working dim to ``2 * input_dim``, which is
why prototypes are stored as rows of shape ``(M, 2*input_dim)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid.
    out = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


@dataclass
class FuzzyART:
    """Single-pass Fuzzy ART with bounded prototype count.

    Parameters
    ----------
    input_dim : int
        Dimensionality of the *raw* input vector. After complement
        coding prototypes live in 2*input_dim.
    rho : float
        Vigilance parameter in (0, 1]. Higher = finer partition.
    alpha : float
        Choice parameter (tie-breaker, small positive).
    beta : float
        Learning rate for prototype updates in (0, 1].
    m_max : int
        Hard cap on number of prototypes (memory bound).
    """

    input_dim: int
    rho: float = 0.85
    alpha: float = 1e-3
    beta: float = 0.3
    m_max: int = 32

    # Prototype weights ``W[k] in [0, 1]^{2*input_dim}``.
    _weights: list[np.ndarray] = field(default_factory=list, init=False)
    # Running count of times each prototype has been activated.
    _activation_counts: list[int] = field(default_factory=list, init=False)

    # ------------------------------------------------------------------
    # Public read-only properties
    # ------------------------------------------------------------------
    @property
    def prototype_count(self) -> int:
        return len(self._weights)

    @property
    def coded_dim(self) -> int:
        return 2 * self.input_dim

    def activation_counts(self) -> list[int]:
        return list(self._activation_counts)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def step(self, h: np.ndarray) -> Tuple[int, float]:
        """Match (with learning) one input. Returns ``(prototype_id, novelty)``."""
        return self._match(h, learn=True)

    def match(self, h: np.ndarray, learn: bool = False) -> Tuple[int, float]:
        """Match an input; optionally learn. Returns ``(prototype_id, novelty)``.

        Novelty is ``1 - M_{k*}`` where ``M_{k*}`` is the match score of
        the winning prototype. A brand-new prototype has novelty 1.0.
        """
        return self._match(h, learn=learn)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _encode(self, h: np.ndarray) -> np.ndarray:
        h = np.asarray(h, dtype=np.float64).reshape(-1)
        if h.shape[0] != self.input_dim:
            raise ValueError(
                f"FuzzyART expected input_dim={self.input_dim}, got {h.shape[0]}"
            )
        s = _sigmoid(h)
        # Complement coding: [s, 1 - s]. |I| == input_dim regardless of s.
        return np.concatenate([s, 1.0 - s])

    def _match(self, h: np.ndarray, learn: bool) -> Tuple[int, float]:
        I = self._encode(h)
        norm_I = float(self.input_dim)  # By construction |I|_1 = input_dim.

        if not self._weights:
            # Cold start: spawn first prototype.
            if learn:
                self._weights.append(I.copy())
                self._activation_counts.append(1)
            return 0, 1.0

        W = np.stack(self._weights, axis=0)  # [M, 2d]
        mins = np.minimum(I[None, :], W)  # [M, 2d]
        intersection_norms = mins.sum(axis=1)  # |I ∧ w_k|
        w_norms = W.sum(axis=1)  # |w_k|

        # Choice: T_k = |I ∧ w_k| / (alpha + |w_k|)
        choice = intersection_norms / (self.alpha + w_norms)
        # Match: M_k = |I ∧ w_k| / |I|
        match = intersection_norms / norm_I

        # Single-pass selection: winner = argmax choice; if it fails the
        # vigilance test we do NOT do ART's full reset cycle -- we either
        # spawn (if room) or accept the winner with no update.
        winner = int(np.argmax(choice))
        m_winner = float(match[winner])

        if m_winner >= self.rho:
            if learn:
                self._weights[winner] = (
                    self.beta * mins[winner] + (1.0 - self.beta) * self._weights[winner]
                )
                self._activation_counts[winner] += 1
            return winner, 1.0 - m_winner

        # Vigilance failed.
        if len(self._weights) < self.m_max:
            if learn:
                self._weights.append(I.copy())
                self._activation_counts.append(1)
                return len(self._weights) - 1, 1.0
            # Read-only path: return the would-be-winner and full novelty.
            return winner, 1.0

        # Cap reached: accept winner without learning.
        return winner, 1.0 - m_winner

    # ------------------------------------------------------------------
    # Introspection helpers (for logging / plots in P7)
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "prototype_count": self.prototype_count,
            "activation_counts": list(self._activation_counts),
            "rho": self.rho,
            "alpha": self.alpha,
            "beta": self.beta,
            "m_max": self.m_max,
        }
