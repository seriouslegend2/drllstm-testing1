"""Unit tests for the Fuzzy ART layer (``fog_head/art_layer.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from fog_head.art_layer import FuzzyART


def test_cold_start_spawns_first_prototype():
    art = FuzzyART(input_dim=8, rho=0.85)
    assert art.prototype_count == 0

    k, novelty = art.step(np.zeros(8))
    assert k == 0
    assert novelty == 1.0
    assert art.prototype_count == 1


def test_identical_inputs_resonate_and_do_not_spawn():
    art = FuzzyART(input_dim=8, rho=0.85, beta=0.5)
    x = np.array([1.0, -1.0, 0.5, -0.5, 2.0, -2.0, 0.0, 3.0])

    k1, _ = art.step(x)
    k2, n2 = art.step(x)

    assert k1 == k2 == 0
    assert art.prototype_count == 1
    # Second hit should be (near) zero novelty.
    assert n2 < 1e-6


def test_very_different_inputs_spawn_new_prototype():
    # Use inputs whose sigmoids are far apart so the match fails vigilance.
    art = FuzzyART(input_dim=4, rho=0.9)
    art.step(np.array([10.0, 10.0, 10.0, 10.0]))  # sigmoid ~ [1,1,1,1]
    art.step(np.array([-10.0, -10.0, -10.0, -10.0]))  # sigmoid ~ [0,0,0,0]

    assert art.prototype_count == 2


def test_prototype_cap_is_respected():
    art = FuzzyART(input_dim=4, rho=0.99, m_max=3)
    rng = np.random.default_rng(0)
    for _ in range(100):
        art.step(rng.normal(size=4) * 5.0)
    assert art.prototype_count <= 3


def test_readonly_match_does_not_mutate_state():
    art = FuzzyART(input_dim=4, rho=0.85)
    x = np.array([1.0, -1.0, 2.0, -2.0])
    art.step(x)
    snap_before = art.snapshot()

    # Many read-only matches should not touch weights or counts.
    for _ in range(10):
        art.match(np.random.randn(4), learn=False)

    snap_after = art.snapshot()
    assert snap_before == snap_after


def test_rejects_wrong_input_dim():
    art = FuzzyART(input_dim=4)
    with pytest.raises(ValueError):
        art.step(np.zeros(3))


def test_activation_counts_track_resonance():
    art = FuzzyART(input_dim=4, rho=0.85, beta=0.3)
    x = np.array([1.0, -1.0, 2.0, -2.0])
    for _ in range(5):
        art.step(x)
    counts = art.activation_counts()
    assert counts[0] == 5


def test_novelty_is_in_unit_interval():
    art = FuzzyART(input_dim=6, rho=0.85)
    rng = np.random.default_rng(42)
    for _ in range(50):
        _, n = art.step(rng.normal(size=6))
        assert 0.0 <= n <= 1.0
