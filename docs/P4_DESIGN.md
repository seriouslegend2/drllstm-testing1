# P4 — LSTM-ART Hybrid Design Document

**Status:** Design review before implementation.
**Target:** Paper-grade specification (user selected "Yes, target a paper").
**Scope:** Formal definition of the LSTM-ART hybrid agent that replaces the
plain-MLP DQN used in P0–P3 — while keeping the API compatible with the
existing `DRLAgent` / `Scheduler` interfaces.

---

## 1. Motivation

### 1.1 What's broken in P0–P3
- The class named `DRLAgent` uses a **plain MLP**, not an LSTM. The PDF
  deck's "LSTM-DRL" title is a misnomer. P4 restores an actual recurrent
  encoder so temporal patterns in task arrivals and queue dynamics are
  modelled.
- Under P3 node churn, the topology is **non-stationary**. Standard DQN
  replay assumes i.i.d. transitions drawn from a stationary distribution.
  When a node departs, transitions collected against the old topology
  become *off-distribution* samples; replaying them drags the policy
  towards stale optima — catastrophic forgetting of the new regime.
- The plain MLP has no mechanism to detect regime shift. ε re-heat (P2)
  helps exploration but does not isolate replay across regimes.

### 1.2 Why ART
Adaptive Resonance Theory (Grossberg 1987; Carpenter & Grossberg 1987)
solves exactly the **stability-plasticity dilemma**: learn new patterns
without overwriting old ones. Fuzzy ART (Carpenter, Grossberg & Rosen
1991) clusters input patterns into prototypes; a **vigilance parameter**
ρ ∈ (0, 1] governs how similar a new pattern must be to an existing
prototype to count as a match. If no prototype matches, a **new
prototype is spawned**. This gives us two things we want:

1. An **online regime detector**: prototype count grows when the
   environment shifts.
2. A **natural partition of the replay buffer**: each prototype owns its
   own replay bucket, so gradient updates from one regime can't wash out
   another.

### 1.3 Gap in the literature (verified, 2020–2026)
An arXiv search for `"adaptive resonance" AND "LSTM"` and
`"adaptive resonance theory" AND "scheduling"` returned **zero hits** in
the 2020–2026 window. The nearest neighbour is Lindegaard et al. 2023
(arXiv:2302.04125) who use ART for novelty-based intrinsic rewards in
Q-learning, *not* task-scheduling and *without* LSTM. We therefore claim:
an LSTM encoder feeding a Fuzzy ART layer that drives per-prototype
replay buckets in a Dueling Double-DQN task-scheduler is, to the best of
our knowledge at the time of writing, **novel**.

---

## 2. Architecture

```
                    ┌──────────────────────────┐
  task_t,           │  LSTM encoder            │
  node_states_t  ─▶ │  h_t = LSTM(x_t, h_{t-1})│
                    └────────────┬─────────────┘
                                 │  h_t  (hidden_dim,)
                                 ▼
                    ┌──────────────────────────┐
                    │  Fuzzy ART layer         │
                    │  prototype_k = argmax T_k│
                    │  vigilance ρ             │
                    └────────┬─────────┬───────┘
                             │         │
                  prototype_k│         │novelty_t = 1 − max match
                             ▼         │
                    ┌──────────────────────────┐
                    │  Dueling DQN head        │
                    │  Q(h_t, a) = V(h_t)      │
                    │             + A(h_t,a)   │
                    │             − mean A     │
                    └─────────────┬────────────┘
                                  │
                                  ▼
                  softmax(Q / τ) action selection
                  + ε_floor pure-random escape
```

### 2.1 LSTM encoder
- Input at time *t*: the 24-dim enhanced state vector already produced by
  `update_state_representation`.
- Hidden dim: `hidden_dim = 128` (same as current).
- Layers: 1 (upgradeable to 2 later; keep small for real-time scheduling).
- Dropout 0.2 on non-recurrent connections (preserves the P2 claim).
- Output `h_t` fed downstream to both the ART layer and the Dueling heads.

### 2.2 Fuzzy ART layer
Parameters:

| symbol      | meaning                                           | default |
|-------------|---------------------------------------------------|---------|
| ρ           | vigilance (match threshold ∈ (0, 1])              | 0.85    |
| α           | choice parameter (tie-breaker, small positive)    | 0.001   |
| β           | prototype learning rate                           | 0.3     |
| M_max       | max prototypes (caps memory)                      | 32      |

Fuzzy ART requires **complement-coded** inputs in [0, 1]ᵈ. We therefore
pass `h_t` through a sigmoid before complement-coding:

    I_t = [σ(h_t),  1 − σ(h_t)]   ∈ [0, 1]^{2·hidden_dim}

For each prototype w_k ∈ [0, 1]^{2·hidden_dim}:

- **Choice function:**    T_k = |I_t ∧ w_k| / (α + |w_k|)
- **Match function:**     M_k = |I_t ∧ w_k| / |I_t| = |I_t ∧ w_k| / hidden_dim
  (since |I_t| = hidden_dim by construction of complement coding)

where `∧` is component-wise min and `|·|` is L1 norm.

Activation protocol (single-pass; no reset cycles):

1. Compute T_k for all active prototypes.
2. Pick k* = argmax_k T_k.
3. If M_{k*} ≥ ρ → **resonance**: update
   `w_{k*} ← β (I_t ∧ w_{k*}) + (1 − β) w_{k*}`.
   Output prototype id k*, novelty n_t = 1 − M_{k*}.
4. Else if prototype count < M_max → **spawn**: new prototype
   `w_{new} ← I_t`. Output new id, novelty n_t = 1.0.
5. Else (cap reached) → pick k* anyway, do not update, novelty = 1 − M_{k*}.

Novelty n_t ∈ [0, 1] is used below as an intrinsic reward signal.

### 2.3 Dueling DQN head
Already built in P2. Input is `h_t` instead of raw 24-dim state. Output
unchanged (N Q-values for N candidate nodes). Action selection unchanged
(Boltzmann softmax + ε-floor + re-heat schedule).

### 2.4 Per-prototype replay buckets
Standard DQN uses one global replay deque. We instead keep
`memory[k] = deque(maxlen=per_bucket)` for each prototype k, with
`per_bucket = 10_000 // M_max` (≈312 per bucket when M_max=32).

On transition storage:

    k = art_prototype_id_at_time_of_storage
    memory[k].append((state, action, reward, next_state, done))

On training batch sample: stratified draw — for a batch of size B, first
pick `n_k` samples from each non-empty bucket proportional to bucket size
(with a lower floor of 1 if the bucket is non-empty), then shuffle. This
ensures every regime is represented in every gradient step even when one
regime dominates recent experience.

### 2.5 Novelty-based intrinsic reward
At scheduling time we already compute `extrinsic_reward` in
`calculate_reward` (delay + reliability + workload + diversity + overload).
The P4 reward adds an intrinsic component:

    r_t = extrinsic_reward + λ_novelty · n_t

with `λ_novelty = 0.1` (tuneable). The agent is thus encouraged to
explore actions that land it in novel ART-prototype regions, accelerating
discovery of new regimes after churn.

This is the mechanism that couples the ART layer to learning. Without
it, ART would only be a logging device. With it, ART shapes policy
search.

---

## 3. Training loop modifications

Pseudocode (delta from P2):

```
h_t = lstm(enhanced_state_t, h_prev)
k_t, n_t = art.match(h_t)
q = dueling_head(h_t)
a_t = boltzmann_select(q, mask, ε_floor, τ)

reward = base_reward + λ_novelty * n_t
buckets[k_t].append((state, a_t, reward, next_state, done))

batch = stratified_sample(buckets, batch_size=64)
train_step(batch)   # Double-DQN target update; gradient clip; LR decay
```

Every `sync_target_steps = 500` steps the target network is hard-synced
(P2 used 10 but a recurrent net is less stable; larger period is standard
practice, cf. Kapturowski et al. 2019 R2D2).

---

## 4. Theoretical properties

Claim (informal): *As long as (i) the ART layer's vigilance parameter ρ
correctly partitions trajectories into stationary sub-regimes and (ii)
per-bucket replay is uniformly sampled within each regime, the policy
gradient estimate conditional on prototype k converges to the optimal
DQN gradient for that regime* — i.e. per-regime unbiasedness of the
TD target.

Proof sketch: each bucket is a stationary sub-process; within it Double
DQN is known to converge a.s. to Q* (Hasselt 2010). The stratified batch
is a convex combination of per-regime gradient estimates and therefore
inherits unbiasedness within each regime.

The claim *does not* imply cross-regime optimality — the ART layer is a
heuristic partition, not a Bayes-optimal one. It does, however, give a
principled reason to expect less forgetting than a monolithic replay
buffer, which is what we will empirically verify in P7.

---

## 5. Hyperparameters summary

| name                | value  | location                 |
|---------------------|--------|--------------------------|
| lstm_hidden         | 128    | `DRLAgent.__init__`      |
| lstm_layers         | 1      | `DRLAgent.__init__`      |
| art_vigilance ρ     | 0.85   | `ArtLayer.__init__`      |
| art_choice α        | 0.001  | `ArtLayer.__init__`      |
| art_beta β          | 0.3    | `ArtLayer.__init__`      |
| art_max_prototypes  | 32     | `ArtLayer.__init__`      |
| λ_novelty           | 0.1    | `DRLAgent.calculate_reward` |
| per-bucket capacity | 312    | derived from M_max       |
| sync_target_steps   | 500    | `DRLAgent.__init__`      |
| dropout             | 0.2    | `DuelingDQN`, `LSTM`     |

---

## 6. Files touched

- `fog_head/art_layer.py` (new) — Fuzzy ART implementation.
- `fog_head/lstm_drl_agent.py` — replace the MLP trunk with
  `LSTM + ART + DuelingHead`, add per-prototype buckets, add novelty
  intrinsic reward.
- `tests/test_art_layer.py` (new) — fuzzy-ART unit tests.
- `tests/test_agent_state.py` — extend the state-dim test for the new
  architecture.

## 7. Evaluation protocol

Reported in P7 / P8:

1. **Stationary workload** (no churn): does LSTM-ART match or beat the
   P2 plain-MLP agent? (If it loses by >5% on latency we drop the LSTM.)
2. **Churn workload** (P3 pool, λ_arr = λ_dep = 0.1/s): LSTM-ART vs
   P2-DQN vs GA vs Potential-Game. Expected: LSTM-ART dominates on
   latency p95 and on "recovery time" (first 100 tasks after each
   departure event).
3. **Prototype-count trace**: visualise M_active over time to show the
   ART layer is correctly tracking regime shifts (should jump shortly
   after each churn event, then plateau).
4. **Ablations**:
   - LSTM but no ART (one replay buffer).
   - ART but no LSTM (MLP trunk, 24-dim state into ART directly).
   - λ_novelty = 0 (ART used only for bucketing).
   This quantifies the contribution of each component.

---

## 8. Risks and mitigations

| risk                                    | mitigation                                       |
|-----------------------------------------|--------------------------------------------------|
| ART collapses to 1 prototype (ρ too low)| Log prototype count; auto-raise ρ if M stays = 1 after 1000 steps. |
| ART explodes to M_max (ρ too high)      | Log prototype count; provide `ρ ∈ {0.8, 0.85, 0.9}` sweep in P7. |
| LSTM adds too much wall-time            | Seq length 1 per step (online inference); batch-training cost same as MLP. |
| Stratified sample starves small buckets | Floor of 1 sample per non-empty bucket.          |
| Per-bucket training makes TD targets noisy | Keep global target net and Double-DQN; don't partition target. |

---

## 9. What we are *not* doing

Explicitly out of scope for P4 so the scope stays bounded:

- ART-2 (continuous ART variants) — Fuzzy ART is enough and well-understood.
- Meta-learning / MAML style inner-outer loops.
- Multi-agent ART (one ART layer per fog node). This is P6.
- Online vigilance adaptation. We ablate fixed ρ in P7; auto-tuning is
  future work.

---

*End of design doc. Implementation proceeds in `fog_head/art_layer.py` and
`fog_head/lstm_drl_agent.py`.*
