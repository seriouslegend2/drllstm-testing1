# Implementation Audit — "Improving DRL-LSTM for Balanced Fog Computing Task Allocation"

**Scope:** Cross-check the five improvements claimed in the slide deck
`Improving-DRL-LSTM-for-Balanced-Fog-Computing-Task-Allocation (1).pdf`
against the actual source in this repository.

**Date:** 2026-04-20
**Audited tree:** `drllstm-testing1/` (HEAD of `main`)

---

## 0. TL;DR

| # | Claimed Improvement | Status in Code | Confidence |
|---|---|---|---|
| 1 | Load Balancing Penalty `-(dev)² × 50` | ❌ Not implemented (different, weaker penalty exists) | High |
| 2 | Dueling DQN `Q = V(s) + [A − mean(A)]` | ❌ Not implemented (plain MLP) | High |
| 3 | Boltzmann Exploration (T = 2.0) | ❌ Not implemented (ε-greedy only; `temperature` is dead code) | High |
| 4 | Dropout Regularization (20 %) | ❌ Not implemented (no `nn.Dropout`) | High |
| 5 | Enhanced ε-schedule (0.7 → 0.1, decay 0.998) | ❌ Not implemented (actual: 1.0 → 0.05, decay 0.995) | High |

**Overall: 0 / 5 improvements implemented.**
The codebase matches the "BEFORE — Catastrophic Bias" baseline described in the
deck, **not** the "AFTER — Balanced Distribution" version. The deck describes a
target/design; the repo is still the starting point.

Additional deck mentions also missing:

* `generate_plots.py` — not present (repo has `visualizations.py` and `plotting_losses.py`).
* "Reward Normalization" pipeline step — `scale_reward` exists at `fog_head/lstm_drl_agent.py:416` but is **never called**.

---

## 1. Project Context (recap)

* Central `FogHead` schedules incoming tasks to one of 10 heterogeneous
  `FogNode`s using a DRL agent.
* Per-node state = `(total_delay, reliability, workload)` computed by
  analytical models in `models/*`.
* State is enhanced with allocation history / trends / entropy features
  (→ 24-dim input for 10 nodes).
* Agent = Double DQN (vanilla MLP), trained online — one DRL step per task.
* Baseline problem (per deck): ~69 % of tasks go to a single node, 2-3 nodes
  sit idle.

---

## 2. Evidence Table — Improvement by Improvement

### Improvement 1 — Load Balancing Penalty

**Deck claims** (p. 4):
```python
ideal_load   = total_tasks / 10
current_load = task_allocation[node_id]
deviation    = (current_load - ideal_load) / ideal_load
load_penalty = -(deviation)**2 * 50.0
final_reward = base_reward + load_penalty
```

**Code reality** (`fog_head/lstm_drl_agent.py:431-477`, `calculate_reward`):

```python
# Diversity penalty (exponential, weight = 0.4)
freq_diff        = node_freq - target_freq          # target = 1/N
diversity_penalty = -0.4 * (np.exp(2.0 * freq_diff) - 1.0)

# Overload penalty (ratio against fixed cap = 800, weight = 3.0)
overload_ratio   = min(task_allocation[node_id] / 800, 1.5)
overload_penalty = -3.0 * overload_ratio**2
```

| Aspect | Deck | Code |
|---|---|---|
| Penalty shape | `deviation²` | `exp(2·freq_diff)-1` + `overload_ratio²` |
| Weight multiplier | **50** | 0.4 and 3.0 |
| Reference point | `total_tasks / N` | `1/N` (prob form) and fixed `800` cap |
| Formula cited in deck | ❌ absent | — |

**Verdict:** ❌ Not implemented. A different, much weaker load-balancing term
exists, but not the `×50` quadratic described in the deck.

---

### Improvement 2 — Dueling DQN Architecture

**Deck claims** (p. 7 / p. 10): separate V(s) and A(s,a) streams,
`Q(s,a) = V(s) + [A(s,a) − mean(A)]`.

**Code reality** (`fog_head/lstm_drl_agent.py:15-28`):
```python
class DQN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
    def forward(self, x):
        return self.network(x)
```

A single-stream MLP. Comment on line 16: *"Simpler feedforward architecture
replacing LSTM"*. There is no value/advantage split, no aggregation layer.

**Verdict:** ❌ Not implemented. Training uses Double DQN target
(`:533-538`) on a vanilla MLP.

---

### Improvement 3 — Boltzmann Exploration (T = 2.0)

**Deck claims**: probabilistic sampling over Q-values at temperature 2.0.

**Code reality** (`schedule_task`, `fog_head/lstm_drl_agent.py:287-296`):

```python
if np.random.rand() < self.epsilon:
    selected_node_index = np.random.randint(len(fog_nodes))   # pure random
else:
    selected_node_index = int(np.argmax(q_values))             # argmax
```

`self.temperature = 1.0` is declared at line 114 but is **never read**
anywhere in the file (`grep temperature` ⇒ single hit, the assignment). No
`softmax` or `Categorical` sampling is performed.

**Verdict:** ❌ Not implemented. Selection is strict ε-greedy.

---

### Improvement 4 — Dropout Regularization (20 %)

**Deck claims**: 0.2 dropout layer in the network.

**Code reality**: `nn.Dropout` appears **zero times** in the entire repo
(verified over `**/*.py`). The DQN is `Linear → ReLU → Linear → ReLU →
Linear` with no regularization layers.

**Verdict:** ❌ Not implemented.

---

### Improvement 5 — Enhanced Epsilon Schedule (0.7 → 0.1, decay 0.998)

**Deck claims**: sustained exploration from 0.7 down to 0.1, decay 0.998.

**Code reality** (`fog_head/lstm_drl_agent.py:58-61`):
```python
self.epsilon        = 1.0       # start (not 0.7)
self.epsilon_min    = 0.05      # floor (not 0.1)
self.epsilon_decay  = 0.995     # (not 0.998)
self.entropy_target = 0.7       # <-- the 0.7 figure in deck likely came from here
```

An adaptive ε-nudge toward the entropy target is applied at `:371-378` —
this is an *original* mechanism not described in the deck. The deck's
specific 0.7 / 0.1 / 0.998 schedule is absent.

**Verdict:** ❌ Not implemented as described.

---

## 3. Other Deck Claims Not Backed by the Code

| Deck claim | Code status |
|---|---|
| `generate_plots.py` (p. 12) | File absent. Actual plotting: `visualizations.py`, `plotting_losses.py`. |
| "Reward Normalization" pipeline step 5 | `scale_reward` defined (`:416-429`) but never invoked; reward is only `tanh`-bounded at `:475`. |
| "77 % variance reduction" result chart | CSVs committed (`task_allocation.csv`, `rewards.csv`, …) reflect the baseline run — unverifiable without rerun. |
| Branding as "DRL-**LSTM**" | Misnomer — no recurrent layer. Class comment at `:16` admits the LSTM was replaced with an MLP. |

---

## 4. What *Is* Actually Implemented (and Working)

To be fair to the author, the repo does contain non-trivial, working
machinery that the deck glosses over:

| Component | Location | Notes |
|---|---|---|
| Double DQN target | `lstm_drl_agent.py:533-538` | Online net selects next action, target net evaluates. |
| Huber (Smooth L1) loss + grad-clip (1.0) | `:541`, `:546` | Stable updates. |
| Hard target-net sync every 10 steps | `:554` | `target_update_freq = 10`. |
| Running-statistics state normalization | `:191-215` | Welford-style online mean/var. |
| Engineered history features (24-dim state) | `update_state_representation` `:568-617` | Current dist + trend Δ + step + entropy. |
| Adaptive ε via entropy error | `:371-378` | Novel vs. deck. |
| Curriculum-style reward mix (balance → performance) | `:471-472` | Weights shift with `steps / 1000`. |
| Replay buffer (100 k, batch 64) | `:43-44` | Standard. |
| LR decay (0.9999 → floor 1e-5) | `:550-551` | Standard. |
| CSV logging (q_values, rewards, losses, allocation) | `:169-189` | Good observability. |

---

## 5. Bugs / Dead Code Observed

1. **`task_processor.py:7`** — calls `calculate_total_delay(task)` but the
   function signature is `(task, fog_node)`. Only safe because
   `FogNode.process_tasks` is never invoked by `main.py`.
2. **`_is_task_complete` `:382`** — checks `task.deadline`, but the `Task`
   dataclass never sets `deadline`; only the reliability branch can fire.
3. **`FogHead.calculate_state_space` `:29-48`** — mutates the *same* `Task`
   object (`fog_cpu_clock_speed`, etc.) while iterating nodes. After the
   loop the task carries whatever the last node set.
4. **`scale_reward` `:416`** — fully implemented, never called.
5. **`select_action` `:481`** — defined, never called from the hot path.
6. **`self.temperature = 1.0` `:114`** — unused.
7. **No `requirements.txt`** — run-time dependencies implicit.
8. Outputs opened in `"w"` at init → every run overwrites prior CSVs
   without backup (`:172`, `:177`, `:182`, `:187`).

---

## 6. PRD — What Needs to Be Built to Match the Deck

The remainder of this document is a concrete Product Requirements Document
for making the code match the paper. Each work-item is scoped to a single
file/class change where possible.

### 6.1 Goals

1. Reduce single-node allocation share from ~69 % → ~23 % (deck target).
2. Reduce allocation variance by ≥ 77 %.
3. Zero idle nodes after training.
4. Keep scheduling quality (delay / reliability) within 5 % of the baseline.

### 6.2 Functional Requirements

| ID | Requirement | File / Location |
|---|---|---|
| FR-1 | Reward must include a load-balancing term `-(deviation)² × 50` where `deviation = (load[n] − N_total/N) / (N_total/N)` | `fog_head/lstm_drl_agent.py::calculate_reward` |
| FR-2 | `DQN` must implement a Dueling architecture: shared feature trunk → value head (→ 1) and advantage head (→ N); combine as `V + (A − A.mean(dim=-1, keepdim=True))` | `fog_head/lstm_drl_agent.py::DQN` |
| FR-3 | Exploration must use Boltzmann sampling: `p = softmax(Q/T)`, `T = 2.0` (configurable, optionally annealed) | `fog_head/lstm_drl_agent.py::schedule_task` |
| FR-4 | Each hidden layer of the DQN must be followed by `nn.Dropout(p=0.2)`, active only during `.train()` mode | `fog_head/lstm_drl_agent.py::DQN` |
| FR-5 | Epsilon schedule: `ε_start=0.7`, `ε_min=0.1`, `ε_decay=0.998`. Remove the adaptive entropy nudge *or* make it opt-in via a flag | `fog_head/lstm_drl_agent.py` (constructor + `schedule_task`) |
| FR-6 | Ship `generate_plots.py` producing: training-loss curve, reward distribution (incl. load-penalty component), Q-value evolution heatmap, final task-allocation bar chart | new file |
| FR-7 | Reward normalization step in pipeline must actually be used (`scale_reward`) before storing in replay | `schedule_task` line ~326 |
| FR-8 | Add `requirements.txt` pinning `torch`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy` | repo root |
| FR-9 | Preserve prior CSVs by timestamping output files | `_initialize_csv_files` |

### 6.3 Non-Functional Requirements

* Deterministic runs given a `--seed` CLI flag.
* CLI flags to toggle each improvement (`--dueling`, `--boltzmann`, `--dropout`, `--load-penalty-weight`, `--epsilon-schedule`) for ablation.
* Unit tests for reward shaping and network forward shapes.
* README section documenting experiment commands and expected metrics.

### 6.4 Acceptance Criteria

1. With **all** five improvements enabled over a 5000-task run on 10 nodes:
   * Top-1 node share ≤ 25 %.
   * Variance of allocation counts ≤ 7 000.
   * No node with zero tasks.
2. Ablation with only FR-1 enabled reproduces deck's "Penalty ×50 ⇒ 23 %" data point (±2 pp).
3. Training loss curve shows monotonic decrease (no divergence) over final 1000 steps.
4. `pytest` suite green.

### 6.5 Out-of-Scope (Deferred to "Future Work" in deck)

* Dynamic node join/leave.
* True LSTM-based adaptive resonance network.
* Multi-agent DRL.
* Real testbed / IoT deployment.
* Baseline comparisons vs. GA / game theory.

---

## 7. Recommended Work Breakdown (7-step plan)

1. **Add `requirements.txt` + seeded runs** (½ day).
2. **Refactor `DQN` to Dueling + Dropout** — FR-2, FR-4 (1 day).
3. **Load-balancing reward term `×50`** — FR-1 (½ day, includes unit test).
4. **Boltzmann exploration path behind flag** — FR-3 (½ day).
5. **Epsilon schedule rewrite** — FR-5 (¼ day).
6. **`generate_plots.py` + CSV timestamping** — FR-6, FR-9 (½ day).
7. **Ablation runs + results table in README** — (1 day).

Total estimate: **~4 engineer-days** to bring the implementation in line with the paper.

---

## 8. Conclusion

The slide deck presents a *design proposal*, but the committed code is
still the **baseline** it seeks to improve. None of the five headline
improvements are actually present. The existing agent does, however,
implement Double DQN with state normalization, engineered history
features, a curriculum reward mix, and an adaptive ε-heuristic that are
not described in the deck — these should be preserved (or flag-gated)
when the five improvements are added.

**Implementation coverage vs. deck: 0 / 5 (0 %).**
