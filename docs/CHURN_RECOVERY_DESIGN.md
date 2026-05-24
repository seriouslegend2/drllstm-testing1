# Churn-Recovery Experiment Design

> **Status**: design (P9). Replaces the abandoned "DRL beats greedy on
> static workload" framing after eight reward/exploration variants
> (`runs/sweep_v1`..`runs/sweep_v8`) failed to close the gap. The
> defensible novelty of LSTM + Fuzzy-ART is **policy preservation
> across topology shifts**, not raw single-episode latency, so we test
> that directly.

## 1. Hypothesis

> *On a fog with non-stationary topology (Poisson node churn), an LSTM
> encoder over per-node state plus a Fuzzy-ART regime detector
> recovers nominal latency after a node departure faster than a plain
> DQN that lacks both components.*

We do **not** claim our agent beats greedy or potential-game on
steady-state latency; both of those exploit oracle knowledge of node
state. We claim it adapts faster than its ablated variants when the
oracle is wrong — i.e. when the topology has just changed.

## 2. Metric: Time-to-Recover (TTR)

For each departure event at simulator time `t_d`:

1. Define **baseline latency** `L_0` = mean tail latency over the
   60 s window immediately preceding `t_d`.
2. Roll a 30 s sliding window of completed-task latencies after `t_d`
   (step = 5 s).
3. **TTR(t_d)** = first window-end time `t_w > t_d` such that
   `mean(window) ≤ (1 + ε) · L_0` for two consecutive windows
   (debounce). `ε = 0.10`.
4. If no such window exists by end-of-episode → record TTR as
   right-censored at `episode_end - t_d` and flag.

Per-run summary: median TTR across all departure events (robust to
the censored tail), plus fraction-recovered.

The baseline-relative formulation makes TTR comparable across
different agents and across regimes with different absolute latency
floors.

## 3. Ablation grid (2×2 factorial)

| Cell  | Encoder | Regime memory | Replay sampling |
|-------|---------|---------------|-----------------|
| A. plain-DQN | MLP(64) | none | uniform single buffer |
| B. LSTM-DQN  | LSTM(128) | none | uniform single buffer |
| C. ART-DQN   | MLP(64) | Fuzzy-ART (ρ=0.85) | per-prototype stratified |
| D. LSTM-ART  | LSTM(128) | Fuzzy-ART (ρ=0.85) | per-prototype stratified |

All four share: same Dueling head, same reward function, same ε
schedule, same warmup, same hyperparameters except where noted above.
This isolates the contribution of each component.

Implementation: two boolean flags `use_lstm` and `use_art` on
`fog_head.lstm_drl_agent.DRLAgent`. When `use_lstm=False` the LSTM
layer is replaced by a `Linear → ReLU → Linear` MLP that returns a
zero hidden tuple to keep the call signature unchanged. When
`use_art=False` the per-prototype replay collapses to one bucket and
the novelty intrinsic reward `λ_novelty * (1 - resonance)` is
disabled.

## 4. Scripted churn schedule

To keep the four cells comparable we fix the churn process across
agents within a seed. `fog_head.node_pool.NodePool` already supports
deterministic random churn via a seeded RNG; we add an alternative
constructor `from_schedule(events: list[ChurnEvent])` that replays a
pre-recorded event list.

For each seed we generate **one** Poisson sample path (λ_dep = 0.02,
λ_arr = 0.01, episode = 600 s) and replay it for all four agents and
the static baselines. This removes a large variance source.

Departure-only events are scored for TTR; arrivals are still injected
so the active set fluctuates realistically.

## 5. Workload

- 600 simulated seconds.
- Poisson task arrivals at 1.0 task/s → ~600 tasks per episode.
- Heterogeneous task sizes (existing generator, unchanged).
- 10 nodes in the master template (existing), 7 active at t=0.

## 6. Schedulers under test

- `random`, `round_robin`, `greedy_latency` — control baselines.
- `drl_plain` (cell A), `drl_lstm_only` (B), `drl_art_only` (C),
  `drl_lstm_art` (D) — the ablation grid.

Genetic and potential-game are excluded from the recovery sweep
because their per-task optimisation cost dominates the 600-task
episode; they're already covered in `sweep_v8`.

## 7. Statistical protocol

- 5 seeds (42-46).
- Per cell × seed × departure event: one TTR sample.
- Report: median TTR with bootstrap 95 % CI (10 000 resamples), and
  fraction-recovered.
- Primary comparison: cell D vs cell A, paired by seed and event
  index. Test: Wilcoxon signed-rank on per-event TTR. Pre-registered
  α = 0.05.
- Secondary: cell D vs B, cell D vs C (component contribution).

## 8. Files to add / modify

- `docs/CHURN_RECOVERY_DESIGN.md` — this file.
- `fog_head/lstm_drl_agent.py` — add `use_lstm`, `use_art` flags;
  conditional encoder; conditional ART path.
- `baselines/drl_adapter.py` — propagate flags via constructor.
- `fog_head/node_pool.py` — `NodePool.from_schedule(...)`
  classmethod.
- `bench/metrics.py` — `time_to_recover(records, churn_events,
  baseline_window=60.0, recover_window=30.0, tol=0.10) -> dict`.
- `bench/recovery_sweep.py` — new harness.
- `tests/test_recovery_metric.py` — synthetic-trace unit test.
- `tests/test_ablation_flags.py` — agent boots with all four flag
  combinations.

## 9. Pre-registered analysis

Hypotheses (one-sided, since we predict direction):

- **H1**: median(TTR_D) < median(TTR_A). Wilcoxon signed-rank p<0.05.
- **H2**: median(TTR_D) < median(TTR_B). (Tests ART contribution.)
- **H3**: median(TTR_D) < median(TTR_C). (Tests LSTM contribution.)

If H1 fails, the paper reports the null result honestly and pivots
the contribution to the architectural framework + the diagnostic
study of why hybrid recurrent+regime agents are difficult to train
on short fog episodes.

## 10. Out of scope (explicit)

- Beating greedy on steady-state latency.
- MARL coordinator (P6 stubs only).
- Hardware deployment.
- Adversarial / Byzantine churn.
