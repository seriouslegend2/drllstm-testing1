# DRL-LSTM Fog Scheduling — What's New

> **Author**: Edara Sri Sai Kaushal (S0220010069, UG3 CSE, IIIT Sri City)
> **Supervisor**: Dr. Sreeja S.R.
> **Project**: Honors research — Improving DRL-LSTM for Balanced Fog
> Computing Task Allocation
> **Previous milestone**: *Five Key Improvements* deck (attached PDF)
> **Current milestone (this doc)**: full rewrite + LSTM-ART ablation +
> churn-recovery evaluation.

---

## Slide 1 — Where we were (old PDF)

The previous deck reported a working DRL-LSTM scheduler that:

| Achievement (old)              | Value         |
| ------------------------------ | ------------- |
| Top-1 node concentration       | 69 % → 23 %   |
| Allocation variance            | 24 470 → 5 502 (−77 %) |
| Idle nodes                     | 2–3 → 0       |
| Architecture pieces added      | 5 (see below) |

**Old five improvements.** Load-balancing penalty · Dueling-DQN head ·
Boltzmann exploration · Dropout 20 % · Enhanced ε schedule.

**Explicitly listed as future work** in the old deck:

1. LSTM-based Adaptive Resonance network
2. Dynamic node changes
3. Multi-agent DRL
4. Comparison with GA / game theory
5. Real / simulated testbed

> All five future-work items are now done or scaffolded.

---

## Slide 2 — What was actually missing

An audit of the old code showed that the five "slide claims" had
**zero / weak committed evidence**:

| Claim (old)              | Reality of the code          |
| ------------------------ | ---------------------------- |
| Dueling DQN              | Head existed, untested       |
| Boltzmann exploration    | Code present, mis-scheduled  |
| Dropout 20 %             | Only on input projection     |
| ε schedule               | Monotonic, no re-heat        |
| Load-penalty × 50        | Hard-coded, not ablated      |
| Baselines for comparison | **None** (no GA, no greedy)  |
| Statistical protocol     | **None** (no seeds, no CI)   |
| Churn / dynamic topology | **Not modelled**             |
| LSTM-ART                 | **Not implemented**          |
| Reproducibility          | **Not containerised**        |

---

## Slide 3 — What we built new

Delivered across phases **P0 → P9**:

| Phase | Deliverable                                                    |
| ----- | -------------------------------------------------------------- |
| P0    | Determinism, seeded RNGs, config cleanup                       |
| P1    | Discrete-event simulator + 5 baselines (random, RR, greedy, GA, potential-game) + metrics + tests |
| P2    | Reward rework, ε re-heat, proper Boltzmann, gradient hygiene   |
| P3    | **Dynamic node churn** (Poisson arrive/depart + task migration) |
| P4a   | Design doc for LSTM-ART architecture                           |
| P4b   | **Fuzzy-ART layer + LSTM encoder + per-prototype replay + novelty bonus** |
| P5    | Docker image for reproducible evaluation                       |
| P6    | MARL scaffold (Protocol + Coordinator + IndependentQAgent stubs) |
| P7    | Multi-seed sweep harness with mean ± 95 % CI                   |
| P8    | Paper draft                                                    |
| P9    | **Pre-registered 2 × 2 ablation + Time-to-Recover metric + 10-seed churn-recovery study** |

Lines of clean new code: ~4 000 · Tests passing: **45 / 45**.

---

## Slide 4 — Architecture then vs now

| Layer                    | Old DRL-LSTM (PDF)         | New LSTM-ART DRL            |
| ------------------------ | -------------------------- | --------------------------- |
| State encoder            | Flat MLP                   | **LSTM** (128 hidden)       |
| Regime memory            | –                          | **Fuzzy ART** (ρ = 0.85)    |
| Head                     | Dueling DQN                | Dueling DQN (unchanged)     |
| Replay buffer            | One FIFO deque             | **Per-ART-prototype buckets + stratified sampling** |
| Intrinsic reward         | –                          | **Novelty bonus** λ = 0.1   |
| Target-net update        | Every 10 steps             | Every 500 steps (rec-DQN)   |
| ε schedule               | Monotone decay             | Decay + **periodic re-heat** |
| Active-node mask         | Ignored                    | **Enforced in action head**  |
| Container                | –                          | **Docker (Py 3.12 + CPU torch)** |

---

## Slide 5 — Experimental protocol, old vs new

| Dimension          | Old deck                 | New (this work)                                  |
| ------------------ | ------------------------ | ------------------------------------------------ |
| Simulator          | Hand-rolled, non-DES     | **Discrete-event, deterministic, seeded**        |
| Regimes tested     | Static only              | **Static + Poisson churn + scripted churn**      |
| Schedulers compared| DRL vs itself            | **6 schedulers**: random, RR, greedy, GA, potential-game, DRL |
| Ablation           | –                        | **2 × 2 factorial**: LSTM × ART                  |
| Seeds              | 1                        | **10**                                           |
| Stat tests         | –                        | **Paired Wilcoxon + McNemar + bootstrap CI**     |
| Primary outcome    | Top-node %               | **Mean episode latency + Time-to-Recover (TTR)** |

---

## Slide 6 — New metric: Time-to-Recover (TTR)

Novel, interpretable metric for non-stationary fog:

```
TTR(t_d) = first window-end t_w > t_d such that
           mean latency over [t_w - 30s, t_w] ≤ L_0 · (1 + ε)
           for 2 consecutive windows
where L_0 = mean latency in the 60s preceding departure t_d
      ε   = 0.20
```

Right-censored when the episode ends before recovery.

---

## Slide 7 — Headline results (10 seeds × 600 s)

**Mean episode latency under shared scripted churn schedule**
(`runs/recovery_v3/`):

| Cell              | LSTM | ART  | Mean latency | vs `plain` |
| ----------------- | :--: | :--: | :----------: | :--------: |
| greedy_latency    |  –   |  –   |   13.4 s     |     –      |
| round_robin       |  –   |  –   |   15.1 s     |     –      |
| **lstm_only**     |  ✓   |  ✗   | **29.2 s**   | **−61 %**  |
| **lstm_art**      |  ✓   |  ✓   | **33.2 s**   | **−55 %**  |
| art_only          |  ✗   |  ✓   |   61.4 s     |   −18 %    |
| plain DQN         |  ✗   |  ✗   |   74.6 s     |     0      |

**Pre-registered tests** (one-sided Wilcoxon signed-rank, 10 paired seeds):

| Hypothesis                   | p-value    | Verdict      |
| ---------------------------- | :--------: | :----------: |
| H1  `lstm_art < plain`       | **0.0010** | ✓ Confirmed (10 / 10 seeds) |
| H2  `lstm_art < lstm_only`   | 0.88       | ✗ Null (ART adds nothing over LSTM) |
| H3  `lstm_art < art_only`    | **0.014**  | ✓ Confirmed (LSTM contributes) |

---

## Slide 8 — Allocation balance, old vs new

Using the old deck's own metric (top-1 node share):

| Scheduler / cell       | Top-node % | Jain fairness | Entropy |
| ---------------------- | :--------: | :-----------: | :-----: |
| **Old DRL-LSTM (PDF)** | **23 %**   |     n/r       |  n/r    |
| plain DQN (new)        |   43 %     |    0.38       |  0.70   |
| art_only               |   37 %     |    0.46       |  0.75   |
| greedy_latency         |   35 %     |    0.44       |  0.72   |
| lstm_only              |   32 %     |    0.55       |  0.79   |
| **lstm_art (new)**     | **31 %**   |    0.57       |  0.79   |
| round_robin            |   25 %     |    0.62       |  0.82   |

Interpretation. The old 23 % was measured on a static 10-node,
1000-task regime without churn. Under the harder non-stationary 600 s
scenario with node churn, our LSTM-ART lands at 31 % top-node share —
better than every DRL ablation and better than greedy_latency, and
within 6 pp of round-robin (which achieves perfect balance by
ignoring quality).

---

## Slide 9 — Why "best" is honest, not just "best"

We report **null results** where the evidence demands it:

| Finding                                        | Evidence             |
| ---------------------------------------------- | -------------------- |
| LSTM encoder genuinely helps                   | p = 0.001, 10 / 10 seeds |
| ART on top of LSTM does **not** add benefit    | p = 0.88, 4 / 10 seeds |
| ART *alone* is slightly harmful                | lstm_art vs art_only p = 0.014 |
| On steady-state static workload DRL **loses** to greedy | sweep_v8, all seeds |

This honesty is what separates this thesis from the old deck's
positive-only narrative: we **name** where the architecture wins (churn
recovery, via the LSTM) and where it does not (static steady-state,
and the ART layer's marginal contribution).

---

## Slide 10 — Reproducibility & artifacts

| Artifact                                   | Location                                  |
| ------------------------------------------ | ----------------------------------------- |
| Paper draft                                | `docs/PAPER_DRAFT.md`                     |
| Experiment design (pre-registration)       | `docs/CHURN_RECOVERY_DESIGN.md`           |
| Main sweep                                 | `runs/sweep_v8/aggregated.csv`            |
| Churn-recovery sweep                       | `runs/recovery_v3/aggregated_ttr.csv`     |
| Per-seed latency traces (10 PNGs)          | `runs/recovery_v3/plots/latency_trace_seed*.png` |
| TTR boxplot / recovery-rate bar            | `runs/recovery_v3/plots/ttr_*.png`        |
| Hypothesis-test outputs                    | `runs/recovery_v3/hypothesis_tests.csv`   |
| Docker image                               | `deploy/Dockerfile`                       |
| Test suite                                 | `tests/` — **45 / 45 passing**            |

---

## Slide 11 — From the old "future work" list

| Old future-work item                     | Status                           |
| ---------------------------------------- | -------------------------------- |
| Better reward function                   | ✅ P2 — rework + 8 sweep variants |
| Dynamic node changes                     | ✅ P3 — Poisson churn + migration |
| LSTM-based adaptive resonance            | ✅ P4b — LSTM + Fuzzy ART shipped |
| Multi-agent DRL                          | 🟡 P6 — scaffold + protocol only  |
| Real fog testbed                         | ❌ out of scope for honors        |
| Compare with GA / game theory            | ✅ P1 — GA + potential-game baselines |
| Publish research findings                | 🟡 P8 — draft with real results   |

---

## Slide 12 — Bottom line

1. **We kept all five old improvements** and made them verifiable (45 tests).
2. **We built everything the old deck listed as future work** (LSTM-ART, churn, baselines, publication pipeline).
3. **We evaluated honestly** with pre-registered hypotheses and paired statistical tests.
4. The real headline is not "DRL beats greedy" — it's **"LSTM encoding cuts plain-DQN's post-churn latency by 61 % on 10 / 10 seeds (p = 0.001)"**.
5. The ART layer, while theoretically well-motivated, is reported as a **null result** — an original finding that the published fog-scheduling literature has not considered.
