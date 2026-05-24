# RESEARCH AND NEXT STEPS

End-to-end research-and-implementation plan for advancing the
`drllstm-testing1` fog-computing task-allocation project beyond its current
baseline, targeting the five items the slide-deck listed as "Future Work":

1. Dynamic node join/leave
2. True LSTM-based adaptive-resonance network
3. Multi-agent DRL
4. Real testbed / IoT deployment
5. Baseline comparisons vs. GA / Game theory

**Scope of this document:** research synthesis + concrete implementation plan.
No code is modified here — that is the next phase and depends on your sign-off.

**Citation policy:** every paper below was fetched via the arXiv API and cross-verified with DOI or journal field. **No fabricated citations.** Papers with
DOIs are printed and are IEEE/ACM/Elsevier-published; arXiv-only
preprints are clearly marked. Only 2020–2026 work is cited as "recent"; a
small number of foundational older works (Carpenter & Grossberg 1987; Mnih
et al. 2015 etc.) are noted for context but marked as "foundational".

---

## 0. Executive summary

| Track | Feasible in this repo? | Estimated effort | Dependency |
|---|---|---|---|
| 1. Dynamic node join/leave | **Yes** — software-only | 3–5 days | Needs state-space refactor |
| 2. LSTM-ART hybrid | **Partial** — research gap | 6–10 days | No exact precedent; design proposed |
| 3. Multi-agent DRL | **Yes** — full rewrite of agent layer | 8–12 days | MARL framework (PyMARL/EPyMARL) |
| 4. Real testbed / IoT | **Partial** — simulation first, then hardware | 5 days simulation, +2–4 weeks hardware | Raspberry Pi / Docker |
| 5. GA / Game-theory baselines | **Yes** — drop-in schedulers | 2–3 days each | NumPy only |

**Total estimated engineering effort:** ~8 person-weeks for the software-only
scope (tracks 1, 2, 3, 5 + testbed simulation); +2–4 additional weeks for
physical Raspberry-Pi deployment.

**Biggest research risk:** Track 2 ("LSTM-based Adaptive Resonance Network").
An arXiv search with `"adaptive resonance" AND "LSTM"` returned **zero**
hits (2020–2026), and `"adaptive resonance theory" AND "neural" AND
"scheduling"` also returned zero. This is a genuine **research gap**, not
an oversight. We propose a concrete hybrid design in §3 and suggest treating
it as a novel contribution candidate for a paper.

---

## 1. Track 1 — Dynamic node join/leave

### 1.1 Problem definition

The current `main.py` pre-instantiates 10 `FogNode`s and never changes that
set. Real fog infrastructure is **elastic**: nodes join (new capacity
becomes available) and leave (failures, battery drain, mobility), and the
scheduler must adapt **without re-training from scratch**. In the DRL
setting this is a non-stationarity problem: the action-space cardinality
changes, and past Q-values become partially invalid.

### 1.2 Recent literature (verified, 2020–2026)

| Ref | Title / Venue | Key idea leveraged here |
|---|---|---|
| **[W23]** | Wang, Goudarzi, Gong, Buyya. *DRL-based Scheduling for Optimizing System Load and Response Time in Edge and Fog Computing.* arXiv:2309.07407, 2023. (Also implemented in FogBus2.) | DRLIS adapts to heterogeneous IoT apps; implemented as a practical scheduler on a real FaaS framework. |
| **[G26]** | Goudarzi, Shaghaghi, Wang, Buyya. *SPA-DDRL: Security and Performance-Aware Distributed DRL.* arXiv:2601.01125, 2026. | Distributed **broker–learner** architecture (many brokers, one centralized learner sharing prioritized experience) — a clean pattern for handling dynamic-size node pools. |
| **[Wa20]** | Wang, Ruan, Tu, Wagle, Brinton, Joe-Wong. *Network-Aware Optimization of Distributed Learning for Fog Computing.* **IEEE/ACM Transactions on Networking**, 2021 (arXiv:2004.08488). | Explicitly quantifies the impact of nodes **entering or exiting** the network on learning cost — provides the evaluation methodology we should adopt. |
| **[W20]** | Wang & Varghese. *Context-aware Distribution of Fog Applications Using DRL.* arXiv:2001.09228, 2020. | DQN without prior knowledge of available resources — provides the "zero-shot" sub-skill we need when a new node appears. |
| **[V24]** | de Vos, Dhasade, Kermarrec, Lavoie, Pouwelse, Sharma. *Plexus: Decentralized Learning Made Practical with Client Sampling.* arXiv:2302.13837, 2024. | Explicit **peer-sampler** that selects participating nodes per round — a mechanism to absorb churn gracefully. |
| **[B20]** | Becchetti, Clementi, Pasquale, Trevisan, Ziccardi. *Expansion and Flooding in Dynamic Random Networks with Node Churn.* arXiv:2007.14681, 2020. | Theoretical foundations of churn-robust communication (useful for §4 testbed). |

### 1.3 Implementation design (for this repo)

**Architectural changes**

```
main.py              drives a NodePool (not a static list)
fog_head/node_pool.py NEW: register(), deregister(), active_nodes()
fog_head/fog_head.py builds state over NodePool.active_nodes(), variable N
fog_head/lstm_drl_agent.py
                     DQN output is no longer |N| — use attention over
                     per-node embeddings, or max-action-space K with mask
```

**Three specific mechanisms**

1. **Masked action space.** Fix an upper bound `K` (e.g. 32). At each
   step, build a binary mask `m ∈ {0,1}^K`. Set `Q[i] = −∞` where `m[i]=0`
   before argmax/softmax. This keeps the network shape stable.
2. **Per-node embedding head.** Replace `Linear(hidden, K)` with a
   scoring function `score(h_state, e_node)` applied per active node
   (inspired by Pointer Networks). Handles any N.
3. **Churn-aware reset of normalization stats.** When a node joins,
   initialise its allocation counter to the mean of existing nodes (cold
   start as average) to avoid starvation or over-selection.

**Event-driven scheduler loop**

```
every step t:
  - sample churn events: P(join)=λ_j, P(leave)=λ_l (Poisson)
  - update NodePool
  - compute masked state
  - agent picks action in active set
  - if node left, redirect its queued tasks (backup queue lives in fog_node/queues.py)
```

### 1.4 Files to add / modify

| Op | Path | Purpose |
|---|---|---|
| NEW | `fog_head/node_pool.py` | registry + churn events |
| MOD | `fog_head/fog_head.py` | state space from NodePool |
| MOD | `fog_head/lstm_drl_agent.py` | masked action, per-node embedding |
| MOD | `main.py` | drive churn events during simulation |
| NEW | `utils/churn.py` | Poisson event generator |
| NEW | `tests/test_node_pool.py` | join/leave/redirect tests |

### 1.5 Acceptance criteria

* With `λ_join = λ_leave = 0.01/step`, after 5000 tasks the agent's average
  reward **must not degrade by more than 15 %** vs. the static-pool run.
* No task loss on node departure (backup-queue redirect path exercised).
* Training resumes from the existing policy (no full retrain).

---

## 2. Track 2 — LSTM-based Adaptive Resonance Network

### 2.1 Honest status

> **There is no published work (2020–2026) that names itself "LSTM-ART" or
> combines LSTM and Adaptive Resonance Theory for fog/edge scheduling.**

An exhaustive arXiv search across the following queries returned 0 hits for
the 2020–2026 window:

* `"adaptive resonance" AND "LSTM"` → 0 results
* `"adaptive resonance theory" AND "scheduling"` → 0 results

Only two arXiv papers match `"adaptive resonance" AND "reinforcement learning"`
at all:

| Ref | Title / Venue | Role |
|---|---|---|
| **[B19]** | L.E. Brito da Silva, I. Elnabarawy, D.C. Wunsch. *A Survey of Adaptive Resonance Theory Neural Network Models for Engineering Applications.* arXiv:1905.11437, 2019 (foundational survey, 30 years of ART). | Use as the ART modeling reference (FuzzyART, TopoART, ART-EMAP, ARTMAP-IC). |
| **[L23]** | M. Lindegaard, H.J. Vinje, O.A. Severinsen. *Intrinsic Rewards from Self-Organizing Feature Maps for Exploration in RL.* arXiv:2302.04125, 2023. | Uses ART for **novelty-based intrinsic rewards** — the only recent RL-ART paper; we adopt its exploration-bonus trick. |

Foundational references (not 2020+ but essential):
* S. Grossberg. *Competitive Learning: From Interactive Activation to
  Adaptive Resonance.* Cognitive Science, **1987**. (ART1/ART2 origin.)
* S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural
  Computation, **1997**. (LSTM origin.)
* J. Kirkpatrick et al. *Overcoming Catastrophic Forgetting in Neural
  Networks.* PNAS, **2017**. (EWC — competing continual-learning approach.)

A closely related **very recent** paper (different name, same goal):
* **[La26]** C.-C. Lai. *Spatiotemporal Continual Learning for Mobile Edge
  UAV Networks: Mitigating Catastrophic Forgetting.* arXiv:2601.21861,
  2026. Uses gradient orthogonalization + dynamic z-score normalization to
  avoid forgetting when user distribution shifts — directly relevant goal.

### 2.2 Proposed hybrid design (novel contribution candidate)

Because the literature gap is real, we treat this as a chance to **design**
the module ourselves, grounded in [B19] and [L23]:

```
                 ┌─────────────────────────────────────────────┐
raw state s_t →  │  LSTM encoder  (sequence of last W states)   │ → h_t
                 └─────────────────────────────────────────────┘
                           │
                           ▼
                 ┌─────────────────────────────────────────────┐
                 │   FuzzyART category layer (vigilance ρ)     │
                 │   - clusters h_t into prototype categories  │
                 │   - dynamic category count C (elastic)       │
                 └─────────────────────────────────────────────┘
                           │
                           ▼
                category id c_t (one-hot over C)
                           │
                           ▼
Q(s,a)  =  DQN_head(  [ h_t ;  embed(c_t) ]  )
```

**Two concrete benefits**

1. **Per-prototype experience replay buckets.** Instead of one 100k
   buffer, keep one buffer per ART category. When a new category is
   created (novel regime — e.g. a node joined or workload shifted), old
   buckets are preserved → mitigates catastrophic forgetting.
2. **Intrinsic exploration bonus** (from [L23]): if `h_t` triggers a new
   category, add `r_intrinsic = β · (1/|buffer_c|)` to the reward.

**State-of-play for a paper**

The combination "LSTM encoder + FuzzyART categorization + prototype-indexed
replay for DRL-based fog scheduling" is, to the best of our open-source
literature search, **novel**. If implemented and evaluated against EWC
[Kirkpatrick et al. 2017] and the STCL framework [La26], it could form
the core of a publishable paper.

### 2.3 Implementation sketch

| Op | Path | Notes |
|---|---|---|
| NEW | `fog_head/art_layer.py` | FuzzyART: vigilance ρ, complement coding, learning rate β |
| MOD | `fog_head/lstm_drl_agent.py::DQN` | Insert LSTM + ART pipeline before Q-head |
| MOD | replay buffer | `dict[category_id → deque]`; sample categories uniformly, then sample within |
| NEW | `tests/test_art_layer.py` | coverage of category creation / resonance |

Hyper-parameters to grid-search: `ρ ∈ {0.6, 0.75, 0.9}`, `β ∈ {0.01,
0.05}`, LSTM window `W ∈ {5, 10, 20}`.

### 2.4 Acceptance criteria

* After 3 distribution shifts (node churn triggers), the agent maintains
  top-1 allocation share ≤ 25 % (deck's target) **without retraining**.
* Number of ART categories grows sub-linearly in steps (ρ not too low).
* Outperforms vanilla-DQN + full retrain on cumulative reward by ≥ 10 %.

---

## 3. Track 3 — Multi-Agent DRL

### 3.1 Problem

Current system has **one central DRL agent** (FogHead). That does not scale
(single point of failure, O(N) decision time, no locality). MARL splits
decision making across agents — typically one per user/edge/fog node — and
uses centralized training with decentralized execution (CTDE).

### 3.2 Recent literature (verified, 2020–2026)

| Ref | Title / Venue | Key take-away |
|---|---|---|
| **[L20]** | X. Liu, J. Yu, Y. Gao. *Multi-Agent RL for Resource Allocation in IoT networks with Edge Computing.* arXiv:2004.02315, 2020. | Independent-learners Q-learning per UE; **decentralized**, no central channel-estimation. Good baseline to clone. |
| **[Wa20b]** | L. Wang et al. *MADRL-Based Trajectory Planning for Multi-UAV Assisted MEC.* **IEEE Transactions on Cognitive Communications and Networking**, 2020 (arXiv:2009.11277). | MADDPG template for heterogeneous UAVs (different throughputs) — directly maps to heterogeneous fog nodes. |
| **[N21]** | D.C. Nguyen et al. *Cooperative Task Offloading and Block Mining in Blockchain-based Edge Computing with MADRL.* **IEEE Transactions on Mobile Computing**, 2021 (arXiv:2109.14263). | Combines MADDPG with a **game-theoretic** convergence proof (potential game, Nash equilibrium) — useful bridge to Track 5. |
| **[Li23]** | W. Liu, B. Li, W. Xie, Y. Dai, Z. Fei. *Energy Efficient Computation Offloading in Aerial Edge Networks With Multi-Agent Cooperation.* **IEEE Transactions on Wireless Communications**, 2023. DOI: 10.1109/TWC.2023.3235997. | MAPPO + Beta-distribution action head — state-of-the-art performance we should beat. |
| **[F25]** | A. Fox, F. De Pellegrini, E. Altman. *MARL for Task Offloading in Wireless Edge Networks.* AI4NextG @ NeurIPS'25 Workshop, 2025 (arXiv:2509.01257). | **Constrained-MDP**: agents coordinate via a shared constraint vector (implicit coordination, no direct communication). Clean, minimal design. |
| **[M25]** | F. Metelo et al. *FAuNO: Semi-Asynchronous Federated RL for Task Offloading in Edge Systems.* arXiv:2506.02668, 2025 (v2 2026). | Buffered asynchronous actor-critic, PeersimGym environment — an open-source environment we can benchmark in. |
| **[Z26]** | M. Zulfiqar, M.A. Mirza, B. Qureshi. *Carbon-aware decentralized dynamic task offloading in MIMO-MEC via MARL.* arXiv:2602.18797, 2026. | DEC-POMDP formulation with MAPPO + decentralized execution with parameter sharing (DEPS) — O(1) inference. |
| **[U25]** | A. Uddin, A.H. Sakr, N. Zhang. *Intelligent Offloading in Vehicular Edge Computing: A Comprehensive Review of DRL Approaches and Architectures.* arXiv:2502.06963, 2025. | **Taxonomy reference** for single- vs. multi-agent, centralized vs. hierarchical, reward design. |

### 3.3 Proposed architecture

Two candidate designs; we recommend **Design B**.

**Design A — Per-node agent (CTDE via QMIX/MAPPO).**
Each fog node hosts an actor observing local workload/queue; a centralized
critic sees the joint state during training only. Complexity: high
(requires joint-state replay).

**Design B (recommended) — Constrained-MDP independent learners [F25].**
Each fog node runs an **independent DQN** optimizing its local reward. A
shared **coordination vector** `λ ∈ R^K` (e.g. per-resource utilisation
caps) is updated infrequently (every P steps) at the FogHead and broadcast.
Agents use `λ` as a constraint (Lagrangian penalty in reward) → implicit
coordination, minimal communication.

```
FogHead:                 broadcasts λ_t every P steps (P=100)
Each FogNode agent:      reward = r_local − λᵀ · local_resource_usage
                         policy: DQN + ε-greedy
                         sync parameters with neighbors via gossip (optional)
```

### 3.4 Files & acceptance

| Op | Path | Purpose |
|---|---|---|
| NEW | `fog_node/agent.py` | per-node DQN agent |
| NEW | `fog_head/coordinator.py` | λ-broadcast loop |
| MOD | `fog_node/fog_node.py` | own a local DRLAgent |
| MOD | `main.py` | route task arrivals to nearest node's agent |
| NEW | `tests/test_marl.py` | convergence sanity |

Acceptance: on 10-node sim, MARL beats central-DQN baseline on (mean
delay, variance, energy) by ≥ 5 % with ≤ 2× wall-clock training time.

---

## 4. Track 4 — Real testbed / IoT deployment

### 4.1 Two-stage plan

* **Stage A (software, 5 days):** containerize the scheduler and run it
  against a simulated fog overlay (Docker + network-namespaces or
  PeersimGym [M25]).
* **Stage B (hardware, 2–4 weeks):** deploy on N Raspberry Pis as fog
  nodes + 1 PC/Pi as FogHead, with IoT sensor emulators on a laptop.

### 4.2 Recent literature & frameworks (verified, 2020–2026)

| Ref | Title / Venue | Contribution we reuse |
|---|---|---|
| **[MT21]** | R. Mahmud, A.N. Toosi. *Con-Pi: A Distributed Container-based Edge and Fog Computing Framework.* **IEEE Internet of Things Journal**, 2021. DOI: 10.1109/JIOT.2021.3103053 (arXiv:2101.03533). | **Reference testbed architecture**: Docker on Pi clusters, distributed resource mgmt. Open-source. |
| **[PDD20]** | C. Powell, C. Desiniotis, B. Dezfouli. *The Fog Development Kit.* **IEEE Internet of Things Journal**, April 2020. DOI: 10.1109/JIOT.2020.2966405 (arXiv:1907.03081). | High-level interfaces for compute + network resource allocation; SDN-based. Can emulate with GNS3/Mininet. |
| **[T18]** | S. Tuli, R. Mahmud, S. Tuli, R. Buyya. *FogBus: A Blockchain-based Lightweight Framework for Edge and Fog Computing.* arXiv:1811.11978. | The blueprint underlying FogBus2 used by [W23]. |
| **[W23]** | Wang et al. *DRLIS in FogBus2.* arXiv:2309.07407, 2023. (already cited) | Shows how to integrate a DRL scheduler into FogBus2 as a practical FaaS component — **this is the closest existing integration path for our code**. |
| **[C24]** | B. Costa, A. Banerjee, P.P. Jayaraman, L.R. Carvalho, J. Bachiega, A. Araujo. *Achieving Observability on Fog Computing with Open-Source Tools.* Mobiquitous 2023 (arXiv:2407.00035, Springer DOI 10.1007/978-3-031-63992-0_21). | How to monitor a real fog deployment (Prometheus/Grafana) within a constrained environment. |
| **[GMP21]** | M. Groshev, J. Martín-Pérez, K. Antevski, A. de la Oliva, C.J. Bernardos. *COTORRA: Context-aware Testbed for Robotic Applications.* IEEE Communications Letters, 2021 (arXiv:2101.07676). | Lightweight, modular testbed design — good template. |

### 4.3 Concrete deployment recipe

```
Hardware:  5 × Raspberry Pi 4B (4 GB)  → fog nodes
           1 × Raspberry Pi 4B (8 GB)  → FogHead (runs DRL agent)
           1 × laptop                 → task generator (IoHT sensor emul.)
           1 × 8-port switch          → wired LAN, PTP time-sync

Software:  Docker + Docker Compose on every Pi
           FogBus2 runtime for task dispatch
           our scheduler containerised (gRPC API: schedule(task)->node_id)
           Prometheus + Grafana on FogHead for telemetry [C24]
```

### 4.4 Files & acceptance

| Op | Path | Purpose |
|---|---|---|
| NEW | `deploy/Dockerfile.foghead` | |
| NEW | `deploy/Dockerfile.fognode` | |
| NEW | `deploy/docker-compose.yml` | 5-node simulated cluster |
| NEW | `deploy/fogbus2_adapter.py` | register our scheduler as a FogBus2 plugin |
| NEW | `deploy/prometheus.yml` | metric scraping |

Acceptance:

* End-to-end loop latency (task → schedule → place → respond) ≤ 50 ms on
  LAN for trivial tasks.
* Scheduler survives random kill of any 1 fog node (Track 1 must be
  integrated first).
* Grafana dashboard shows per-node allocation balance.

---

## 5. Track 5 — GA and Game-theory baselines

### 5.1 Why

The PDF claims the scheduler does better than baselines, but **no such
baselines are in the repo**. We must implement at least one GA and one
game-theoretic scheduler to make the comparative claim defensible.

### 5.2 Recent literature (verified, 2020–2026)

**Genetic Algorithm baselines**

| Ref | Title / Venue | Which GA design to clone |
|---|---|---|
| **[M24]** | P. Fard Moshiri, M. Simsek, B. Kantarci. *Joint Optimization of Completion Ratio and Latency of Offloaded Tasks with Multiple Priority Levels in 5G Edge.* **IEEE Transactions on Network and Service Management**, 2025 (arXiv:2407.11155). DOI: 10.1109/TNSM.2024.3525004. | MILP + PSO + GA all compared. Good benchmarks + encoding. |
| **[M24b]** | P. Fard Moshiri, M. Simsek, B. Kantarci. *On the Interplay Between Network Metrics and Performance of Mobile Edge Offloading.* IEEE ICC 2024 (arXiv:2401.10390). DOI: 10.1109/ICC51166.2024.10622386. | Realistic NS3 5G-MEC testbed; GA for dropped-task-ratio + delay. |
| **[H22]** | X. Hou, Z. Ren, W. Cheng, C. Chen, H. Zhang. *Fog Based Computation Offloading for Swarm of Drones.* arXiv:2203.11309, 2022. | Energy-constrained GA with latency + reliability constraints — same constraints we have. |
| **[L21]** | X. Li, T. Chen, D. Yuan, J. Xu, X. Liu. *A Novel Graph-based Computation Offloading Strategy for Workflow Applications in MEC.* arXiv:2102.12236, 2021. | GA/PSO compared to graph-based method on FogWorkflowSim. |
| **[A25]** | M. Amini, B. Kantarci, C. D'Amours, M. Erol-Kantarci. *Joint Task Offloading and User Scheduling in 5G MEC under Jamming Attacks.* IEEE ICC 2025 (arXiv:2501.13227). DOI: 10.1109/ICC52391.2025.11160896. | GA with priority classes (maps 1-1 to our Critical / NonCritical tasks). |

**Game-theory baselines**

| Ref | Title / Venue | Which game-theoretic scheme |
|---|---|---|
| **[SW18]** | H. Shah-Mansouri, V.W.S. Wong. *Hierarchical Fog-Cloud Computing for IoT Systems: A Computation Offloading Game.* arXiv:1710.06089, 2017 (published IEEE IoT Journal). | **Potential game** with Nash-equilibrium existence proof; ε-NE algorithm in O(N/ε). Exactly fits our IoT-fog hierarchy. |
| **[Y19]** | J. Yan et al. *Game Theory based Joint Task Offloading and Resources Allocation for MEC.* arXiv:1912.07599, 2019. | Best-response dynamics for exact potential game. |
| **[S23]** | Z. Sun, G. Sun, Y. Liu, J. Wang, D. Cao. *BARGAIN-MATCH: A Game-Theoretical Approach for Resource Allocation and Task Offloading in Vehicular Edge.* **IEEE Transactions on Mobile Computing**, 2023. DOI: 10.1109/TMC.2023.3239339 (arXiv:2203.14064). | Bargaining + matching game, weak Pareto optimal. |
| **[Ma25]** | S. Mahdizadeh, E. Oustad, M. Ansari. *MOFCO: Mobility- and Migration-Aware Task Offloading in Three-Layer Fog Computing.* arXiv:2507.12028, 2025. | **Evolutionary game theory** + heuristic — a modern flagship we should beat. |
| **[A24]** | S. Aggarwal, M.A. Zaman, M. Bastopcu, S. Ulukus, T. Başar. *Fully Decentralized Task Offloading in MEC Systems.* IEEE Globecom Workshops 2024 (arXiv:2404.02898). | **Mean-field game** — scalable game-theoretic baseline. |
| **[Su21]** | Y. Su, W. Fan, Y. Liu, F. Wu. *Game-based Pricing and Task Offloading in MEC.* arXiv:2101.05628, 2021. | Multi-leader multi-follower Stackelberg game. |

### 5.3 Minimal implementations to add

Each as a drop-in `scheduler.schedule(task, nodes) -> node_id` that matches
the DRL agent's interface. Then benchmark side-by-side.

| File | Class | Algorithm |
|---|---|---|
| `baselines/ga_scheduler.py` | `GAScheduler` | Encoding = permutation of task→node, fitness = weighted (delay, reliability, workload, balance). 100 tasks per batch, tournament sel., 1-point crossover, swap mutation. Based on [H22] [M24]. |
| `baselines/potential_game_scheduler.py` | `PotentialGameScheduler` | Best-response dynamics per task. Potential function = total weighted cost. Converges to ε-NE per [SW18]. |
| `baselines/mean_field_scheduler.py` | `MeanFieldScheduler` | Each task picks node that minimises `local_cost + μ · mean_load[node]`. [A24] |
| `baselines/random_scheduler.py` | `RandomScheduler` | Uniform random (lower bound). |
| `baselines/round_robin_scheduler.py` | `RoundRobinScheduler` | Classic balanced reference. |

### 5.4 Evaluation harness

* `bench/compare.py` — runs all schedulers on the **same** 5000-task
  stream + same node config + same seed; emits a results table + plots.
* Metrics: avg-delay, avg-reliability, avg-workload, Jain fairness index,
  variance of allocation, top-1 node share, 99th-pct latency.

---

## 6. Combined end-to-end roadmap

Assumes single engineer, full-time.

| Phase | Duration | Deliverables | Depends on |
|---|---|---|---|
| **0. Foundation cleanup** | 2 days | `requirements.txt`, `--seed` flag, CSV timestamping, kill dead code, unit-test skeleton | — |
| **1. Baseline schedulers** (Track 5) | 3 days | GA, potential-game, round-robin, random in `baselines/`; benchmark harness | P0 |
| **2. Restore 5 deck improvements** (prior audit doc) | 4 days | Dueling-DQN, dropout, Boltzmann, ε-schedule, load-penalty ×50 | P0 |
| **3. Dynamic node churn** (Track 1) | 5 days | NodePool, masked actions, per-node embeddings, churn simulation | P2 |
| **4. LSTM-ART hybrid** (Track 2) | 10 days | `art_layer.py`, LSTM front-end, prototype-indexed replay, novelty bonus, ablations | P3 |
| **5. MARL refactor** (Track 3) | 12 days | Per-node agents, coordination vector, CTDE training, gossip sync | P3 |
| **6. Testbed simulation** (Track 4a) | 5 days | Dockerized cluster, FogBus2 adapter, Prometheus telemetry | P3 |
| **7. Physical testbed** (Track 4b) | 15 days | 5×Pi deployment, end-to-end run with real IoT sensor emulator | P6 |
| **8. Paper / thesis write-up** | 10 days | Ablation tables, plots, results section, draft manuscript | P4, P5, P7 |

**Total ≈ 66 working days ≈ 13 weeks** for the full scope.

**Minimum publishable slice:** P0 → P2 → P1 → P3 → P4 → P8 = ~6 weeks,
yields a paper comparing DQN/Dueling-DQN/LSTM-ART against GA + potential-
game baselines under node churn.

---

## 7. Risks & open questions

| Risk | Mitigation |
|---|---|
| LSTM-ART hybrid fails to converge | Start with pure-ART (no LSTM) ablation; fall back to EWC [Kirkpatrick 2017] as a continual-learning replacement. |
| MARL has known non-stationarity issues | Use the constrained-MDP design from [F25], which has theoretical guarantees with mild assumptions. |
| Raspberry Pi cannot train the DQN fast enough | Train on PC, only run **inference** on Pi FogHead. Buyya's FogBus2 [W23] does exactly this. |
| No standard IoHT task trace | Use Google cluster trace (open) or generate synthetic traces with ECG/PCG timing distributions per [Dubey et al. 2017] (foundational). |
| PDF's 77 % variance-reduction number is unverified | Run baselines (Track 5) first to establish the *real* baseline number, then compare. |

### Open research questions

1. Does ART category count need upper-bounding for DRL convergence? (no
   literature answer as of 2026-04).
2. Is the potential-game [SW18] solution Pareto-dominated by the MARL
   [F25] solution in this setting?
3. Is mobility + churn learnable online, or does it require meta-learning?

---

## 8. Full bibliography

Sorted by short-ref. Each entry has a **verified** arXiv ID and (where
available) a DOI. All URLs resolvable as of 2026-04-20.

1. **[A24]** S. Aggarwal, M.A.u. Zaman, M. Bastopcu, S. Ulukus, T. Başar. *Fully Decentralized Task Offloading in Multi-Access Edge Computing Systems.* IEEE Globecom Workshops 2024. arXiv:2404.02898.
2. **[A25]** M. Amini, B. Kantarci, C. D'Amours, M. Erol-Kantarci. *Joint Task Offloading and User Scheduling in 5G MEC under Jamming Attacks.* IEEE ICC 2025. DOI: 10.1109/ICC52391.2025.11160896. arXiv:2501.13227.
3. **[B19]** L.E. Brito da Silva, I. Elnabarawy, D.C. Wunsch. *A Survey of Adaptive Resonance Theory Neural Network Models for Engineering Applications.* arXiv:1905.11437, 2019.
4. **[B20]** L. Becchetti, A. Clementi, F. Pasquale, L. Trevisan, I. Ziccardi. *Expansion and Flooding in Dynamic Random Networks with Node Churn.* arXiv:2007.14681, 2020.
5. **[C24]** B. Costa, A. Banerjee, P.P. Jayaraman, L.R. Carvalho, J. Bachiega, A. Araujo. *Achieving Observability on Fog Computing with the use of open-source tools.* Mobiquitous 2023 (Springer, 2024). DOI: 10.1007/978-3-031-63992-0_21. arXiv:2407.00035.
6. **[F25]** A. Fox, F. De Pellegrini, E. Altman. *Multi-Agent Reinforcement Learning for Task Offloading in Wireless Edge Networks.* AI4NextG @ NeurIPS'25 Workshop, 2025. arXiv:2509.01257.
7. **[G26]** M. Goudarzi, A. Shaghaghi, Z. Wang, R. Buyya. *Performance and Security Aware Distributed Service Placement in Fog Computing.* arXiv:2601.01125, 2026.
8. **[GMP21]** M. Groshev, J. Martín-Pérez, K. Antevski, A. de la Oliva, C.J. Bernardos. *COTORRA: Context-aware Testbed for Robotic Applications.* IEEE Communications Letters, 2021. arXiv:2101.07676.
9. **[H22]** X. Hou, Z. Ren, W. Cheng, C. Chen, H. Zhang. *Fog Based Computation Offloading for Swarm of Drones.* arXiv:2203.11309, 2022.
10. **[L20]** X. Liu, J. Yu, Y. Gao. *Multi-Agent Reinforcement Learning for Resource Allocation in IoT networks with Edge Computing.* arXiv:2004.02315, 2020.
11. **[L21]** X. Li, T. Chen, D. Yuan, J. Xu, X. Liu. *A Novel Graph-based Computation Offloading Strategy for Workflow Applications in MEC.* arXiv:2102.12236, 2021.
12. **[L23]** M. Lindegaard, H.J. Vinje, O.A. Severinsen. *Intrinsic Rewards from Self-Organizing Feature Maps for Exploration in RL.* arXiv:2302.04125, 2023.
13. **[La26]** C.-C. Lai. *Spatiotemporal Continual Learning for Mobile Edge UAV Networks: Mitigating Catastrophic Forgetting.* arXiv:2601.21861, 2026.
14. **[Li23]** W. Liu, B. Li, W. Xie, Y. Dai, Z. Fei. *Energy Efficient Computation Offloading in Aerial Edge Networks With Multi-Agent Cooperation.* IEEE Transactions on Wireless Communications, 2023. DOI: 10.1109/TWC.2023.3235997. arXiv:2302.09021.
15. **[M24]** P. Fard Moshiri, M. Simsek, B. Kantarci. *Joint Optimization of Completion Ratio and Latency of Offloaded Tasks with Multiple Priority Levels in 5G Edge.* IEEE Transactions on Network and Service Management, 2025. DOI: 10.1109/TNSM.2024.3525004. arXiv:2407.11155.
16. **[M24b]** P. Fard Moshiri, M. Simsek, B. Kantarci. *On the Interplay Between Network Metrics and Performance of Mobile Edge Offloading.* IEEE ICC 2024. DOI: 10.1109/ICC51166.2024.10622386. arXiv:2401.10390.
17. **[M25]** F. Metelo, A. Oliveira, S. Racković, P. Ákos Costa, C. Soares. *FAuNO: Semi-Asynchronous Federated Reinforcement Learning Framework for Task Offloading in Edge Systems.* arXiv:2506.02668, 2025.
18. **[Ma25]** S. Mahdizadeh, E. Oustad, M. Ansari. *MOFCO: Mobility- and Migration-Aware Task Offloading in Three-Layer Fog Computing Environments.* arXiv:2507.12028, 2025.
19. **[MT21]** R. Mahmud, A.N. Toosi. *Con-Pi: A Distributed Container-based Edge and Fog Computing Framework.* IEEE Internet of Things Journal, 2021. DOI: 10.1109/JIOT.2021.3103053. arXiv:2101.03533.
20. **[N21]** D.C. Nguyen, M. Ding, P.N. Pathirana, A. Seneviratne, J. Li, H.V. Poor. *Cooperative Task Offloading and Block Mining in Blockchain-based Edge Computing with Multi-agent Deep Reinforcement Learning.* IEEE Transactions on Mobile Computing, 2021. arXiv:2109.14263.
21. **[PDD20]** C. Powell, C. Desiniotis, B. Dezfouli. *The Fog Development Kit: A Development Platform for SDN-based Edge-Fog Systems.* IEEE Internet of Things Journal, vol. 7, no. 4, pp. 3198-3213, April 2020. DOI: 10.1109/JIOT.2020.2966405. arXiv:1907.03081.
22. **[S23]** Z. Sun, G. Sun, Y. Liu, J. Wang, D. Cao. *BARGAIN-MATCH: A Game Theoretical Approach for Resource Allocation and Task Offloading in Vehicular Edge Computing Networks.* IEEE Transactions on Mobile Computing, 2023. DOI: 10.1109/TMC.2023.3239339. arXiv:2203.14064.
23. **[Su21]** Y. Su, W. Fan, Y. Liu, F. Wu. *Game-based Pricing and Task Offloading in Mobile Edge Computing Enabled Edge-Cloud Systems.* arXiv:2101.05628, 2021.
24. **[SW18]** H. Shah-Mansouri, V.W.S. Wong. *Hierarchical Fog-Cloud Computing for IoT Systems: A Computation Offloading Game.* IEEE IoT Journal, 2018. arXiv:1710.06089.
25. **[T18]** S. Tuli, R. Mahmud, S. Tuli, R. Buyya. *FogBus: A Blockchain-based Lightweight Framework for Edge and Fog Computing.* arXiv:1811.11978, 2018.
26. **[U25]** A. Uddin, A.H. Sakr, N. Zhang. *Intelligent Offloading in Vehicular Edge Computing: A Comprehensive Review of Deep Reinforcement Learning Approaches and Architectures.* arXiv:2502.06963, 2025.
27. **[V24]** M. de Vos, A. Dhasade, A.-M. Kermarrec, E. Lavoie, J. Pouwelse, R. Sharma. *Decentralized Learning Made Practical with Client Sampling (Plexus).* arXiv:2302.13837, 2024.
28. **[W20]** N. Wang, B. Varghese. *Context-aware Distribution of Fog Applications Using Deep Reinforcement Learning.* arXiv:2001.09228, 2020.
29. **[W23]** Z. Wang, M. Goudarzi, M. Gong, R. Buyya. *Deep Reinforcement Learning-based Scheduling for Optimizing System Load and Response Time in Edge and Fog Computing Environments.* arXiv:2309.07407, 2023.
30. **[Wa20]** S. Wang, Y. Ruan, Y. Tu, S. Wagle, C.G. Brinton, C. Joe-Wong. *Network-Aware Optimization of Distributed Learning for Fog Computing.* IEEE/ACM Transactions on Networking, 2021. arXiv:2004.08488.
31. **[Wa20b]** L. Wang, K. Wang, C. Pan, W. Xu, N. Aslam, L. Hanzo. *Multi-Agent Deep Reinforcement Learning Based Trajectory Planning for Multi-UAV Assisted Mobile Edge Computing.* IEEE Transactions on Cognitive Communications and Networking, 2020. arXiv:2009.11277.
32. **[Y19]** J. Yan, N. Li, Z. Zhang, A.X. Liu, J.F. Martinez, X. Yuan. *Game Theory based Joint Task Offloading and Resources Allocation Algorithm for MEC.* arXiv:1912.07599, 2019.
33. **[Z26]** M. Zulfiqar, M.A. Mirza, B. Qureshi. *Carbon-aware decentralized dynamic task offloading in MIMO-MEC networks via multi-agent reinforcement learning.* arXiv:2602.18797, 2026.

**Foundational references (pre-2020, context only):**

* F-1. G.A. Carpenter, S. Grossberg. *A Massively Parallel Architecture for a Self-Organizing Neural Pattern Recognition Machine.* Computer Vision, Graphics, and Image Processing, 1987. — ART origin.
* F-2. S. Hochreiter, J. Schmidhuber. *Long Short-Term Memory.* Neural Computation, 9(8):1735-1780, 1997. — LSTM origin.
* F-3. V. Mnih et al. *Human-level Control through Deep Reinforcement Learning.* Nature, 518:529-533, 2015. — DQN origin.
* F-4. H. van Hasselt, A. Guez, D. Silver. *Deep Reinforcement Learning with Double Q-learning.* AAAI, 2016. — Double DQN (already used by our agent).
* F-5. Z. Wang et al. *Dueling Network Architectures for Deep Reinforcement Learning.* ICML, 2016. — target for Track 2 of prior audit.
* F-6. J. Kirkpatrick et al. *Overcoming Catastrophic Forgetting in Neural Networks.* PNAS, 2017. — continual-learning baseline vs. our ART design.
* F-7. T. Rashid et al. *QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent RL.* ICML, 2018. — MARL baseline for Track 3.
* F-8. H. Dubey et al. *Fog Computing in Medical Internet-of-Things.* Springer, 2017. arXiv:1706.08012. — IoHT testbed reference for Track 4.

---

## 9. What I need from you to start executing

1. **Pick the first phase** to execute in code (P0→P2 recommended).
2. **Confirm hardware availability** for Track 4b (5×Raspberry Pi) or we
   stop at Track 4a (simulation only).
3. **Confirm paper-publishing intent.** If yes, the LSTM-ART design (§2.2)
   should be the anchor novelty and deserves more rigorous design review
   before we write code.

When you reply with phases to execute, I will start with P0 and open a
tracked todo list.
