import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import csv
from collections import deque
from utils.logger import log
from models.delay_model import calculate_total_delay
from models.reliability_model import calculate_total_reliability
from models.workload_model import calculate_workload
from fog_head.art_layer import FuzzyART

# Define constants
SPEED_OF_LIGHT = 3e8  # Speed of light in meters per second


class DQN(nn.Module):
    """LSTM encoder + Dueling DQN head.

    P4 architecture (see ``docs/P4_DESIGN.md``):

        x_t ──▶ LSTM(hidden_dim) ──▶ h_t ──▶ Dueling head ──▶ Q(s, a)

    The class name ``DQN`` is retained so the rest of the codebase and any
    legacy imports keep working; ``DuelingDQN`` / ``LSTMDuelingDQN`` are
    documented aliases.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        dropout: float = 0.2,
        use_lstm: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.use_lstm = use_lstm

        # --- Encoder (P4 / P9 ablation) -----------------------------------
        # ``use_lstm=True``  : LSTM(hidden_dim)            -- recurrent path
        # ``use_lstm=False`` : Linear -> ReLU -> Linear    -- MLP ablation
        # Both produce a tensor of shape [B, hidden_dim] for the dueling
        # head. The MLP path returns ``None`` for the hidden state so the
        # caller's signature stays uniform across the ablation grid.
        self.input_dropout = nn.Dropout(dropout)
        if use_lstm:
            self.lstm = nn.LSTM(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.mlp_encoder = None
        else:
            self.lstm = None
            self.mlp_encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )

        # --- Dueling head -------------------------------------------------
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def encode(self, x, hidden=None):
        """Run the encoder and return ``(h, hidden)``.

        ``x`` may be:
          * [B, F]          -- treated as a single timestep (unsqueezed
                              for LSTM, kept 2-D for MLP).
          * [B, T, F]       -- full sequence (LSTM uses last timestep,
                              MLP averages across the time axis).

        For the MLP path ``hidden`` is always ``None``; we still accept
        and return it so callers can use a uniform signature.
        """
        if self.use_lstm:
            if x.dim() == 2:
                x = x.unsqueeze(1)  # -> [B, 1, F]
            x = self.input_dropout(x)
            out, hidden = self.lstm(x, hidden)
            h = out[:, -1, :]
            return h, hidden
        # MLP ablation path.
        if x.dim() == 3:
            x = x.mean(dim=1)
        x = self.input_dropout(x)
        h = self.mlp_encoder(x)
        return h, None

    def forward(self, x, hidden=None, return_hidden: bool = False):
        h, hidden_out = self.encode(x, hidden)
        v = self.value_head(h)  # [B, 1]
        a = self.advantage_head(h)  # [B, A]
        q = v + (a - a.mean(dim=-1, keepdim=True))
        if return_hidden:
            return q, h, hidden_out
        return q


# Aliases for readability elsewhere in the codebase.
DuelingDQN = DQN
LSTMDuelingDQN = DQN


class DRLAgent:
    def __init__(
        self,
        hidden_dim=128,
        lr=0.0001,
        gamma=0.99,
        run_dir: str | None = None,
        use_lstm: bool = True,
        use_art: bool = True,
    ):
        # P9 ablation flags. The four combinations
        # (lstm on/off) x (art on/off) populate the 2x2 grid in
        # docs/CHURN_RECOVERY_DESIGN.md.
        self.use_lstm = bool(use_lstm)
        self.use_art = bool(use_art)
        # Initialize device first
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(
            f"Using device: {self.device} "
            f"(use_lstm={self.use_lstm}, use_art={self.use_art})"
        )

        # Per-run output directory; CSVs are written here so repeated runs do
        # not overwrite one another.
        self.run_dir = run_dir or "."
        os.makedirs(self.run_dir, exist_ok=True)

        # Store initialization parameters until we know dimensions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.initialized = False

        # Initialize other non-model parameters
        # P4: per-prototype replay buckets. One deque per ART prototype so
        # stratified sampling can give each regime equal representation.
        # ``m_max`` is mirrored from the ART config below.
        # P9: when ``use_art=False`` we collapse to a single-bucket buffer
        # of equivalent total capacity so replay sampling is the standard
        # uniform-DQN behaviour. This isolates the contribution of the
        # ART regime detector.
        self.art_m_max = 32 if self.use_art else 1
        self.replay_per_bucket = max(1, 10_000 // self.art_m_max)
        self.memory_buckets: dict[int, deque] = {
            k: deque(maxlen=self.replay_per_bucket) for k in range(self.art_m_max)
        }
        # Back-compat shim: ``self.memory`` is a read-only view over all
        # buckets so callers that still introspect ``len(agent.memory)``
        # keep working.
        self.batch_size = 64
        self.update_target_steps = 100
        # P4+: Replay warmup. During the first ``warmup_steps`` scheduling
        # decisions we force the selection to pure-random (mask-aware) so
        # the replay buffer fills with diverse experience BEFORE the
        # ε-greedy path starts exploiting Q-values. Without this the agent
        # commits to whatever random init favored and latency blows up
        # (verified on runs/sweep_v3).
        self.warmup_steps = 60
        # P4+: Training intensity. One gradient step per scheduling
        # decision gives ~240 updates on a 300-task run, which is not
        # enough for the LSTM+ART+Dueling network to converge. Doing a
        # small number of replay updates per decision amortises that
        # cost so the agent actually learns within a single run.
        self.train_iters_per_step = 4
        self.steps = 0
        self.early_stopping_patience = (
            10  # Stop training if no improvement for 10 steps
        )
        self.best_loss = float("inf")
        self.no_improvement_steps = 0
        # P4+: raised to 15.0 after observing DRL collapse to one node on
        # runs/sweep_v4..v6. With the relative overload ratio a coefficient
        # of 5.0 was not enough to counter the (mis-learned) "this node
        # is best" signal; 15.0 + the quadratic shape ensures any node
        # that drifts above 1.5x its fair share gets a strong penalty.
        self.overload_weight = 15.0
        self.delay_weight = 0.3
        self.q_values_csv_path = os.path.join(self.run_dir, "q_values.csv")
        self.task_allocation_csv_path = os.path.join(
            self.run_dir, "task_allocation.csv"
        )
        self.loss_csv_path = os.path.join(self.run_dir, "losses.csv")
        self.rewards_csv_path = os.path.join(self.run_dir, "rewards.csv")
        self.total_rewards = 0  # Track cumulative rewards
        self.average_rewards = []  # Store average rewards for each step
        # P2: Enhanced epsilon schedule with periodic re-heating.
        # Motivation: on non-stationary workloads a monotone decay traps the
        # agent in local optima; periodic re-heating restores exploration
        # without wiping learned weights. Cf. Pislar et al. 2021
        # (arXiv:2110.06686) "When should agents explore?" for the schedule
        # family.
        self.epsilon = 1.0  # Start with full exploration
        self.epsilon_min = 0.20  # Floor below which we never decay
        # P4+: decay must be aggressive enough to actually exploit Q-values
        # on <=500-task runs. The old 0.995 gave ε≈0.22 after 300 steps;
        # 0.992 gives ε≈0.09 at step 300 (combined with floor 0.20 ->
        # effective 0.20). That keeps meaningful exploration running
        # throughout short episodes while still letting the agent lean on
        # learned preferences.
        self.epsilon_decay = 0.992
        self.epsilon_reheat_period = 500  # Steps between re-heat events
        self.epsilon_reheat_level = 0.5  # Value epsilon jumps back up to
        self.epsilon_floor = 0.05  # Guaranteed pure-random floor (safety net)
        # P2: Boltzmann (softmax) exploration.
        # Decay slower than ε: the exploitation path uses argmax anyway,
        # so Boltzmann is only triggered under the ε budget where we want
        # Q-informed stochastic exploration, not near-greedy behaviour.
        self.boltzmann_tau = 1.0  # Softmax temperature; annealed
        self.boltzmann_tau_min = 0.2
        self.boltzmann_tau_decay = 0.995
        self.entropy_target = 0.7  # Target normalized allocation entropy

        # Add running normalization statistics
        self.running_mean = np.zeros(
            3
        )  # Placeholder, will be updated during initialization
        self.running_var = np.ones(
            3
        )  # Placeholder, will be updated during initialization
        self.count = 0
        self.decay = 0.999  # Decay factor for running statistics

        # Add selection counters
        self.random_selections = 0
        self.qvalue_selections = 0

        # Add reward scaling parameters
        self.reward_scale = 0.1
        self.reward_clip = 1.0

        # Add loss thresholds
        self.max_loss_threshold = 1000.0
        self.min_loss_threshold = 1e-8

        # Tighter gradient clipping
        self.grad_clip_val = 1.0  # Increased from 0.1

        # Implement reward statistics for normalization
        self.reward_mean = 0
        self.reward_std = 1
        self.reward_decay = 0.99

        # P4+ reward-rework weights. Under the pre-rework schedule the
        # performance terms (delay/reliability/workload) were collectively
        # 0.6 of the reward and gated behind a 1000-step warm-up. Now they
        # dominate from step 0 and the balance terms are kept small enough
        # to not overpower the latency gradient at the few-hundred-task
        # scale we actually run at.
        self.delay_weight = 0.5
        self.reliability_weight = 0.2
        self.workload_weight = 0.2
        self.diversity_weight = 0.15
        self.entropy_bonus_weight = 0.1

        # Add allocation history window
        self.allocation_window = 200  # Doubled window size
        self.allocation_history = []

        # Enhanced normalization
        self.reward_ema_alpha = 0.01  # Slower moving average
        self.state_ema_alpha = 0.005
        self.clip_value = 5.0  # Clip normalized values

        # Add dimension tracking
        self.base_dim = None
        self.enhanced_dim = None

        # Training stability
        # P4: recurrent hidden state carried across calls to ``schedule_task``.
        # ``None`` triggers LSTM zero-init on the first forward pass.
        self._lstm_hidden = None
        # P4: ART layer is lazy-initialised in ``initialize_model`` once we
        # know the embedding dimension. Novelty weight drives the intrinsic
        # reward bonus.
        self.art: FuzzyART | None = None
        self.art_rho = 0.85
        self.art_alpha = 1e-3
        self.art_beta = 0.3
        # P9: novelty bonus only fires when ART is enabled; the ablation
        # cells without ART set ``_last_novelty=0`` for every transition.
        self.lambda_novelty = 0.1 if self.use_art else 0.0
        self._last_prototype_id: int = 0
        self._last_novelty: float = 0.0
        # P4: Target network update period matches Kapturowski et al. 2019
        # for recurrent DQN variants (was 10 under P2 which was too tight
        # for an LSTM encoder).
        self.target_update_freq = 500  # More frequent target updates
        self.learning_rate_decay = 0.9999  # Learning rate decay
        self.min_lr = 1e-5  # Minimum learning rate
        self.min_exploration_steps = 1000  # Minimum exploration period
        # P3: Optional boolean mask of active nodes. ``None`` means all active.
        # Updated via :meth:`set_active_mask` before each ``schedule_task``.
        self._active_mask: np.ndarray | None = None

    def set_active_mask(self, mask: np.ndarray | None) -> None:
        """Set which output neurons correspond to currently-active nodes.

        When set, both the Boltzmann softmax and the pure-random floor only
        draw from the indices where ``mask[i]`` is True. Required for P3
        node churn where the topology grows/shrinks at runtime.
        """
        self._active_mask = mask if mask is None else np.asarray(mask, dtype=bool)

    def initialize_model(self, state_space, fog_nodes):
        """Initialize model with correct dimensions from actual data"""
        if self.initialized:
            return

        # Calculate base dimensions
        self.base_dim = np.array(state_space).shape[1]  # Base metrics (3)
        node_dim = len(fog_nodes)  # Node frequencies

        # Calculate enhanced state dimensions
        allocation_dim = node_dim  # Current distribution
        trend_dim = node_dim - 1  # Trend features (differences)
        temporal_dim = 2  # Normalized step and entropy

        # Total enhanced dimension
        self.enhanced_dim = (
            self.base_dim  # Original metrics
            + allocation_dim  # Allocation statistics
            + trend_dim  # Trend features
            + temporal_dim  # Time and entropy features
        )

        log(
            f"Initializing model with dimensions - Base: {self.base_dim}, "
            f"Enhanced: {self.enhanced_dim}, Output: {len(fog_nodes)}"
        )

        # Initialize models with enhanced dimensions
        try:
            self.model = DQN(
                self.enhanced_dim,
                self.hidden_dim,
                len(fog_nodes),
                use_lstm=self.use_lstm,
            ).to(self.device)
            self.target_model = DQN(
                self.enhanced_dim,
                self.hidden_dim,
                len(fog_nodes),
                use_lstm=self.use_lstm,
            ).to(self.device)
            self.target_model.load_state_dict(self.model.state_dict())

            # Initialize optimizer
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

            # P4 / P9: Fuzzy ART layer over the encoder embedding. Skipped
            # in the ``use_art=False`` ablation; downstream code already
            # treats ``self.art is None`` as "no novelty signal, single
            # replay bucket".
            if self.use_art:
                self.art = FuzzyART(
                    input_dim=self.hidden_dim,
                    rho=self.art_rho,
                    alpha=self.art_alpha,
                    beta=self.art_beta,
                    m_max=self.art_m_max,
                )
            else:
                self.art = None

            log("Models successfully initialized and moved to device")
        except Exception as e:
            log(f"Error initializing models: {str(e)}")
            raise

        # Initialize running statistics with enhanced dimension
        self.running_mean = np.zeros(self.enhanced_dim)
        self.running_var = np.ones(self.enhanced_dim)

        # Initialize tracking dictionaries with correct dimensions
        self.task_allocation = {i: 0 for i in range(len(fog_nodes))}
        self.node_history = {i: [] for i in range(len(fog_nodes))}

        # Initialize CSV files with correct dimensions
        self._initialize_csv_files(len(fog_nodes))

        self.initialized = True
        log("Model initialization complete")

    def _initialize_csv_files(self, output_dim):
        """Initialize CSV files with correct dimensions"""
        # Initialize Q-values CSV
        with open(self.q_values_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([f"Node_{i}" for i in range(output_dim)])

        # Initialize task allocation CSV file with headers
        with open(self.task_allocation_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([f"Node_{i}" for i in range(output_dim)])  # Header row

        # Initialize loss CSV file with headers
        with open(self.loss_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Task_ID", "Loss"])  # Header row

        # Initialize rewards CSV file with headers
        with open(self.rewards_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Step", "Reward"])  # Header row

    def update_normalization_stats(self, state_space):
        """Update running mean and variance using properly shaped states"""
        batch = np.array(state_space)
        if len(batch.shape) == 1:
            batch = batch.reshape(1, -1)

        # Verify dimensions
        if batch.shape[1] != self.enhanced_dim:
            raise ValueError(
                f"Enhanced state dimension {batch.shape[1]} does not match "
                f"running statistics dimension {self.enhanced_dim}"
            )

        batch_mean = np.mean(batch, axis=0)
        batch_var = np.var(batch, axis=0)
        batch_count = batch.shape[0]

        # Update running statistics
        delta = batch_mean - self.running_mean
        self.count += batch_count
        self.running_mean += delta * batch_count / self.count

        # Update running variance
        m_a = self.running_var * (self.count - batch_count)
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / self.count
        self.running_var = M2 / self.count

    def normalize_state(self, state):
        """Normalize state using running statistics with proper reshaping"""
        state = np.array(state)

        # If state is 2D (multiple nodes), enhance each row
        if len(state.shape) == 2:
            enhanced_states = []
            for node_idx in range(state.shape[0]):
                enhanced_state = self.update_state_representation(state[node_idx])
                enhanced_states.append(enhanced_state)
            state = np.array(enhanced_states)
        else:
            # If state is 1D (single node), enhance it directly
            state = self.update_state_representation(state)
            state = state.reshape(1, -1)  # Add batch dimension

        # Now normalize with proper broadcasting
        normalized = (state - self.running_mean) / (np.sqrt(self.running_var) + 1e-8)
        return normalized

    def schedule_task(self, state_space, fog_nodes, task):
        # log(f"Raw State Space: {state_space}")

        # Initialize model if not already done
        if not self.initialized:
            self.initialize_model(state_space, fog_nodes)

        # Store raw metrics before normalization
        raw_state_space = np.array(state_space, dtype=np.float32)
        if np.any(np.isnan(raw_state_space)) or np.any(np.isinf(raw_state_space)):
            log("State space contains NaN or Inf values. Skipping task scheduling.")
            return None

        # Create enhanced states for all nodes
        enhanced_states = []
        for node_idx in range(raw_state_space.shape[0]):
            enhanced_state = self.update_state_representation(raw_state_space[node_idx])
            enhanced_states.append(enhanced_state)
        enhanced_states = np.array(enhanced_states)

        # Update normalization statistics with enhanced states
        self.update_normalization_stats(enhanced_states)

        # Normalize enhanced states
        normalized_states = (enhanced_states - self.running_mean) / (
            np.sqrt(self.running_var) + 1e-8
        )

        # Prepare state tensor
        state_tensor = torch.tensor(
            normalized_states, dtype=torch.float32, device=self.device
        )
        if len(state_tensor.shape) == 1:
            state_tensor = state_tensor.unsqueeze(0)

        # Get Q-values and the LSTM embedding of each candidate row (P4).
        with torch.no_grad():
            q_tensor, h_tensor, _ = self.model(state_tensor, return_hidden=True)
            q_values = q_tensor.cpu().numpy()
            h_np = h_tensor.cpu().numpy()  # [N, hidden_dim]

        # ------------------------------------------------------------------
        # P4: Fuzzy ART regime detection.
        # Use the mean embedding across candidate rows as the scene
        # descriptor for this scheduling decision. The ART layer returns a
        # prototype id (routing key for the per-bucket replay) and a
        # novelty score in [0, 1] fed into the intrinsic reward.
        # ------------------------------------------------------------------
        if self.art is not None:
            scene_embedding = h_np.mean(axis=0)
            prototype_id, novelty = self.art.step(scene_embedding)
        else:
            prototype_id, novelty = 0, 0.0
        self._last_prototype_id = int(prototype_id)
        self._last_novelty = float(novelty)

        # ------------------------------------------------------------------
        # P2: fix latent shape bug in the legacy code.
        #
        # ``state_tensor`` has shape [N, enhanced_dim] -- one row per
        # candidate node. The network produces [N, N] Q-values where
        # Q[i, j] = "if we evaluate from node i's perspective, the value of
        # taking action j". The training path stores (state=s_i, action=i)
        # and fits Q(s_i, a=i), so scheduling must consume the **diagonal**
        # Q[i, i] to stay consistent. The legacy code flattened the matrix
        # and silently clamped argmax>=N to 0, masking the bug.
        # ------------------------------------------------------------------
        if q_values.ndim == 2 and q_values.shape[0] == q_values.shape[1] == len(
            fog_nodes
        ):
            q_values = np.diag(q_values)
        else:
            q_values = q_values.flatten()[: len(fog_nodes)]

        # Save Q-values to CSV
        with open(self.q_values_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(q_values)

        # log(f"Q-Values: {q_values}")

        # ------------------------------------------------------------------
        # P4+ selection rule: **ε-greedy over the active-node mask**.
        # Earlier iterations used pure Boltzmann (softmax) sampling, which
        # for the modest Q-value magnitudes the Dueling head produces on
        # few-hundred-step runs acts almost uniform (verified on
        # runs/sweep_v1). We switch to ε-greedy so the agent commits to
        # argmax once it has a ranked preference, falling back to the
        # Boltzmann softmax only under the (small) ε budget. The ε-floor
        # + re-heat safety net from P2 is preserved.
        # ------------------------------------------------------------------
        active_mask = getattr(self, "_active_mask", None)
        if active_mask is None:
            active_mask = np.ones(len(fog_nodes), dtype=bool)
        valid_indices = np.where(active_mask)[0]

        def _sample_boltzmann():
            masked_q = np.where(active_mask, q_values, -np.inf)
            tau = max(self.boltzmann_tau, self.boltzmann_tau_min)
            z = masked_q / tau
            finite = np.isfinite(z)
            if not finite.any():
                return int(np.random.choice(valid_indices))
            z = z - z[finite].max()
            exp_z = np.where(finite, np.exp(z), 0.0)
            s = exp_z.sum()
            if s <= 0 or not np.isfinite(s):
                return int(np.random.choice(valid_indices))
            probs = exp_z / s
            return int(np.random.choice(len(fog_nodes), p=probs))

        roll = np.random.rand()
        if self.steps < self.warmup_steps:
            # P4+: Imitation warmup. During warmup we pick the argmin of
            # the delay signal (raw_state_space column 0). This behaves
            # like a greedy-latency teacher and fills the replay buffer
            # with *good* transitions from which the network can
            # bootstrap a useful Q-function, rather than the pure-random
            # exploration that previously left Q-values uninformative.
            # Noise is added with probability 0.3 so the buffer still
            # sees a diverse set of actions and doesn't degenerate into
            # a behavioural clone of greedy.
            if np.random.rand() < 0.3:
                selected_node_index = int(np.random.choice(valid_indices))
            else:
                masked_delay = np.where(active_mask, raw_state_space[:, 0], np.inf)
                selected_node_index = int(np.argmin(masked_delay))
            self.random_selections += 1
            log(
                f"Imitation warmup -> Node {selected_node_index} "
                f"(step {self.steps}/{self.warmup_steps})"
            )
        elif roll < self.epsilon_floor:
            # Pure-random safety net (never disabled).
            selected_node_index = int(np.random.choice(valid_indices))
            self.random_selections += 1
            log(
                f"Pure-random floor -> Node {selected_node_index} "
                f"(random total: {self.random_selections})"
            )
        elif roll < self.epsilon:
            # Exploration: sample from Boltzmann softmax over active nodes
            # so exploration is still Q-informed, not pure uniform.
            selected_node_index = _sample_boltzmann()
            self.random_selections += 1
            log(
                f"Boltzmann explore tau={self.boltzmann_tau:.3f} "
                f"-> Node {selected_node_index}"
            )
        else:
            # Exploitation: argmax over active nodes.
            masked_q = np.where(active_mask, q_values, -np.inf)
            selected_node_index = int(np.argmax(masked_q))
            self.qvalue_selections += 1
            log(
                f"Argmax exploit -> Node {selected_node_index} "
                f"(greedy total: {self.qvalue_selections})"
            )

        # Anneal Boltzmann temperature each step.
        self.boltzmann_tau = max(
            self.boltzmann_tau * self.boltzmann_tau_decay,
            self.boltzmann_tau_min,
        )

        log(
            f"Selection stats - Random: {self.random_selections}, "
            f"Boltzmann: {self.qvalue_selections}, "
            f"Total: {self.random_selections + self.qvalue_selections}"
        )

        # Enhanced epsilon schedule: decay + periodic re-heat.
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
        if (
            self.steps > 0
            and self.epsilon_reheat_period > 0
            and self.steps % self.epsilon_reheat_period == 0
        ):
            self.epsilon = max(self.epsilon, self.epsilon_reheat_level)
            # Also give Boltzmann temperature a boost so exploration is real.
            self.boltzmann_tau = max(self.boltzmann_tau, 1.0)
            log(f"Epsilon re-heated to {self.epsilon} at step {self.steps}")
        log(f"Epsilon decayed to: {self.epsilon}")

        # Validate selected index
        if selected_node_index < 0 or selected_node_index >= len(fog_nodes):
            log(f"Invalid node index {selected_node_index}, defaulting to node 0")
            selected_node_index = 0

        # Ensure integer type for dictionary key
        selected_node_index = int(
            selected_node_index
        )  # Convert numpy.int64 to Python int

        # Single increment of task allocation counter
        self.task_allocation[selected_node_index] += 1
        log(f"Task Allocation: {self.task_allocation}")

        # Save task allocation to CSV
        with open(self.task_allocation_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([self.task_allocation[i] for i in range(len(fog_nodes))])

        # Use raw metrics directly from raw_state_space for reward calculation
        total_delay, reliability, workload = raw_state_space[selected_node_index]

        # Calculate reward using raw values
        reward = self.calculate_reward(
            total_delay, reliability, workload, selected_node_index
        )
        log(
            f"Selected Node: {selected_node_index}, Raw Metrics - Delay: {total_delay}, Reliability: {reliability}, Workload: {workload}"
        )

        # Update total rewards and calculate average reward
        self.total_rewards += reward
        average_reward = self.total_rewards / (self.steps + 1)
        self.average_rewards.append(average_reward)

        # Save reward and average reward to CSV
        with open(self.rewards_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([self.steps, average_reward])

        next_state = self.recalculate_state_space(fog_nodes, task)
        next_state_raw = np.array(next_state, dtype=np.float32)

        # Enhance and normalize next state
        next_enhanced_states = []
        for node_idx in range(next_state_raw.shape[0]):
            next_enhanced_state = self.update_state_representation(
                next_state_raw[node_idx]
            )
            next_enhanced_states.append(next_enhanced_state)
        next_enhanced_states = np.array(next_enhanced_states)
        next_normalized_states = (next_enhanced_states - self.running_mean) / (
            np.sqrt(self.running_var) + 1e-8
        )

        # Use the selected node's enhanced states for transition
        self.store_transition(
            enhanced_states[selected_node_index],
            selected_node_index,
            reward,
            next_enhanced_states[selected_node_index],
            self._is_task_complete(task, fog_nodes[selected_node_index]),
        )

        # Train (P4+: multiple replay updates per scheduling decision).
        for _ in range(self.train_iters_per_step):
            self.train()

        # Increment step counter after training
        self.steps += 1

        # Update allocation history
        if len(self.allocation_history) >= self.allocation_window:
            self.allocation_history.pop(0)
        self.allocation_history.append(selected_node_index)

        # Adaptive exploration rate using current selected node's state
        if len(self.allocation_history) > 0:
            recent_entropy = self.calculate_allocation_entropy()
            entropy_error = self.entropy_target - recent_entropy
            self.epsilon = np.clip(
                self.epsilon + 0.01 * entropy_error, self.epsilon_min, 0.9
            )

        return fog_nodes[selected_node_index]

    def _is_task_complete(self, task, selected_node):
        """Determine if task episode is complete"""
        # Task is done if:
        # 1. Task processing time exceeds deadline
        processing_time = calculate_total_delay(task, selected_node)
        if hasattr(task, "deadline") and processing_time > task.deadline:
            log(
                f"Task {task.task_id} exceeded deadline: {processing_time} > {task.deadline}"
            )
            return True

        # 2. Node reliability falls below threshold
        reliability = calculate_total_reliability(task, selected_node)
        if reliability < 0.5:  # Configurable threshold
            log(f"Node reliability too low: {reliability}")
            return True

        # 3. Node workload exceeds capacity
        workload = calculate_workload(task, selected_node)
        if hasattr(selected_node, "capacity") and workload > selected_node.capacity:
            log(
                f"Node workload exceeds capacity: {workload} > {selected_node.capacity}"
            )
            return True

        return False

    def recalculate_state_space(self, fog_nodes, task):
        updated_state_space = []
        log(f"Recalculating state space for Task ID: {task.task_id}")
        for node in fog_nodes:
            total_delay = calculate_total_delay(task, node)
            reliability = calculate_total_reliability(task, node)
            workload = calculate_workload(task, node)
            updated_state_space.append((total_delay, reliability, workload))
            log(
                f"Fog Node {node.node_id} -> Total Delay: {total_delay}, Reliability: {reliability}, Workload: {workload}"
            )
        return updated_state_space

    def scale_reward(self, reward):
        """Reward normalization via running EMA mean/std and log-compression.

        Currently **unused** in the schedule/train hot path; kept as a utility
        for future reward-shaping experiments. If it remains unused by P2
        completion, delete it.
        """
        self.reward_mean = (
            1 - self.reward_ema_alpha
        ) * self.reward_mean + self.reward_ema_alpha * reward
        reward_delta = reward - self.reward_mean
        self.reward_std = (
            1 - self.reward_ema_alpha
        ) * self.reward_std + self.reward_ema_alpha * abs(reward_delta)
        scaled_reward = np.clip(
            reward_delta / (self.reward_std + 1e-8), -self.clip_value, self.clip_value
        )
        scaled_reward = np.sign(scaled_reward) * np.log(1 + abs(scaled_reward))
        return float(scaled_reward)

    def calculate_reward(self, total_delay, reliability, workload, node_id):
        # ------------------------------------------------------------------
        # P4+ reward rework. Diagnosis of the pre-rework reward:
        #   * `min_exploration_steps = 1000` gated the performance terms
        #     behind a linear schedule. For runs <1000 tasks the agent
        #     *never* saw a latency gradient -> flat Q-values, near-uniform
        #     Boltzmann selection, and performance indistinguishable from
        #     round-robin (verified by the v1 sweep on runs/sweep_v1).
        #   * `tanh(final_reward)` saturated in both directions, killing
        #     the gradient whenever |final_reward| > ~1.
        #   * `max_tasks_per_node = 800` gave ~0 overload signal at the
        #     300-task / 10-node scale we actually run at.
        # Fixes below: expose latency immediately, remove the tanh squash,
        # make the overload penalty relative to current total tasks.
        # ------------------------------------------------------------------

        # Normalize base metrics to [-1, 1]. The delay signal is now the
        # simulator's true expected completion time (see drl_adapter.py);
        # typical values on the 10-node default topology range from ~1s
        # (idle node) to ~200s (heavily piled-up node). We use a log-scale
        # mapping so both ends of that range produce a usable gradient.
        delay_clip = float(max(0.0, total_delay))
        # log1p(delay) gives 0.0 for idle, ~5.3 for 200s. Normalise so that
        # 5s -> ~0 reward component, 50s -> -0.7, 200s -> -1.
        norm_delay = float(np.clip(1.0 - np.log1p(delay_clip) / 3.0, -1.0, 1.0))
        norm_workload = float(np.clip(1.0 - workload / 20.0, -1.0, 1.0))
        norm_reliability = 2.0 * float(reliability) - 1.0

        # Current allocation profile.
        total_tasks = sum(self.task_allocation.values()) + 1e-8
        allocations = np.array(
            [self.task_allocation[i] for i in range(len(self.task_allocation))]
        )
        allocation_probs = allocations / total_tasks

        # Entropy bonus (rewards balanced distributions).
        entropy = -np.sum(allocation_probs * np.log(allocation_probs + 1e-10))
        max_entropy = np.log(len(self.task_allocation))
        entropy_score = entropy / max_entropy
        entropy_bonus = self.entropy_bonus_weight * (entropy_score - 0.5)

        # Diversity penalty: punish nodes that are over-allocated *relative
        # to the uniform target*. Same shape as before but with a gentler
        # exponential so it stops dominating for modest imbalance.
        node_freq = self.task_allocation[node_id] / total_tasks
        target_freq = 1.0 / len(self.task_allocation)
        freq_diff = node_freq - target_freq
        diversity_penalty = -self.diversity_weight * (np.exp(1.0 * freq_diff) - 1.0)

        # Overload penalty, RELATIVE to the current expected tasks-per-node.
        # When a node is ~2x above its fair share we start penalising; the
        # soft-plus-like shape keeps things smooth.
        expected_per_node = total_tasks / len(self.task_allocation)
        node_task_count = self.task_allocation[node_id]
        overload_ratio = max(0.0, node_task_count / (expected_per_node + 1e-8) - 1.0)
        overload_penalty = -self.overload_weight * (overload_ratio**2)

        # Combine components. Both sub-scores are now active from step 0
        # so the agent sees a latency gradient on the first transition.
        performance_score = (
            self.delay_weight * norm_delay
            + self.reliability_weight * norm_reliability
            + self.workload_weight * norm_workload
        )
        balance_score = diversity_penalty + entropy_bonus + overload_penalty

        # No more exploration-phase gate: performance always contributes.
        final_reward = performance_score + balance_score

        # Soft-clip into [-3, 3] instead of tanh-squashing. This preserves
        # gradient at the edges while keeping target Q-values bounded.
        shaped_reward = float(np.clip(final_reward, -3.0, 3.0))

        # P4: Novelty-based intrinsic reward.
        # ``self._last_novelty`` was written by the ART layer in
        # ``schedule_task`` just before this method was called. Adding a
        # small bonus (``lambda_novelty`` defaults to 0.1) encourages the
        # agent to visit genuinely novel regimes after churn. Set to 0 in
        # ablations to isolate the bucketing effect.
        shaped_reward = shaped_reward + self.lambda_novelty * float(
            getattr(self, "_last_novelty", 0.0)
        )

        return float(shaped_reward)

    # ------------------------------------------------------------------
    # Replay memory (P4 per-prototype buckets)
    # ------------------------------------------------------------------
    @property
    def memory(self) -> list:
        """Read-only flattened view across all prototype buckets.

        Kept so legacy callers (and a few tests) that still do
        ``len(agent.memory)`` keep working after P4's bucket split.
        """
        out: list = []
        for bucket in self.memory_buckets.values():
            out.extend(bucket)
        return out

    def _total_memory(self) -> int:
        return sum(len(b) for b in self.memory_buckets.values())

    def store_transition(self, state, action, reward, next_state, done):
        """Route the transition into the bucket keyed by the current ART
        prototype id. See P4 design doc §2.4."""
        pid = int(getattr(self, "_last_prototype_id", 0))
        bucket = self.memory_buckets.setdefault(
            pid, deque(maxlen=self.replay_per_bucket)
        )
        bucket.append((state, action, reward, next_state, done))
        log(
            f"Transition stored in bucket {pid} "
            f"(bucket size={len(bucket)}, total={self._total_memory()})"
        )

    def _sample_stratified_batch(self):
        """Stratified draw across non-empty prototype buckets.

        For a batch of size ``self.batch_size``:
          1. Allocate ``n_k`` proportional to bucket size, floor 1 per
             non-empty bucket.
          2. If proportional allocation leaves us short/over, top up or
             trim uniformly at random.
          3. Sample with replacement inside each bucket, then shuffle.
        """
        non_empty = {k: b for k, b in self.memory_buckets.items() if len(b) > 0}
        if not non_empty:
            return None

        total = sum(len(b) for b in non_empty.values())
        # Proportional allocation with a floor of 1 per bucket.
        alloc = {
            k: max(1, int(round(self.batch_size * len(b) / total)))
            for k, b in non_empty.items()
        }
        # Reconcile to exactly batch_size.
        diff = self.batch_size - sum(alloc.values())
        keys = list(non_empty.keys())
        i = 0
        while diff != 0 and keys:
            k = keys[i % len(keys)]
            if diff > 0:
                alloc[k] += 1
                diff -= 1
            elif alloc[k] > 1:
                alloc[k] -= 1
                diff += 1
            i += 1
            if i > 10_000:  # pathological safety break
                break

        batch = []
        for k, n in alloc.items():
            bucket = non_empty[k]
            idxs = np.random.randint(0, len(bucket), size=n)
            batch.extend(bucket[int(j)] for j in idxs)
        np.random.shuffle(batch)
        return batch[: self.batch_size]

    def train(self):
        if self._total_memory() < self.batch_size:
            log("Not enough samples in memory to start training.")
            return

        batch = self._sample_stratified_batch()
        if batch is None or len(batch) < self.batch_size:
            log("Stratified sampler returned insufficient samples; skipping.")
            return

        states, actions, rewards, next_states, dones = zip(*batch)

        try:
            # Convert to tensors with proper shapes
            states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(
                self.device
            )

            # Ensure states are properly shaped [batch_size, 1, feature_dim]
            if len(states.shape) == 2:
                states = states.unsqueeze(1)
            if len(next_states.shape) == 2:
                next_states = next_states.unsqueeze(1)

            # Reshape other tensors
            actions = (
                torch.tensor(actions, dtype=torch.int64)
                .view(self.batch_size, -1)
                .to(self.device)
            )
            rewards = (
                torch.tensor(rewards, dtype=torch.float32)
                .view(self.batch_size, -1)
                .to(self.device)
            )
            dones = (
                torch.tensor(dones, dtype=torch.float32)
                .view(self.batch_size, -1)
                .to(self.device)
            )

            # Log shapes for debugging
            log(
                f"Training shapes - States: {states.shape}, Actions: {actions.shape}, "
                f"Next States: {next_states.shape}, Rewards: {rewards.shape}, Dones: {dones.shape}"
            )

            # Get current Q-values and reshape if needed
            q_values = self.model(states).view(
                self.batch_size, -1
            )  # [batch_size, num_actions]
            state_action_values = q_values.gather(1, actions)

            # Double DQN update with proper shapes
            with torch.no_grad():
                next_q_values = self.model(next_states).view(self.batch_size, -1)
                next_actions = next_q_values.argmax(1, keepdim=True)
                next_state_values = (
                    self.target_model(next_states)
                    .view(self.batch_size, -1)
                    .gather(1, next_actions)
                )
                target_values = rewards + self.gamma * next_state_values * (1 - dones)

            # Calculate loss and update
            loss = nn.SmoothL1Loss()(state_action_values, target_values)

            if not torch.isnan(loss) and not torch.isinf(loss):
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_val
                )
                self.optimizer.step()

                # Learning rate decay
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = max(
                        param_group["lr"] * self.learning_rate_decay, self.min_lr
                    )

                # Target network update
                if self.steps % self.target_update_freq == 0:
                    self.target_model.load_state_dict(self.model.state_dict())

                # Record loss
                with open(self.loss_csv_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([self.steps, loss.item()])

        except Exception as e:
            log(f"Error during training: {str(e)}")
            log(
                f"Shapes - States: {states.shape if isinstance(states, torch.Tensor) else 'N/A'}, "
                f"Actions: {actions.shape if isinstance(actions, torch.Tensor) else 'N/A'}"
            )
            raise

    def update_state_representation(self, state_metrics):
        """Enhanced state representation with better feature integration"""
        # Ensure input is for a single node
        state_metrics = np.array(state_metrics)
        if len(state_metrics.shape) > 1:
            raise ValueError("Expected metrics for a single node")

        # Validate base metrics dimension
        if len(state_metrics) != self.base_dim:
            raise ValueError(
                f"Expected {self.base_dim} base metrics, got {len(state_metrics)}"
            )

        # Calculate allocation statistics (current distribution)
        total_tasks = sum(self.task_allocation.values()) + 1e-8
        allocation_stats = np.array(
            [
                self.task_allocation[i] / total_tasks
                for i in range(len(self.task_allocation))
            ]
        )

        # Calculate trend features (distribution changes)
        if len(self.allocation_history) > 1:
            prev_allocs = np.bincount(
                self.allocation_history[:-1], minlength=len(self.task_allocation)
            ) / len(self.allocation_history[:-1])
            curr_allocs = np.bincount(
                self.allocation_history[-self.allocation_window :],
                minlength=len(self.task_allocation),
            ) / len(self.allocation_history[-self.allocation_window :])
            trend_features = (
                curr_allocs[:-1] - prev_allocs[:-1]
            )  # Remove last element to match dimension
        else:
            trend_features = np.zeros(len(self.task_allocation) - 1)

        # Calculate temporal features
        step_feature = self.steps / 10000.0
        entropy = self.calculate_allocation_entropy()
        temporal_features = np.array([step_feature, entropy])

        # Combine all features
        enhanced_state = np.concatenate(
            [
                state_metrics,  # [base_dim]
                allocation_stats,  # [node_dim]
                trend_features,  # [node_dim-1]
                temporal_features,  # [2]
            ]
        )

        # Verify dimension
        assert len(enhanced_state) == self.enhanced_dim, (
            f"Enhanced state dimension mismatch: got {len(enhanced_state)}, expected {self.enhanced_dim}"
        )

        return enhanced_state

    def calculate_allocation_entropy(self):
        """Calculate entropy of recent allocations"""
        if len(self.allocation_history) == 0:
            return 1.0

        recent_allocations = self.allocation_history[-self.allocation_window :]
        counts = np.bincount(recent_allocations, minlength=len(self.task_allocation))
        probs = counts / len(recent_allocations)
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return entropy / np.log(len(self.task_allocation))
