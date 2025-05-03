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

# Define constants
SPEED_OF_LIGHT = 3e8  # Speed of light in meters per second

class DQN(nn.Module):
    """Simpler feedforward architecture replacing LSTM"""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(DQN, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return self.network(x)

class DRLAgent:
    def __init__(self, hidden_dim=128, lr=0.0001, gamma=0.99):
        # Initialize device first
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"Using device: {self.device}")
        
        # Store initialization parameters until we know dimensions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.initialized = False
        
        # Initialize other non-model parameters
        self.memory = deque(maxlen=100000)
        self.batch_size = 64
        self.update_target_steps = 100
        self.steps = 0
        self.early_stopping_patience = 10  # Stop training if no improvement for 10 steps
        self.best_loss = float('inf')
        self.no_improvement_steps = 0
        self.overload_weight = 3.0  # or whatever penalty strength you want
        self.delay_weight = 0.3
        self.q_values_csv_path = "q_values.csv"  # Path to save Q-values
        self.task_allocation_csv_path = "task_allocation.csv"  # Path to save task allocation
        self.loss_csv_path = "losses.csv"  # Path to save loss values
        self.rewards_csv_path = "rewards.csv"  # Path to save rewards
        self.total_rewards = 0  # Track cumulative rewards
        self.average_rewards = []  # Store average rewards for each step
        self.epsilon = 1.0  # Start with full exploration
        self.epsilon_min = 0.05  # Lower minimum
        self.epsilon_decay = 0.995  # Faster decay
        self.entropy_target = 0.7  # Higher entropy target

        # Add running normalization statistics
        self.running_mean = np.zeros(3)  # Placeholder, will be updated during initialization
        self.running_var = np.ones(3)  # Placeholder, will be updated during initialization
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

        # Strengthen reward components
        self.delay_weight = 0.2  # Reduced from 0.3
        self.reliability_weight = 0.2  # Reduced from 0.3
        self.workload_weight = 0.2  # Unchanged
        self.diversity_weight = 0.4  # Increased weight for diversity
        self.entropy_bonus_weight = 0.2  # New entropy bonus
        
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
        self.target_update_freq = 10  # More frequent target updates
        self.learning_rate_decay = 0.9999  # Learning rate decay
        self.min_lr = 1e-5  # Minimum learning rate
        self.min_exploration_steps = 1000  # Minimum exploration period
        self.temperature = 1.0  # For softmax exploration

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
            self.base_dim +  # Original metrics
            allocation_dim +  # Allocation statistics
            trend_dim +  # Trend features
            temporal_dim  # Time and entropy features
        )
        
        log(f"Initializing model with dimensions - Base: {self.base_dim}, "
            f"Enhanced: {self.enhanced_dim}, Output: {len(fog_nodes)}")
        
        # Initialize models with enhanced dimensions
        try:
            self.model = DQN(self.enhanced_dim, self.hidden_dim, len(fog_nodes)).to(self.device)
            self.target_model = DQN(self.enhanced_dim, self.hidden_dim, len(fog_nodes)).to(self.device)
            self.target_model.load_state_dict(self.model.state_dict())
            
            # Initialize optimizer
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
            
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
            raise ValueError(f"Enhanced state dimension {batch.shape[1]} does not match "
                           f"running statistics dimension {self.enhanced_dim}")
        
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
        #log(f"Raw State Space: {state_space}")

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
        normalized_states = (enhanced_states - self.running_mean) / (np.sqrt(self.running_var) + 1e-8)
        
        # Prepare state tensor
        state_tensor = torch.tensor(normalized_states, dtype=torch.float32, device=self.device)
        if len(state_tensor.shape) == 1:
            state_tensor = state_tensor.unsqueeze(0)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.model(state_tensor)
            q_values = q_values.squeeze().cpu().numpy()  # Ensure 1D array
            
            # Handle single-value case
            if not isinstance(q_values, np.ndarray):
                q_values = np.array([q_values])
            elif len(q_values.shape) > 1:
                q_values = q_values.flatten()

        # Save Q-values to CSV
        with open(self.q_values_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(q_values)

        #log(f"Q-Values: {q_values}")

        # Epsilon-greedy selection
        if np.random.rand() < self.epsilon:
            # Pure random selection
            selected_node_index = np.random.randint(len(fog_nodes))
            self.random_selections += 1
            log(f"Pure random selection - Node index: {selected_node_index} (Total random: {self.random_selections})")
        else:
            # Select based on highest Q-value
            selected_node_index = int(np.argmax(q_values))
            self.qvalue_selections += 1
            log(f"Q-value based selection - Node index: {selected_node_index} (Total Q-value: {self.qvalue_selections})")
            
        # Add total selection logging
        log(f"Selection stats - Random: {self.random_selections}, Q-value based: {self.qvalue_selections}, Total: {self.random_selections + self.qvalue_selections}")
        
        # Decay epsilon after selection
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
        log(f"Epsilon decayed to: {self.epsilon}")

        # Validate selected index
        if selected_node_index < 0 or selected_node_index >= len(fog_nodes):
            log(f"Invalid node index {selected_node_index}, defaulting to node 0")
            selected_node_index = 0

        # Ensure integer type for dictionary key
        selected_node_index = int(selected_node_index)  # Convert numpy.int64 to Python int
        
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
        reward = self.calculate_reward(total_delay, reliability, workload, selected_node_index)
        log(f"Selected Node: {selected_node_index}, Raw Metrics - Delay: {total_delay}, Reliability: {reliability}, Workload: {workload}")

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
            next_enhanced_state = self.update_state_representation(next_state_raw[node_idx])
            next_enhanced_states.append(next_enhanced_state)
        next_enhanced_states = np.array(next_enhanced_states)
        next_normalized_states = (next_enhanced_states - self.running_mean) / (np.sqrt(self.running_var) + 1e-8)
        
        # Use the selected node's enhanced states for transition
        self.store_transition(
            enhanced_states[selected_node_index],
            selected_node_index,
            reward,
            next_enhanced_states[selected_node_index],
            self._is_task_complete(task, fog_nodes[selected_node_index])
        )

        # Train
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
                self.epsilon + 0.01 * entropy_error,
                self.epsilon_min,
                0.9
            )
        
        return fog_nodes[selected_node_index]

    def _is_task_complete(self, task, selected_node):
        """Determine if task episode is complete"""
        # Task is done if:
        # 1. Task processing time exceeds deadline
        processing_time = calculate_total_delay(task, selected_node)
        if hasattr(task, 'deadline') and processing_time > task.deadline:
            log(f"Task {task.task_id} exceeded deadline: {processing_time} > {task.deadline}")
            return True
            
        # 2. Node reliability falls below threshold
        reliability = calculate_total_reliability(task, selected_node)
        if reliability < 0.5:  # Configurable threshold
            log(f"Node reliability too low: {reliability}")
            return True
            
        # 3. Node workload exceeds capacity
        workload = calculate_workload(task, selected_node)
        if hasattr(selected_node, 'capacity') and workload > selected_node.capacity:
            log(f"Node workload exceeds capacity: {workload} > {selected_node.capacity}")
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
            log(f"Fog Node {node.node_id} -> Total Delay: {total_delay}, Reliability: {reliability}, Workload: {workload}")
        return updated_state_space

    def scale_reward(self, reward):
        """Improved reward scaling with outlier handling"""
        # Update running statistics with slower EMA
        self.reward_mean = (1 - self.reward_ema_alpha) * self.reward_mean + self.reward_ema_alpha * reward
        reward_delta = reward - self.reward_mean
        self.reward_std = (1 - self.reward_ema_alpha) * self.reward_std + self.reward_ema_alpha * abs(reward_delta)
        
        # Normalize with clipping
        scaled_reward = np.clip(reward_delta / (self.reward_std + 1e-8), -self.clip_value, self.clip_value)
        
        # Apply non-linear scaling to preserve small differences
        scaled_reward = np.sign(scaled_reward) * np.log(1 + abs(scaled_reward))
        
        return float(scaled_reward)

    def calculate_reward(self, total_delay, reliability, workload, node_id):
        # Normalize base metrics
        norm_delay = 2.0 / (1.0 + np.exp(total_delay / 50.0)) - 1.0
        norm_workload = 2.0 / (1.0 + np.exp(workload / 30.0)) - 1.0
        norm_reliability = 2.0 * reliability - 1.0

        # Task allocations
        total_tasks = sum(self.task_allocation.values()) + 1e-8
        allocations = np.array([self.task_allocation[i] for i in range(len(self.task_allocation))])
        allocation_probs = allocations / total_tasks

        # Entropy
        entropy = -np.sum(allocation_probs * np.log(allocation_probs + 1e-10))
        max_entropy = np.log(len(self.task_allocation))
        entropy_score = entropy / max_entropy
        entropy_bonus = self.entropy_bonus_weight * (entropy_score - 0.5)

        # Diversity penalty
        node_freq = self.task_allocation[node_id] / total_tasks
        target_freq = 1.0 / len(self.task_allocation)
        freq_diff = node_freq - target_freq
        diversity_penalty = -self.diversity_weight * (np.exp(2.0 * freq_diff) - 1.0)

        # Overload penalty (with cap)
        max_tasks_per_node = 800
        node_task_count = self.task_allocation[node_id]
        overload_ratio = node_task_count / max_tasks_per_node
        overload_ratio = min(overload_ratio, 1.5)  # cap the ratio at 1.5
        overload_penalty = -self.overload_weight * (overload_ratio ** 2)

        # Combine components
        performance_score = (
            self.delay_weight * norm_delay +
            self.reliability_weight * norm_reliability +
            self.workload_weight * norm_workload
        )

        balance_score = diversity_penalty + entropy_bonus + overload_penalty

        # Dynamic weighting
        exploration_phase = min(self.steps / self.min_exploration_steps, 1.0)
        final_reward = (1.0 - exploration_phase) * balance_score + exploration_phase * performance_score

        # Scale reward
        shaped_reward = np.tanh(final_reward)

        return float(shaped_reward)



    def select_action(self, q_values):
        """Action selection with proper epsilon-greedy implementation"""
        # Ensure q_values is 1-dimensional
        q_values = np.array(q_values).flatten()
        num_actions = len(q_values)
        
        # For exploration (random selection)
        if self.steps < self.min_exploration_steps or np.random.rand() < self.epsilon:
            return int(np.random.randint(num_actions))  # Truly random selection
        
        # For exploitation (using Q-values)
        return int(np.argmax(q_values))

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay memory (now using deque)"""
        self.memory.append((state, action, reward, next_state, done))
        log(f"Transition stored. Memory size: {len(self.memory)}")

    def train(self):
        if len(self.memory) < self.batch_size:
            log("Not enough samples in memory to start training.")
            return

        # Sample batch
        batch_indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in batch_indices]
        states, actions, rewards, next_states, dones = zip(*batch)

        try:
            # Convert to tensors with proper shapes
            states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
            next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
            
            # Ensure states are properly shaped [batch_size, 1, feature_dim]
            if len(states.shape) == 2:
                states = states.unsqueeze(1)
            if len(next_states.shape) == 2:
                next_states = next_states.unsqueeze(1)
                
            # Reshape other tensors
            actions = torch.tensor(actions, dtype=torch.int64).view(self.batch_size, -1).to(self.device)
            rewards = torch.tensor(rewards, dtype=torch.float32).view(self.batch_size, -1).to(self.device)
            dones = torch.tensor(dones, dtype=torch.float32).view(self.batch_size, -1).to(self.device)

            # Log shapes for debugging
            log(f"Training shapes - States: {states.shape}, Actions: {actions.shape}, "
                f"Next States: {next_states.shape}, Rewards: {rewards.shape}, Dones: {dones.shape}")
            
            # Get current Q-values and reshape if needed
            q_values = self.model(states).view(self.batch_size, -1)  # [batch_size, num_actions]
            state_action_values = q_values.gather(1, actions)
            
            # Double DQN update with proper shapes
            with torch.no_grad():
                next_q_values = self.model(next_states).view(self.batch_size, -1)
                next_actions = next_q_values.argmax(1, keepdim=True)
                next_state_values = self.target_model(next_states).view(self.batch_size, -1).gather(1, next_actions)
                target_values = rewards + self.gamma * next_state_values * (1 - dones)

            # Calculate loss and update
            loss = nn.SmoothL1Loss()(state_action_values, target_values)
            
            if not torch.isnan(loss) and not torch.isinf(loss):
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_val)
                self.optimizer.step()
                
                # Learning rate decay
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = max(param_group['lr'] * self.learning_rate_decay, self.min_lr)
                
                # Target network update
                if self.steps % self.target_update_freq == 0:
                    self.target_model.load_state_dict(self.model.state_dict())

                # Record loss
                with open(self.loss_csv_path, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([self.steps, loss.item()])
                    
        except Exception as e:
            log(f"Error during training: {str(e)}")
            log(f"Shapes - States: {states.shape if isinstance(states, torch.Tensor) else 'N/A'}, "
                f"Actions: {actions.shape if isinstance(actions, torch.Tensor) else 'N/A'}")
            raise

    def update_state_representation(self, state_metrics):
        """Enhanced state representation with better feature integration"""
        # Ensure input is for a single node
        state_metrics = np.array(state_metrics)
        if len(state_metrics.shape) > 1:
            raise ValueError("Expected metrics for a single node")
            
        # Validate base metrics dimension
        if len(state_metrics) != self.base_dim:
            raise ValueError(f"Expected {self.base_dim} base metrics, got {len(state_metrics)}")
        
        # Calculate allocation statistics (current distribution)
        total_tasks = sum(self.task_allocation.values()) + 1e-8
        allocation_stats = np.array([
            self.task_allocation[i] / total_tasks
            for i in range(len(self.task_allocation))
        ])
        
        # Calculate trend features (distribution changes)
        if len(self.allocation_history) > 1:
            prev_allocs = np.bincount(
                self.allocation_history[:-1], 
                minlength=len(self.task_allocation)
            ) / len(self.allocation_history[:-1])
            curr_allocs = np.bincount(
                self.allocation_history[-self.allocation_window:],
                minlength=len(self.task_allocation)
            ) / len(self.allocation_history[-self.allocation_window:])
            trend_features = curr_allocs[:-1] - prev_allocs[:-1]  # Remove last element to match dimension
        else:
            trend_features = np.zeros(len(self.task_allocation) - 1)
        
        # Calculate temporal features
        step_feature = self.steps / 10000.0
        entropy = self.calculate_allocation_entropy()
        temporal_features = np.array([step_feature, entropy])
        
        # Combine all features
        enhanced_state = np.concatenate([
            state_metrics,      # [base_dim]
            allocation_stats,   # [node_dim]
            trend_features,     # [node_dim-1]
            temporal_features   # [2]
        ])
        
        # Verify dimension
        assert len(enhanced_state) == self.enhanced_dim, \
            f"Enhanced state dimension mismatch: got {len(enhanced_state)}, expected {self.enhanced_dim}"
        
        return enhanced_state

    def calculate_allocation_entropy(self):
        """Calculate entropy of recent allocations"""
        if len(self.allocation_history) == 0:
            return 1.0
            
        recent_allocations = self.allocation_history[-self.allocation_window:]
        counts = np.bincount(recent_allocations, minlength=len(self.task_allocation))
        probs = counts / len(recent_allocations)
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return entropy / np.log(len(self.task_allocation))


