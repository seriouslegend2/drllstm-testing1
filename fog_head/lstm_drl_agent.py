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

class DQNLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(DQNLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)  # outputs 
        self.output_dim = output_dim

    def forward(self, x):
        
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add sequence dimension
        elif len(x.shape) == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # Add batch and sequence dimensions
            
        # Validate input shape
        assert x.dim() == 3, f"Expected 3D input (batch, seq, features), got shape {x.shape}"
        
        lstm_out, _ = self.lstm(x)
        q_values = self.fc(lstm_out[:, -1, :])  # Use last timestep
        return q_values  # Return raw Q-values, no softmax

class DRLAgent:
    def __init__(self, hidden_dim=64, lr=0.0001, gamma=0.99):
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
        self.q_values_csv_path = "q_values.csv"  # Path to save Q-values
        self.task_allocation_csv_path = "task_allocation.csv"  # Path to save task allocation
        self.loss_csv_path = "losses.csv"  # Path to save loss values
        self.rewards_csv_path = "rewards.csv"  # Path to save rewards
        self.total_rewards = 0  # Track cumulative rewards
        self.average_rewards = []  # Store average rewards for each step
        self.epsilon = 0.9  # Starting epsilon value
        self.epsilon_min = 0.1  # Minimum epsilon value
        self.epsilon_decay = 0.995  # Decay rate

        # Add running normalization statistics
        self.running_mean = np.zeros(3)  # Placeholder, will be updated during initialization
        self.running_var = np.ones(3)  # Placeholder, will be updated during initialization
        self.count = 0
        self.decay = 0.99  # Decay factor for running statistics

        # Add selection counters
        self.random_selections = 0
        self.qvalue_selections = 0

    def initialize_model(self, state_space, fog_nodes):
        """Initialize model with correct dimensions from actual data"""
        if self.initialized:
            return
            
        # Get input dimension from state space shape
        input_dim = np.array(state_space).shape[1]  # Should be 3 (delay, reliability, workload)
        # Get output dimension from number of fog nodes
        output_dim = len(fog_nodes)
        
        #log(f"Initializing model with input_dim={input_dim}, hidden_dim={self.hidden_dim}, output_dim={output_dim}")
        
        # Initialize device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize models with correct dimensions
        self.model = DQNLSTM(input_dim, self.hidden_dim, output_dim).to(self.device)
        self.target_model = DQNLSTM(input_dim, self.hidden_dim, output_dim).to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        # Initialize running statistics with correct dimension
        self.running_mean = np.zeros(input_dim)
        self.running_var = np.ones(input_dim)
        
        # Initialize tracking dictionaries with correct dimensions
        self.task_allocation = {i: 0 for i in range(output_dim)}
        self.node_history = {i: [] for i in range(output_dim)}
        
        # Initialize CSV files with correct dimensions
        self._initialize_csv_files(output_dim)
        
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
        """Update running mean and variance using Welford's online algorithm"""
        batch = np.array(state_space)
        batch_mean = np.mean(batch, axis=0)
        batch_var = np.var(batch, axis=0)
        batch_count = batch.shape[0]

        delta = batch_mean - self.running_mean
        self.count += batch_count
        self.running_mean += delta * batch_count / self.count
        
        # Update running variance
        m_a = self.running_var * (self.count - batch_count)
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / self.count
        self.running_var = M2 / self.count

    def normalize_state(self, state):
        """Normalize state using running statistics"""
        return (state - self.running_mean) / (np.sqrt(self.running_var) + 1e-8)

    def schedule_task(self, state_space, fog_nodes, task):
        #log(f"Raw State Space: {state_space}")

        # Initialize model if not already done
        if not self.initialized:
            self.initialize_model(state_space, fog_nodes)
            
        # Validate dimensions
        if np.array(state_space).shape[1] != self.model.lstm.input_size:
            raise ValueError(f"State space dimension {np.array(state_space).shape[1]} does not match model input dimension {self.model.lstm.input_size}")
        if len(fog_nodes) != self.model.fc.out_features:
            raise ValueError(f"Number of fog nodes {len(fog_nodes)} does not match model output dimension {self.model.fc.out_features}")

        # Store raw metrics before normalization
        raw_state_space = np.array(state_space, dtype=np.float32)
        if np.any(np.isnan(raw_state_space)) or np.any(np.isinf(raw_state_space)):
            log("State space contains NaN or Inf values. Skipping task scheduling.")
            return None

        # Update normalization statistics
        self.update_normalization_stats(raw_state_space)
        
        # Normalize using running statistics
        normalized_state_space = self.normalize_state(raw_state_space)
        #log(f"Normalized State Space (Running Stats): {normalized_state_space}")

        # Use normalized state for action selection
        state_tensor = torch.tensor(normalized_state_space, dtype=torch.float32, device=self.device)
        if len(state_tensor.shape) == 1:
            state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension

        with torch.no_grad():
            q_values = self.model(state_tensor)
            q_values = q_values.squeeze(0).cpu().numpy()  # Raw Q-values, no softmax

        # Save Q-values to CSV
        with open(self.q_values_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(q_values)

        #log(f"Q-Values: {q_values}")

        # Epsilon-greedy policy with counters
        if np.random.rand() < self.epsilon:
            selected_node_index = np.random.randint(len(fog_nodes))
            self.random_selections += 1
            log(f"Randomly selected node index: {selected_node_index} (Total random selections: {self.random_selections})")
        else:
            selected_node_index = int(np.argmax(q_values))
            self.qvalue_selections += 1
            log(f"Selected node index based on Q-values: {selected_node_index} (Total Q-value selections: {self.qvalue_selections})")
            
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
        
        # Normalize next state using same running statistics
        next_state_normalized = self.normalize_state(next_state_raw)
        log(f"Next State Normalized with Running Stats: {next_state_normalized}")

        # Determine if task episode is complete
        done = self._is_task_complete(task, fog_nodes[selected_node_index])
        
        # Store transition with proper done flag
        self.store_transition(
            normalized_state_space, 
            selected_node_index, 
            reward, 
            next_state_normalized,
            done
        )

        # Train
        self.train()
        
        # Increment step counter after training
        self.steps += 1
        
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

    def calculate_reward(self, total_delay, reliability, workload, node_id):
        """
        Calculate the reward for a task allocation considering the current state and historical states of the node.
        """
        # Historical data for the node
        history = self.node_history[node_id]

        # Calculate historical averages if history exists
        if history:
            avg_delay = sum(state[0] for state in history) / len(history)
            avg_reliability = sum(state[1] for state in history) / len(history)
            avg_workload = sum(state[2] for state in history) / len(history)
        else:
            avg_delay = avg_reliability = avg_workload = 0  # Default values if no history

        # Calculate penalties and rewards
        delay_penalty = -total_delay * 0.1
        reliability_reward = reliability * 50
        workload_penalty = -workload * 0.1

        # Historical adjustment factors
        historical_delay_penalty = -abs(total_delay - avg_delay) * 0.05
        historical_reliability_reward = -abs(reliability - avg_reliability) * 25
        historical_workload_penalty = -abs(workload - avg_workload) * 0.05

        # Combine all components into the reward
        reward = (
            delay_penalty
            + reliability_reward
            + workload_penalty
            + historical_delay_penalty
            + historical_reliability_reward
            + historical_workload_penalty
        )

        # Log reward details
        log(
            f"Reward: {reward} (Delay Penalty: {delay_penalty}, Reliability Reward: {reliability_reward}, "
            f"Workload Penalty: {workload_penalty}, Historical Delay Penalty: {historical_delay_penalty}, "
            f"Historical Reliability Reward: {historical_reliability_reward}, Historical Workload Penalty: {historical_workload_penalty})"
        )

        # Update node history
        self.node_history[node_id].append((total_delay, reliability, workload))
        if len(self.node_history[node_id]) > 100:  # Limit history size to 100 entries
            self.node_history[node_id].pop(0)

        return reward

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay memory (now using deque)"""
        self.memory.append((state, action, reward, next_state, done))
        log(f"Transition stored. Memory size: {len(self.memory)}")

    def train(self):
        if len(self.memory) < self.batch_size:
            log("Not enough samples in memory to start training.")
            return

        # Sample a batch of transitions
        batch_indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in batch_indices]

        states, actions, rewards, next_states, dones = zip(*batch)

        # Convert to tensors and move to device
        states = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        if len(states.shape) == 2:
            states = states.unsqueeze(1)
            
        # Add shape assertions
        assert states.dim() == 3, f"States should be 3D, got shape {states.shape}"
        assert len(actions) == self.batch_size, f"Actions batch size mismatch: {len(actions)}"

        actions = torch.tensor(actions, dtype=torch.int64).unsqueeze(1).to(self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32).to(self.device)
        if len(next_states.shape) == 2:
            next_states = next_states.unsqueeze(1)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(self.device)

        # Debugging logs for input tensors
        log(f"States: {states.shape}, Actions: {actions.shape}, Rewards: {rewards.shape}")
        log(f"Next States: {next_states.shape}, Dones: {dones.shape}")

        # Get Q-values for all actions [batch_size, num_actions]
        q_values = self.model(states)
        # Gather Q-values for taken actions using action indices
        state_action_values = q_values.gather(1, actions)  # Shape: [batch_size, 1]

        # Debugging logs for Q-values
        #log(f"State-Action Q-Values: {state_action_values}")

        # Compute target Q-values with proper detachment
        with torch.no_grad():  # Ensure no gradients flow through target network
            next_q_values = self.target_model(next_states)  # Shape: [batch_size, num_actions]
            next_q_values = next_q_values.detach()  # Explicitly detach
            max_next_q_values = next_q_values.max(1)[0].unsqueeze(1)
            target_values = rewards + self.gamma * max_next_q_values * (1 - dones)
            target_values = target_values.detach()  # Ensure targets are detached

        # Current Q-values (no detachment needed)
        current_q_values = self.model(states)
        state_action_values = current_q_values.gather(1, actions)

        # Compute loss using detached targets
        loss = nn.MSELoss()(state_action_values, target_values)

        # Save loss to CSV
        with open(self.loss_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([self.steps, loss.item()])

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        # Debugging logs for gradients
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                log(f"Gradient for {name}: {param.grad.norm()}")

        self.optimizer.step()

        # Check if next step will be an update step
        # This ensures first update at step 100 rather than step 0
        if (self.steps + 1) % self.update_target_steps == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            #log(f"Target network updated at step {self.steps + 1}")


