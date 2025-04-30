import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import csv  # Import CSV module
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
        self.fc = nn.Linear(hidden_dim, output_dim)  # outputs num_actions Q-values
        self.output_dim = output_dim

    def forward(self, x):
        # Ensure input shape is [batch_size, sequence_length, input_dim]
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # Add sequence dimension if missing
            
        lstm_out, (hidden, _) = self.lstm(x)
        # Use the final hidden state to generate Q-values for all actions
        q_values = self.fc(hidden[-1])  # Shape: [batch_size, output_dim]
        return q_values  # Returns [batch_size, num_actions]

class DRLAgent:
    def __init__(self, input_dim=3, hidden_dim=64, output_dim=10, lr=0.0001, gamma=0.99):
        # Reduced learning rate to prevent overshooting
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Use CUDA if available
        log(f"Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")  # Log device being used
        self.model = DQNLSTM(input_dim, hidden_dim, output_dim).to(self.device)  # Move model to device
        self.target_model = DQNLSTM(input_dim, hidden_dim, output_dim).to(self.device)  # Move target model to device
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.gamma = gamma
        self.memory = []  # Experience replay buffer
        self.batch_size = 64  # Increased batch size for better gradient estimation
        self.update_target_steps = 100  # Update target network every 100 steps
        self.steps = 0
        self.early_stopping_patience = 10  # Stop training if no improvement for 10 steps
        self.best_loss = float('inf')
        self.no_improvement_steps = 0
        self.task_allocation = {i: 0 for i in range(output_dim)}  # Track task allocation per fog node
        self.q_values_csv_path = "q_values.csv"  # Path to save Q-values
        self.task_allocation_csv_path = "task_allocation.csv"  # Path to save task allocation
        self.loss_csv_path = "losses.csv"  # Path to save loss values
        self.node_history = {i: [] for i in range(output_dim)}  # Track historical states for each node
        self.rewards_csv_path = "rewards.csv"  # Path to save rewards
        self.total_rewards = 0  # Track cumulative rewards
        self.average_rewards = []  # Store average rewards for each step

        # Initialize CSV file with headers
        with open(self.q_values_csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([f"Node_{i}" for i in range(output_dim)])  # Header row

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

    def schedule_task(self, state_space, fog_nodes, task, epsilon=0.9):
        log(f"State Space: {state_space}")

        # Normalize state space for stable training
        state_space = np.array(state_space, dtype=np.float32)
        if np.any(np.isnan(state_space)) or np.any(np.isinf(state_space)):
            log("State space contains NaN or Inf values. Skipping task scheduling.")
            return None

        state_space = (state_space - state_space.mean(axis=0)) / (state_space.std(axis=0) + 1e-8)

        # Debugging logs for normalized state space
        log(f"Normalized State Space: {state_space}")

        # Reshape state space for LSTM
        state_tensor = torch.tensor(state_space, dtype=torch.float32).to(self.device)
        if len(state_tensor.shape) == 2:
            state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension if needed

        with torch.no_grad():
            q_values = self.model(state_tensor)  # Shape: [1, num_actions]
            q_values = q_values.squeeze(0).cpu().numpy()  # Shape: [num_actions]

        # Save Q-values to CSV
        with open(self.q_values_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(q_values)

        log(f"Q-Values: {q_values}")

        # Epsilon-greedy policy
        if np.random.rand() < epsilon:
            selected_node_index = np.random.randint(len(fog_nodes))
        else:
            selected_node_index = np.argmax(q_values)

        # Update task allocation
        self.task_allocation[selected_node_index] += 1
        log(f"Task Allocation: {self.task_allocation}")

        # Save task allocation to CSV
        with open(self.task_allocation_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([self.task_allocation[i] for i in range(len(fog_nodes))])

        total_delay, reliability, workload = state_space[selected_node_index]
        reward = self.calculate_reward(total_delay, reliability, workload, selected_node_index)
        log(f"Selected Node: {selected_node_index}, Reward: {reward}")

        # Update total rewards and calculate average reward
        self.total_rewards += reward
        average_reward = self.total_rewards / (self.steps + 1)
        self.average_rewards.append(average_reward)

        # Save reward and average reward to CSV
        with open(self.rewards_csv_path, mode="a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([self.steps, average_reward])

        next_state = self.recalculate_state_space(fog_nodes, task)
        done = False

        state_np = np.array(state_space, dtype=np.float32)
        next_state_np = np.array(next_state, dtype=np.float32)

        self.store_transition(state_np, selected_node_index, reward, next_state_np, done)

        # Train
        self.train()

        return fog_nodes[selected_node_index]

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
        self.memory.append((state, action, reward, next_state, done))
        log(f"Transition stored. Memory size: {len(self.memory)}")
        if len(self.memory) > 100000:
            self.memory.pop(0)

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
        log(f"State-Action Q-Values: {state_action_values}")

        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_model(next_states)  # Shape: [batch_size, num_actions]
            max_next_q_values = next_q_values.max(1)[0].unsqueeze(1)  # Shape: [batch_size, 1]
            target_values = rewards + self.gamma * max_next_q_values * (1 - dones)  # (batch, 1)

        # Debugging logs for target values
        log(f"Target Q-Values: {target_values}")

        # Compute loss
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

        # Update target model periodically
        self.steps += 1
        if self.steps % self.update_target_steps == 0:
            self.target_model.load_state_dict(self.model.state_dict())
            log(f"Target model updated at step {self.steps}")

        log(f"Training step {self.steps}, Loss: {loss.item()}")

        # Disable or adjust early stopping
        # if self.no_improvement_steps >= self.early_stopping_patience:
        #     log("Early stopping triggered. No improvement in loss.")
        #     return

        # Optionally, increase patience
        self.early_stopping_patience = 500  # Allow more steps before stopping
