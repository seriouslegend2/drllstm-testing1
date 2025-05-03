import matplotlib.pyplot as plt
import pandas as pd
import os
from datetime import datetime
import seaborn as sns
import numpy as np
from scipy.ndimage import gaussian_filter1d
from utils.logger import log  # Import log function

def plot_training_metrics():
    """Plot and save training metrics from CSV files"""
    def load_csv(file_path, required_columns):
        if not os.path.exists(file_path):
            print(f"Error: {file_path} not found.")
            return None
        data = pd.read_csv(file_path)
        if required_columns:
            for column in required_columns:
                if column not in data.columns:
                    print(f"Error: Missing required column '{column}' in {file_path}.")
                    return None
        if data.empty:
            print(f"Error: {file_path} is empty.")
            return None
        return data

    # Load all necessary CSVs
    rewards_data = load_csv("rewards.csv", ["Step", "Reward"])
    task_allocation_data = load_csv("task_allocation.csv", [])
    loss_data = load_csv("losses.csv", ["Task_ID", "Loss"])
    q_values_data = load_csv("q_values.csv", [])

    if rewards_data is None or task_allocation_data is None or q_values_data is None:
        print("One or more required files are missing, empty, or invalid. Exiting.")
        return

    # === Process Q-values directly ===
    q_values_matrix = q_values_data.to_numpy()
    num_nodes = q_values_matrix.shape[1]

    # Create figure with 2x3 subplots
    fig, axs = plt.subplots(2, 3, figsize=(20, 12))

    # === Q-values Heatmap ===
    if q_values_matrix.size > 0:
        sns.heatmap(
            q_values_matrix.T,  # Transpose for better visualization (nodes on Y, steps on X)
            ax=axs[0, 0],
            cmap='coolwarm',
            center=0,
            cbar_kws={'label': 'Q-Value'}
        )
        axs[0, 0].set_title('Q-Values Heatmap Over Time')
        axs[0, 0].set_xlabel('Time Step')
        axs[0, 0].set_ylabel('Node')
    else:
        axs[0, 0].text(0.5, 0.5, 'No Q-values data available',
                      ha='center', va='center')

    # === Q-values Line Plot ===
    for i in range(num_nodes):
        axs[0, 1].plot(q_values_matrix[:, i], label=f'Node {i}', alpha=0.7)
    axs[0, 1].set_title('Q-Values Evolution')
    axs[0, 1].set_xlabel('Time Step')
    axs[0, 1].set_ylabel('Q-Value')
    axs[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    axs[0, 1].grid(True)

    # === Rewards Plot ===
    axs[0, 2].plot(rewards_data['Step'], rewards_data['Reward'], 
                   alpha=0.3, color='blue', label='Raw')
    
    smoothed_rewards = gaussian_filter1d(rewards_data['Reward'], sigma=5)
    axs[0, 2].plot(rewards_data['Step'], smoothed_rewards, 
                   color='red', linewidth=2, label='Smoothed')
    
    window = 100
    rolling_mean = rewards_data['Reward'].rolling(window=window).mean()
    axs[0, 2].plot(rewards_data['Step'], rolling_mean, 
                   color='green', linewidth=2, label=f'{window}-step Average')
    
    axs[0, 2].set_title('Rewards over Time')
    axs[0, 2].set_xlabel('Step')
    axs[0, 2].set_ylabel('Reward')
    axs[0, 2].legend()
    axs[0, 2].grid(True)

    # === Loss Plot ===
    if loss_data is not None:
        axs[1, 0].plot(loss_data['Task_ID'], loss_data['Loss'])
        axs[1, 0].set_title('Loss over Tasks')
        axs[1, 0].set_xlabel('Task ID')
        axs[1, 0].set_ylabel('Loss')
        axs[1, 0].grid(True)
    else:
        axs[1, 0].text(0.5, 0.5, 'Loss data not available',
                      horizontalalignment='center', verticalalignment='center')

    # === Final Task Distribution ===
    if len(task_allocation_data) > 0:
        final_allocation = task_allocation_data.iloc[-1]
        bars = axs[1, 1].bar(range(len(final_allocation)), final_allocation)
        axs[1, 1].set_title('Final Task Distribution')
        axs[1, 1].set_xlabel('Node ID')
        axs[1, 1].set_ylabel('Number of Tasks')
        
        for bar in bars:
            height = bar.get_height()
            axs[1, 1].text(bar.get_x() + bar.get_width()/2., height,
                          f'{int(height)}', ha='center', va='bottom')
        axs[1, 1].grid(True, axis='y')

    # === Task Distribution Evolution ===
    sns.heatmap(
        task_allocation_data.T,  # Transpose for better visualization
        ax=axs[1, 2],
        cmap='YlOrRd',
        cbar_kws={'label': 'Number of Tasks'}
    )
    axs[1, 2].set_title('Task Distribution Evolution')
    axs[1, 2].set_xlabel('Time Step')
    axs[1, 2].set_ylabel('Node ID')

    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f'training_metrics_{timestamp}.png'
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Plot saved as: {save_path}")
    plt.close()

if __name__ == "__main__":
    plot_training_metrics()
