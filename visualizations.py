import matplotlib.pyplot as plt
import pandas as pd
import os
from datetime import datetime
import seaborn as sns
import numpy as np

def parse_array_string(s):
    """Parse string representation of numpy array into actual array"""
    try:
        s = s.strip('[]').strip()
        return np.array([float(x) for x in s.split() if x])
    except:
        return None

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

    # === Process Q-values ===
    q_values_matrix = []

    for index, row in q_values_data.iterrows():
        combined_qs = None
        for col in row:
            q_array = parse_array_string(col)
            if q_array is not None:
                combined_qs = q_array
                break  # Take only one array per row (assuming one vector per row)
        if combined_qs is not None:
            q_values_matrix.append(combined_qs)

    if not q_values_matrix:
        print("No valid Q-values parsed.")
        return

    q_values_matrix = np.array(q_values_matrix)  # shape: (timesteps, nodes)
    num_nodes = q_values_matrix.shape[1]

    # === Plotting ===
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))

    # Q-values Boxplot (distribution over time for each node)
    axs[0, 0].set_title('Q-Values Distribution by Node')
    axs[0, 0].boxplot(
        [q_values_matrix[:, i] for i in range(num_nodes)],
        notch=True,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        flierprops=dict(marker='o', markerfacecolor='gray', markersize=4),
        boxprops=dict(facecolor='lightblue', color='black'),
        whiskerprops=dict(color='black'),
        capprops=dict(color='black')
    )
    axs[0, 0].set_xticklabels([f'Node {i}' for i in range(num_nodes)], rotation=45, ha='right')
    axs[0, 0].yaxis.grid(True, linestyle='--', alpha=0.7)
    axs[0, 0].set_ylabel('Q-Value')

    # Rewards Plot
    axs[0, 1].plot(rewards_data['Step'], rewards_data['Reward'])
    axs[0, 1].set_title('Rewards over Time')
    axs[0, 1].set_xlabel('Step')
    axs[0, 1].set_ylabel('Reward')

    # Loss Plot
    if loss_data is not None:
        axs[1, 0].plot(loss_data['Task_ID'], loss_data['Loss'])
        axs[1, 0].set_title('Loss over Tasks')
        axs[1, 0].set_xlabel('Task ID')
        axs[1, 0].set_ylabel('Loss')
    else:
        axs[1, 0].text(0.5, 0.5, 'Loss data not available',
                      horizontalalignment='center', verticalalignment='center')

    # Final Task Allocation Plot
    task_allocation_data.iloc[-1].plot(kind='bar', ax=axs[1, 1])
    axs[1, 1].set_title('Final Task Allocation by Node')
    axs[1, 1].set_xlabel('Node')
    axs[1, 1].set_ylabel('Number of Tasks')

    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f'training_metrics_{timestamp}.png'
    plt.savefig(save_path)
    print(f"Plot saved as: {save_path}")
    plt.close()

if __name__ == "__main__":
    plot_training_metrics()
